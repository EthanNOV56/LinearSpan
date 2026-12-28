//! Matrix-free symmetric low-rank-plus-diagonal linear operator (`alpha * B^T * B + diag(d)`).
//!
//! Evaluates matrix-vector products `y = (alpha * B^T * B + diag(d)) * v` and quadratic forms
//! `v^T * (alpha * B^T * B + diag(d)) * v = alpha * ||B * v||_2^2 + sum_i d_i * v_i^2` in
//! `O(T * N)` time and `O(T)` scratch space without materializing the dense `N × N` matrix.

use core::cmp::Ordering;

use linearspan_core::{
    Col, Error, MatRef, Result, Workspace,
    exact::{dd_add_with_err, scaled_triple_sum, sum_scaled_triple_products, two_prod, two_sum},
    norm::scale_by_pow2_exp,
    validate_finite_mat_named, validate_finite_slice_named,
};

use crate::blas1::with_fma;
use crate::blas2::gemv_panel_into;
use crate::blas3::check_factor_size;

// Nonzero magnitudes in [2^-150, 2^150) keep every intermediate product in
// `t = B * v`, `alpha * B^T * t`, `alpha * t_k^2`, and `d_i * v_i^2` strictly
// normal (>= 2^-1010) and bounded (< 2^930 across any valid MatRef).
const SAFE_FIRST: u64 = (1023 - 150) << 52;
const SAFE_END: u64 = (1023 + 150) << 52;

/// Stack scratch threshold (in `f64` elements) for workspace-free convenience calls.
const STACK_SCRATCH_LEN: usize = 64;

/// Outer cancellation threshold above which Tier 1 hands off to Tier 2 EFT.
const MAX_FAST_QUAD_CANCEL: f64 = 32.0;

/// Maximum certified end-to-end error bound (in units of `u = 2^-53`) accepted by Tier 1
/// before handing off to Tier 2 EFT (`2^14 * u = 2^-39 < 1.82e-12`).
const MAX_FAST_ROW_ERR_UNITS: f64 = 16_384.0;

/// Conservative safety factor strictly exceeding `(1 - 74*u)^-3 / (1 - 8*u)` for floating-point
/// evaluation of the Tier 1 error bound across all addressable `K, N < 2^60`.
const CERT_SAFETY: f64 = 1.000_000_1;

/// Certified pre-rounding relative error ceiling (`2^-44 < 5.69e-14`) for Tier 2 EFT before
/// handing off to Tier 3 exact fixed-point replay.
const TIER2_REL_BOUND: f64 = f64::from_bits((1023 - 44) << 52);

/// Maximum `Dot2` lane length for certified second-order Tier 2 error bounds (`2^26`).
const TIER2_MAX_STEPS: f64 = 67_108_864.0;

/// Block length for 16-lane row-oriented & diagonal binary-tree reductions.
const ROW_BLK: usize = 128;

/// Row strip height for column-oriented binary-tree reductions (`16` rows -> `VecBinaryTree<16>`).
const COL_ROW_STRIP: usize = 16;

/// Column block width for column-oriented binary-tree reductions.
const COL_J_BLK: usize = 32;

/// Outer row-chunk size for 4-lane `sum_t2` / `sum_rt` / `sum_r2` binary-tree reductions.
const K_BLK: usize = 64;

/// Row strip height for column-oriented Tier 2 `Dot2` streaming.
const EFT_COL_STRIP: usize = 16;

/// Number of 64-bit limbs for an exact row dot product `S_k = (B * v)_k` in units of `2^-2148`.
///
/// Each binary64 factor has magnitude `< 2^2098` in units of `2^-1074`, so summing `< 2^64`
/// pairwise products stays strictly below `2^(2*2098 + 64) = 2^4260 < 2^(67*64)`.
const ROW_WORDS: usize = 67;

/// Number of 64-bit limbs for the exact 5-factor quadratic accumulator in units of `2^-5370`.
///
/// Each `alpha * S_k^2` has magnitude `< 2^(2098 + 2*4260) = 2^10618` units of `2^-5370`, so
/// summing `< 2^64` rows plus `< 2^64` diagonal terms stays below `2^10683 < 2^(168*64)`.
const TOTAL_WORDS: usize = 168;
const TOTAL_UNIT: i32 = -5 * 1074;

#[derive(Debug, Clone, Copy, PartialEq)]
enum DiagKind<'a> {
    Scalar(f64),
    Vector(&'a [f64]),
}

#[inline(always)]
fn in_safe_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(SAFE_FIRST) < SAFE_END - SAFE_FIRST)
}

#[inline(always)]
fn slice_in_safe_range(values: &[f64]) -> bool {
    let (blocks, rem) = values.as_chunks::<16>();
    let mut ok = [true; 16];
    for blk in blocks {
        for (slot, &x) in ok.iter_mut().zip(blk) {
            *slot &= in_safe_range(x);
        }
    }
    let mut all = true;
    for lane in ok {
        all &= lane;
    }
    for &x in rem {
        all &= in_safe_range(x);
    }
    all
}

fn safe_slice(name: &str, values: &[f64]) -> Result<bool> {
    let safe = with_fma(
        #[inline(always)]
        || slice_in_safe_range(values),
    );
    if !safe {
        validate_finite_slice_named(name, values)?;
    }
    Ok(safe)
}

fn safe_matrix(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if a.is_empty() {
        return Ok(true);
    }
    let (nrows, ncols) = a.shape();
    let safe = if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        with_fma(
            #[inline(always)]
            || slice_in_safe_range(flat),
        )
    } else if let Some((data, ld)) = a.try_strided_col_major() {
        with_fma(
            #[inline(always)]
            || (0..ncols).all(|j| slice_in_safe_range(&data[j * ld..j * ld + nrows])),
        )
    } else if let Some((data, ld)) = a.try_strided_row_major() {
        with_fma(
            #[inline(always)]
            || (0..nrows).all(|i| slice_in_safe_range(&data[i * ld..i * ld + ncols])),
        )
    } else {
        let cols = if a.col_stride() == 0 { 1 } else { ncols };
        let rows = if a.row_stride() == 0 { 1 } else { nrows };
        let mut ok = true;
        for j in 0..cols {
            for i in 0..rows {
                let x = a[(i, j)];
                if !x.is_finite() {
                    return Err(Error::NonFiniteInput {
                        name: name.to_owned(),
                        index: j * nrows + i,
                    });
                }
                ok &= in_safe_range(x);
            }
        }
        return Ok(ok);
    };
    if !safe {
        validate_finite_mat_named(name, a)?;
    }
    Ok(safe)
}

#[inline]
fn ceil_log2(m: usize) -> usize {
    if m <= 1 {
        0
    } else {
        (usize::BITS - (m - 1).leading_zeros()) as usize
    }
}

#[inline]
fn h_b_row(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        n.min(ROW_BLK).div_ceil(16) + 4 + ceil_log2(n.div_ceil(ROW_BLK))
    }
}

#[inline]
fn h_b_col(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        n.min(COL_J_BLK) + ceil_log2(n.div_ceil(COL_J_BLK))
    }
}

#[inline]
fn h_k(k: usize) -> usize {
    if k == 0 {
        0
    } else {
        k.min(K_BLK).div_ceil(4) + 2 + ceil_log2(k.div_ceil(K_BLK))
    }
}

#[inline]
fn h_d(n: usize) -> usize {
    h_b_row(n)
}

/// Componentwise `W`-lane online binary carry-tree reducer where every pushed leaf undergoes
/// at most `ceil_log2(count)` additions (`0` heap allocations, stack-resident).
struct VecBinaryTree<const W: usize> {
    levels: [[f64; W]; usize::BITS as usize],
    count: usize,
}

impl<const W: usize> VecBinaryTree<W> {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            levels: [[0.0; W]; usize::BITS as usize],
            count: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, mut vals: [f64; W]) {
        let level = self.count.trailing_ones() as usize;
        for left in &self.levels[..level] {
            for (dst, &src) in vals.iter_mut().zip(left) {
                *dst += src;
            }
        }
        self.levels[level] = vals;
        self.count += 1;
    }

    #[inline(always)]
    fn finish(&self) -> [f64; W] {
        let mut n = self.count;
        if n == 0 {
            return [0.0; W];
        }
        let mut vals = self.levels[n.trailing_zeros() as usize];
        n &= n - 1;
        while n != 0 {
            let next = &self.levels[n.trailing_zeros() as usize];
            for (dst, &src) in vals.iter_mut().zip(next) {
                *dst += src;
            }
            n &= n - 1;
        }
        vals
    }
}

/// Scalar online binary carry-tree reducer (`VecBinaryTree<1>`).
struct BinaryTree(VecBinaryTree<1>);

impl BinaryTree {
    #[inline(always)]
    const fn new() -> Self {
        Self(VecBinaryTree::new())
    }

    #[inline(always)]
    fn push(&mut self, val: f64) {
        self.0.push([val]);
    }

    #[inline(always)]
    fn finish(&self) -> f64 {
        self.0.finish()[0]
    }
}

/// Outer `K_BLK = 64` 4-lane + `BinaryTree` accumulator for `(sum_t2, sum_rt, sum_r2)`.
struct OuterQuadAccum {
    trees: VecBinaryTree<3>,
    t2: [f64; 4],
    rt: [f64; 4],
    r2: [f64; 4],
    in_blk: usize,
}

impl OuterQuadAccum {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            trees: VecBinaryTree::new(),
            t2: [0.0; 4],
            rt: [0.0; 4],
            r2: [0.0; 4],
            in_blk: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, tk: f64, rk: f64) {
        let lane = self.in_blk & 3;
        self.t2[lane] = tk.mul_add(tk, self.t2[lane]);
        self.rt[lane] = rk.mul_add(tk.abs(), self.rt[lane]);
        self.r2[lane] = rk.mul_add(rk, self.r2[lane]);
        self.in_blk += 1;
        if self.in_blk == K_BLK {
            self.flush();
        }
    }

    #[inline(always)]
    fn flush(&mut self) {
        self.trees.push([
            (self.t2[0] + self.t2[1]) + (self.t2[2] + self.t2[3]),
            (self.rt[0] + self.rt[1]) + (self.rt[2] + self.rt[3]),
            (self.r2[0] + self.r2[1]) + (self.r2[2] + self.r2[3]),
        ]);
        self.t2 = [0.0; 4];
        self.rt = [0.0; 4];
        self.r2 = [0.0; 4];
        self.in_blk = 0;
    }

    #[inline(always)]
    fn finish(mut self) -> (f64, f64, f64) {
        if self.in_blk > 0 {
            self.flush();
        }
        let [t2, rt, r2] = self.trees.finish();
        (t2, rt, r2)
    }
}

#[inline(always)]
fn reduce16(s: [f64; 16]) -> f64 {
    let g0 = (s[0] + s[1]) + (s[2] + s[3]);
    let g1 = (s[4] + s[5]) + (s[6] + s[7]);
    let g2 = (s[8] + s[9]) + (s[10] + s[11]);
    let g3 = (s[12] + s[13]) + (s[14] + s[15]);
    (g0 + g1) + (g2 + g3)
}

#[inline(always)]
fn row_blk_16lane(row: &[f64], v: &[f64]) -> (f64, f64) {
    let mut s = [0.0_f64; 16];
    let mut m = [0.0_f64; 16];
    let (cr, rr) = row.as_chunks::<16>();
    let (cv, rv) = v.as_chunks::<16>();
    for (ra, va) in cr.iter().zip(cv) {
        for i in 0..16 {
            s[i] = ra[i].mul_add(va[i], s[i]);
            m[i] = ra[i].abs().mul_add(va[i].abs(), m[i]);
        }
    }
    for (i, (&x, &y)) in rr.iter().zip(rv).enumerate() {
        s[i] = x.mul_add(y, s[i]);
        m[i] = x.abs().mul_add(y.abs(), m[i]);
    }
    (reduce16(s), reduce16(m))
}

#[inline(always)]
fn sum_squares_tree16(v: &[f64]) -> f64 {
    let mut tree = BinaryTree::new();
    for blk in v.chunks(ROW_BLK) {
        let mut s = [0.0_f64; 16];
        let (chunks, rem) = blk.as_chunks::<16>();
        for va in chunks {
            for (slot, &x) in s.iter_mut().zip(va) {
                *slot = x.mul_add(x, *slot);
            }
        }
        for (slot, &x) in s.iter_mut().zip(rem) {
            *slot = x.mul_add(x, *slot);
        }
        tree.push(reduce16(s));
    }
    tree.finish()
}

#[inline(always)]
fn weighted_squares_tree16(d: &[f64], v: &[f64]) -> (f64, f64) {
    let mut s_tree = BinaryTree::new();
    let mut a_tree = BinaryTree::new();
    for (db, vb) in d.chunks(ROW_BLK).zip(v.chunks(ROW_BLK)) {
        let mut s = [0.0_f64; 16];
        let mut a = [0.0_f64; 16];
        let (cd, rd) = db.as_chunks::<16>();
        let (cv, rv) = vb.as_chunks::<16>();
        for (da, va) in cd.iter().zip(cv) {
            for i in 0..16 {
                let q = va[i] * va[i];
                s[i] = da[i].mul_add(q, s[i]);
                a[i] = da[i].abs().mul_add(q, a[i]);
            }
        }
        for (i, (&di, &vi)) in rd.iter().zip(rv).enumerate() {
            let q = vi * vi;
            s[i] = di.mul_add(q, s[i]);
            a[i] = di.abs().mul_add(q, a[i]);
        }
        s_tree.push(reduce16(s));
        a_tree.push(reduce16(a));
    }
    (s_tree.finish(), a_tree.finish())
}

#[inline(always)]
fn col_strip_tree<const W: usize>(
    data: &[f64],
    ld: usize,
    k0: usize,
    v: &[f64],
    outer: &mut OuterQuadAccum,
) {
    let n = v.len();
    let mut t_tree = VecBinaryTree::<W>::new();
    let mut r_tree = VecBinaryTree::<W>::new();
    for j0 in (0..n).step_by(COL_J_BLK) {
        let j_end = (j0 + COL_J_BLK).min(n);
        let mut t = [0.0_f64; W];
        let mut r = [0.0_f64; W];
        for (off, &vj) in v[j0..j_end].iter().enumerate() {
            let start = (j0 + off) * ld + k0;
            if let Some(col) = data[start..].first_chunk::<W>() {
                let vj_abs = vj.abs();
                for i in 0..W {
                    let c = col[i];
                    t[i] = vj.mul_add(c, t[i]);
                    r[i] = vj_abs.mul_add(c.abs(), r[i]);
                }
            }
        }
        t_tree.push(t);
        r_tree.push(r);
    }
    let (ts, rs) = (t_tree.finish(), r_tree.finish());
    for (tk, rk) in ts.into_iter().zip(rs) {
        outer.push(tk, rk);
    }
}

#[inline(always)]
fn add_exact_row_prod(
    row_pos: &mut [u64; ROW_WORDS],
    row_neg: &mut [u64; ROW_WORDS],
    bkj: f64,
    vj: f64,
) {
    if vj == 0.0 || bkj == 0.0 {
        return;
    }
    let bb = bkj.to_bits();
    let vb = vj.to_bits();
    let (sb, shb) = integer_parts(bb);
    let (sv, shv) = integer_parts(vb);
    let prod = u128::from(sb) * u128::from(sv);
    let words = [prod as u64, (prod >> 64) as u64];
    let row_limbs = if ((bb ^ vb) >> 63) != 0 {
        row_neg
    } else {
        row_pos
    };
    add_shifted_words(row_limbs, &words, shb + shv);
}

#[inline(always)]
fn accum_eft_row_sq(
    (th, tl): (f64, f64),
    rk: f64,
    eta_row: f64,
    u2: f64,
    lr: &mut (f64, f64, f64),
) -> Option<()> {
    let dt = eta_row * rk;
    let (p_hi, p_lo) = two_prod(th, th);
    let cross = (2.0 * th).mul_add(tl, tl * tl);
    let (sq_hi, sq_lo) = two_sum(p_hi, p_lo + cross);
    let sq_err = (8.0 * u2) * (th * th) + dt * (2.0 * (th.abs() + tl.abs()) + dt);
    let ((nh, nl), step_err) = dd_add_with_err(lr.0, lr.1, sq_hi, sq_lo).ok()?;
    lr.0 = nh;
    lr.1 = nl;
    lr.2 += step_err + sq_err;
    Some(())
}

#[inline(always)]
fn dot2_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let (p, ep) = two_prod(x, y);
    let (t, es) = two_sum(*s, p);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn merge_dot2(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(left.0, right.0);
    (s, (left.1 + right.1) + e)
}

#[inline(always)]
fn dot2_4way_uncollapsed(a: &[f64], b: &[f64]) -> ((f64, f64), f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb) {
        for k in 0..4 {
            dot2_step(&mut s[k], &mut c[k], &mut m[k], xa[k], xb[k]);
        }
    }
    for (k, (&x, &y)) in ra.iter().zip(rb).enumerate() {
        dot2_step(&mut s[k], &mut c[k], &mut m[k], x, y);
    }
    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (sum, comp) = merge_dot2(l01, l23);
    (two_sum(sum, comp), (m[0] + m[1]) + (m[2] + m[3]))
}

#[inline(always)]
fn dot2_weighted_sq_step(s: &mut f64, c: &mut f64, m: &mut f64, di: f64, vi: f64) {
    let (p1, e1) = two_prod(vi, vi);
    let (p, e2) = two_prod(p1, di);
    let ep = e1.mul_add(di, e2);
    let (t, es) = two_sum(*s, p);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn dot2_weighted_squares_4way(d: &[f64], v: &[f64]) -> ((f64, f64), f64) {
    let (mut s, mut c, mut m) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
    let (cd, rd) = d.as_chunks::<4>();
    let (cv, rv) = v.as_chunks::<4>();
    for (da, va) in cd.iter().zip(cv) {
        for k in 0..4 {
            dot2_weighted_sq_step(&mut s[k], &mut c[k], &mut m[k], da[k], va[k]);
        }
    }
    for (k, (&di, &vi)) in rd.iter().zip(rv).enumerate() {
        dot2_weighted_sq_step(&mut s[k], &mut c[k], &mut m[k], di, vi);
    }
    let (sum, comp) = merge_dot2(
        merge_dot2((s[0], c[0]), (s[1], c[1])),
        merge_dot2((s[2], c[2]), (s[3], c[3])),
    );
    (two_sum(sum, comp), (m[0] + m[1]) + (m[2] + m[3]))
}

#[inline]
fn integer_parts(bits: u64) -> (u64, usize) {
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1_u64 << 52) - 1);
    (
        fraction | (u64::from(exponent != 0) << 52),
        exponent.saturating_sub(1),
    )
}

fn add_shifted_words(limbs: &mut [u64], words: &[u64], bit_off: usize) {
    let mut top = words.len();
    while top > 0 && words[top - 1] == 0 {
        top -= 1;
    }
    if top == 0 {
        return;
    }
    let w = bit_off / 64;
    let b = bit_off % 64;
    let mut carry = 0_u128;
    let mut prev_hi = 0_u64;
    for (idx, &word) in words[..top].iter().enumerate() {
        let shifted = if b == 0 {
            word
        } else {
            let s = (word << b) | prev_hi;
            prev_hi = word >> (64 - b);
            s
        };
        let sum = u128::from(limbs[w + idx]) + u128::from(shifted) + carry;
        limbs[w + idx] = sum as u64;
        carry = sum >> 64;
    }
    let mut dst = w + top;
    let mut rem = u128::from(prev_hi) + carry;
    while rem != 0 {
        let sum = u128::from(limbs[dst]) + rem;
        limbs[dst] = sum as u64;
        rem = sum >> 64;
        dst += 1;
    }
}

fn difference_words<const N: usize>(
    pos: &[u64; N],
    neg: &[u64; N],
) -> Option<([u64; N], u64, usize)> {
    let (large, small, sign) = match pos.iter().rev().cmp(neg.iter().rev()) {
        Ordering::Equal => return None,
        Ordering::Greater => (pos, neg, 0),
        Ordering::Less => (neg, pos, 1_u64 << 63),
    };
    let mut mag = [0_u64; N];
    let mut borrow = 0_u64;
    let mut msb = 0_usize;
    for i in 0..N {
        let (d, b1) = large[i].overflowing_sub(small[i]);
        let (v, b2) = d.overflowing_sub(borrow);
        mag[i] = v;
        borrow = u64::from(b1 || b2);
        if v != 0 {
            msb = 64 * i + 63 - v.leading_zeros() as usize;
        }
    }
    Some((mag, sign, msb))
}

#[inline]
fn extract_bits_53(mag: &[u64], shift: usize) -> u64 {
    let w = shift / 64;
    let b = shift % 64;
    let raw = if b <= 11 {
        mag[w] >> b
    } else {
        (mag[w] >> b) | (mag[w + 1] << (64 - b))
    };
    raw & ((1_u64 << 53) - 1)
}

#[inline]
fn get_bit(mag: &[u64], pos: usize) -> bool {
    ((mag[pos / 64] >> (pos % 64)) & 1) != 0
}

#[inline]
fn has_any_bit_below(mag: &[u64], limit: usize) -> bool {
    let w = limit / 64;
    let b = limit % 64;
    if mag[..w].iter().any(|&limb| limb != 0) {
        return true;
    }
    b > 0 && (mag[w] & ((1_u64 << b) - 1)) != 0
}

fn round_fixed_binary64(mag: &[u64], sign: u64, msb: usize, unit: i32) -> f64 {
    let exponent = msb as i32 + unit;
    if exponent > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    let shift = msb.saturating_sub(52).max((-1074 - unit) as usize);
    let mut sig = extract_bits_53(mag, shift);
    let halfway = shift > 0 && get_bit(mag, shift - 1);
    let sticky = shift > 1 && has_any_bit_below(mag, shift - 1);
    sig += u64::from(halfway && (sticky || (sig & 1) == 1));
    let exp = (exponent + 1022).max(0) as u64;
    f64::from_bits(sign | ((exp << 52) + sig))
}

fn scratch_budget_bytes(b: MatRef<'_, f64>) -> Result<usize> {
    let t_len = b.nrows();
    if t_len == 0 || b.ncols() == 0 {
        return Ok(0);
    }
    let f64_bytes = Workspace::bytes_for::<f64>(t_len);
    let total = if t_len <= STACK_SCRATCH_LEN {
        f64_bytes
    } else {
        f64_bytes.and_then(|m_bytes| {
            Workspace::bytes_for::<u32>(t_len).and_then(|e_bytes| {
                m_bytes
                    .checked_add(e_bytes)
                    .filter(|&sum| sum <= isize::MAX as usize)
                    .ok_or(Error::AllocationFailed {
                        bytes: usize::MAX,
                        align: 64,
                    })
            })
        })
    };
    total.map_err(|_| Error::InvalidInput {
        detail: "LowRankPlusDiag factor row count exceeds maximum addressable scratch size"
            .to_owned(),
    })
}

/// Zero-copy symmetric `N × N` low-rank-plus-diagonal linear operator
/// `H = alpha * B^T * B + diag(d)`, where `B` has shape `T × N`.
///
/// Applies `H * v` and evaluates `v^T * H * v` in `O(T * N)` time and `O(T)` scratch space
/// without materializing the `N × N` dense matrix. Supports arbitrary strided layouts for `B`
/// (column-major, row-major, transposed, or submatrix views) and either a scalar diagonal
/// `d * I` ([`Self::with_scalar_diag`]) or a coordinate-wise diagonal vector `diag(d)`
/// ([`Self::with_diag`]).
///
/// # Examples
///
/// ```
/// use linearspan_blas::LowRankPlusDiag;
/// use linearspan_core::{MatRef, Workspace};
///
/// // B is 2 x 3 (T = 2, N = 3), H = 0.5 * B^T * B + diag([1.0, 2.0, 3.0]).
/// let b = MatRef::from_row_major_slice(&[1.0, 2.0, -1.0, 0.0, 1.0, 2.0], 2, 3)?;
/// let diag = [1.0, 2.0, 3.0];
/// let op = LowRankPlusDiag::with_diag(0.5, b, &diag)?;
///
/// let v = [2.0, -1.0, 1.0];
/// let mut out = [0.0; 3];
/// let mut ws = Workspace::with_capacity_bytes(op.workspace_bytes())?;
/// op.matvec_into(&v, &mut out, &mut ws)?;
/// let q = op.quad_form_with_workspace(&v, &mut ws)?;
/// assert_eq!(out, [1.5, -2.5, 4.5]);
/// assert!((q - 10.0).abs() <= 1e-14);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowRankPlusDiag<'a> {
    alpha: f64,
    b: MatRef<'a, f64>,
    diag: DiagKind<'a>,
    ws_bytes: usize,
    safe_op: bool,
}

impl<'a> LowRankPlusDiag<'a> {
    /// Construct the symmetric `N × N` operator `H = alpha * B^T * B + diag * I_N` for a
    /// `T × N` factor matrix `b` and scalar diagonal multiplier `diag`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `b`'s logical byte count or `T`-element scratch size
    /// overflows addressable limits, or [`Error::NonFiniteInput`] if `alpha`, `diag`, or any
    /// entry of `b` is `NaN` or infinite (reporting deterministic column-major indices for `b`).
    pub fn with_scalar_diag(alpha: f64, b: MatRef<'a, f64>, diag: f64) -> Result<Self> {
        check_factor_size(b)?;
        let ws_bytes = scratch_budget_bytes(b)?;
        let safe_alpha = safe_slice("alpha", &[alpha])?;
        let safe_diag = safe_slice("diag", &[diag])?;
        let safe_b = safe_matrix("b", b)?;
        Ok(Self {
            alpha,
            b,
            diag: DiagKind::Scalar(diag),
            ws_bytes,
            safe_op: safe_alpha && safe_diag && safe_b,
        })
    }

    /// Construct the symmetric `N × N` operator `H = alpha * B^T * B + diag(d)` for a `T × N`
    /// factor matrix `b` and coordinate-wise diagonal slice `diag` of length `N`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `diag.len() != b.ncols()`,
    /// [`Error::InvalidInput`] if `b`'s logical byte count or `T`-element scratch size overflows
    /// addressable limits, or [`Error::NonFiniteInput`] if `alpha`, any entry of `diag`, or any
    /// entry of `b` is `NaN` or infinite.
    pub fn with_diag(alpha: f64, b: MatRef<'a, f64>, diag: &'a [f64]) -> Result<Self> {
        if diag.len() != b.ncols() {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag diag length".to_owned(),
                expected: b.ncols(),
                actual: diag.len(),
            });
        }
        check_factor_size(b)?;
        let ws_bytes = scratch_budget_bytes(b)?;
        let safe_alpha = safe_slice("alpha", &[alpha])?;
        let safe_diag = safe_slice("diag", diag)?;
        let safe_b = safe_matrix("b", b)?;
        Ok(Self {
            alpha,
            b,
            diag: DiagKind::Vector(diag),
            ws_bytes,
            safe_op: safe_alpha && safe_diag && safe_b,
        })
    }

    /// Return the symmetric operator dimension `N = b.ncols()`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.b.ncols()
    }

    /// Return the low-rank factor row dimension `T = b.nrows()`.
    #[inline]
    #[must_use]
    pub const fn rank_dim(&self) -> usize {
        self.b.nrows()
    }

    /// Return the scalar weight `alpha` on `B^T * B`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Return the borrowed `T × N` factor matrix `B`.
    #[inline]
    #[must_use]
    pub const fn factor(&self) -> MatRef<'a, f64> {
        self.b
    }

    /// Return the 64-byte aligned [`Workspace`] capacity in bytes required by
    /// [`Self::matvec_into`] and [`Self::quad_form_with_workspace`] (`O(T)` scratch for
    /// `t = B * v`, or `0` when `T == 0` or `N == 0`).
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.ws_bytes
    }

    #[inline]
    fn diag_at(&self, index: usize) -> f64 {
        match self.diag {
            DiagKind::Scalar(d) => d,
            DiagKind::Vector(d) => d[index],
        }
    }

    /// Compute `out <- (alpha * B^T * B + diag(d)) * v` in `O(T * N)` time using `ws` for the
    /// `T`-element intermediate `B * v` (`0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes).
    ///
    /// Pre-existing entries in `out` (including `NaN` or infinite values in uninitialized
    /// buffers) are overwritten without reading old output values. Errors leave `out` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()` or
    /// `out.len() != self.dim()`, [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite
    /// values, [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if an output component overflows `f64::MAX` or a nonzero
    /// output component underflows to `0.0`.
    pub fn matvec_into(&self, v: &[f64], out: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let n = self.dim();
        if v.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::matvec input vector length".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::matvec output vector length".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let safe_v = safe_slice("v", v)?;
        if self.safe_op && safe_v {
            if self.alpha == 0.0 || self.b.nrows() == 0 {
                self.write_diag_mul(v, out);
                return Ok(());
            }
            let (t_buf, _) = ws.try_alloc::<f64>(self.b.nrows())?;
            return self.fast_matvec_with_scratch(v, out, t_buf);
        }
        if self.ws_bytes > 0 && self.alpha != 0.0 {
            ws.preallocate(self.ws_bytes)?;
        }
        self.exact_matvec(v, out, Some(ws))
    }

    /// Compute `y = (alpha * B^T * B + diag(d)) * v` in `O(T * N)` time, returning a newly
    /// allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if allocation fails, or [`Error::NumericalInstability`] if an
    /// output component overflows `f64::MAX` or a nonzero output component underflows to `0.0`.
    pub fn matvec(&self, v: &[f64]) -> Result<Col<f64>> {
        let n = self.dim();
        if v.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::matvec input vector length".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if n == 0 {
            return Col::try_zeros(0);
        }
        let safe_v = safe_slice("v", v)?;
        let mut out = Col::<f64>::try_zeros(n)?;
        let t_len = self.b.nrows();
        if self.safe_op && safe_v {
            if self.alpha == 0.0 || t_len == 0 {
                self.write_diag_mul(v, out.as_mut_slice());
                return Ok(out);
            }
            if t_len <= STACK_SCRATCH_LEN {
                let mut stack_t = [0.0_f64; STACK_SCRATCH_LEN];
                self.fast_matvec_with_scratch(v, out.as_mut_slice(), &mut stack_t[..t_len])?;
                return Ok(out);
            }
            let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
            let (t_buf, _) = ws.scope().try_alloc::<f64>(t_len)?;
            self.fast_matvec_with_scratch(v, out.as_mut_slice(), t_buf)?;
            return Ok(out);
        }
        if t_len <= STACK_SCRATCH_LEN || self.alpha == 0.0 {
            self.exact_matvec(v, out.as_mut_slice(), None)?;
        } else {
            let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
            self.exact_matvec(v, out.as_mut_slice(), Some(&mut ws))?;
        }
        Ok(out)
    }

    /// Compute the symmetric quadratic form
    /// `v^T * (alpha * B^T * B + diag(d)) * v = alpha * ||B * v||_2^2 + sum_i d_i * v_i^2`
    /// in `O(T * N)` time using `ws` (`0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes).
    ///
    /// Automatically falls back to an exact fixed-point reduction on the stack whenever extreme
    /// magnitudes or mixed-sign cancellation could distort floating-point intermediates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if the result overflows `f64::MAX` or a nonzero quadratic
    /// form rounds to `0.0`.
    pub fn quad_form_with_workspace(&self, v: &[f64], ws: &mut Workspace) -> Result<f64> {
        let _ = ws;
        self.quad_form(v)
    }

    /// Compute the symmetric quadratic form
    /// `v^T * (alpha * B^T * B + diag(d)) * v = alpha * ||B * v||_2^2 + sum_i d_i * v_i^2`
    /// in `O(T * N)` time without requiring a caller-supplied [`Workspace`].
    ///
    /// Streams 64-row stack strips on the fast path and fixed stack limbs on the exact fallback,
    /// performing `0` heap allocations across all factor dimensions `T`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite values, or
    /// [`Error::NumericalInstability`] if the result overflows `f64::MAX` or a nonzero quadratic
    /// form rounds to `0.0`.
    pub fn quad_form(&self, v: &[f64]) -> Result<f64> {
        let n = self.dim();
        if v.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::quad_form vector length".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if n == 0 {
            return Ok(0.0);
        }
        let safe_v = safe_slice("v", v)?;
        if self.safe_op && safe_v {
            if let Some(q) = self.fast_quad_form(v) {
                return Ok(q);
            }
            if let Some(q) = self.compensated_quad_form_safe(v) {
                return Ok(q);
            }
        }
        self.exact_quad_form(v)
    }

    #[inline]
    fn write_diag_mul(&self, v: &[f64], out: &mut [f64]) {
        match self.diag {
            DiagKind::Scalar(0.0) => out.fill(0.0),
            DiagKind::Scalar(d) => crate::simd::scale_slices_dispatch(out, d, v),
            DiagKind::Vector(diag) => crate::simd::hadamard_slices_dispatch(out, diag, v),
        }
    }

    fn fast_matvec_with_scratch(
        &self,
        v: &[f64],
        out: &mut [f64],
        t_buf: &mut [f64],
    ) -> Result<()> {
        gemv_panel_into(0.0, t_buf, 1.0, self.b, v)?;
        match self.diag {
            DiagKind::Scalar(0.0) => {
                gemv_panel_into(0.0, out, self.alpha, self.b.transpose(), t_buf)
            }
            DiagKind::Scalar(d) => {
                crate::simd::scale_slices_dispatch(out, d, v);
                gemv_panel_into(1.0, out, self.alpha, self.b.transpose(), t_buf)
            }
            DiagKind::Vector(diag) => {
                crate::simd::hadamard_slices_dispatch(out, diag, v);
                gemv_panel_into(1.0, out, self.alpha, self.b.transpose(), t_buf)
            }
        }
    }

    #[inline(never)]
    fn fast_quad_lr_row_fma(
        data: &[f64],
        ld: usize,
        t_len: usize,
        v: &[f64],
    ) -> (f64, f64, f64, usize) {
        let n = v.len();
        with_fma(
            #[inline(always)]
            || {
                let mut outer = OuterQuadAccum::new();
                let k4 = t_len / 4 * 4;
                for k0 in (0..k4).step_by(4) {
                    let r0 = &data[k0 * ld..k0 * ld + n];
                    let r1 = &data[(k0 + 1) * ld..(k0 + 1) * ld + n];
                    let r2 = &data[(k0 + 2) * ld..(k0 + 2) * ld + n];
                    let r3 = &data[(k0 + 3) * ld..(k0 + 3) * ld + n];
                    let mut t_tree = VecBinaryTree::<4>::new();
                    let mut r_tree = VecBinaryTree::<4>::new();
                    for j0 in (0..n).step_by(ROW_BLK) {
                        let end = (j0 + ROW_BLK).min(n);
                        let vb = &v[j0..end];
                        let (t0, m0) = row_blk_16lane(&r0[j0..end], vb);
                        let (t1, m1) = row_blk_16lane(&r1[j0..end], vb);
                        let (t2, m2) = row_blk_16lane(&r2[j0..end], vb);
                        let (t3, m3) = row_blk_16lane(&r3[j0..end], vb);
                        t_tree.push([t0, t1, t2, t3]);
                        r_tree.push([m0, m1, m2, m3]);
                    }
                    let (ts, rs) = (t_tree.finish(), r_tree.finish());
                    for (t, r) in ts.into_iter().zip(rs) {
                        outer.push(t, r);
                    }
                }
                for k in k4..t_len {
                    let row = &data[k * ld..k * ld + n];
                    let mut t_tree = BinaryTree::new();
                    let mut r_tree = BinaryTree::new();
                    for j0 in (0..n).step_by(ROW_BLK) {
                        let end = (j0 + ROW_BLK).min(n);
                        let (tk, mk) = row_blk_16lane(&row[j0..end], &v[j0..end]);
                        t_tree.push(tk);
                        r_tree.push(mk);
                    }
                    outer.push(t_tree.finish(), r_tree.finish());
                }
                let (t2, rt, r2) = outer.finish();
                (t2, rt, r2, h_b_row(n))
            },
        )
    }

    #[inline(never)]
    fn fast_quad_lr_col_or_strided_fma(b: MatRef<'_, f64>, v: &[f64]) -> (f64, f64, f64, usize) {
        let (t_len, n) = (b.nrows(), v.len());
        with_fma(
            #[inline(always)]
            || {
                if let Some((data, ld)) = b.try_strided_col_major() {
                    let mut outer = OuterQuadAccum::new();
                    let mut k0 = 0_usize;
                    while k0 + 16 <= t_len {
                        col_strip_tree::<16>(data, ld, k0, v, &mut outer);
                        k0 += 16;
                    }
                    if k0 + 8 <= t_len {
                        col_strip_tree::<8>(data, ld, k0, v, &mut outer);
                        k0 += 8;
                    }
                    if k0 + 4 <= t_len {
                        col_strip_tree::<4>(data, ld, k0, v, &mut outer);
                        k0 += 4;
                    }
                    match t_len - k0 {
                        3 => col_strip_tree::<3>(data, ld, k0, v, &mut outer),
                        2 => col_strip_tree::<2>(data, ld, k0, v, &mut outer),
                        1 => col_strip_tree::<1>(data, ld, k0, v, &mut outer),
                        _ => {}
                    }
                    let (t2, rt, r2) = outer.finish();
                    (t2, rt, r2, h_b_col(n))
                } else if b.row_stride() <= b.col_stride() {
                    let mut outer = OuterQuadAccum::new();
                    for k0 in (0..t_len).step_by(COL_ROW_STRIP) {
                        let len = (t_len - k0).min(COL_ROW_STRIP);
                        let mut t_tree = VecBinaryTree::<COL_ROW_STRIP>::new();
                        let mut r_tree = VecBinaryTree::<COL_ROW_STRIP>::new();
                        for j0 in (0..n).step_by(COL_J_BLK) {
                            let j_end = (j0 + COL_J_BLK).min(n);
                            let (mut tb, mut rb) = ([0.0; COL_ROW_STRIP], [0.0; COL_ROW_STRIP]);
                            for (off, &vj) in v[j0..j_end].iter().enumerate() {
                                let (j, vj_abs) = (j0 + off, vj.abs());
                                for r in 0..len {
                                    let bkj = b[(k0 + r, j)];
                                    tb[r] = vj.mul_add(bkj, tb[r]);
                                    rb[r] = vj_abs.mul_add(bkj.abs(), rb[r]);
                                }
                            }
                            t_tree.push(tb);
                            r_tree.push(rb);
                        }
                        let (ts, rs) = (t_tree.finish(), r_tree.finish());
                        for (&t, &r) in ts[..len].iter().zip(&rs[..len]) {
                            outer.push(t, r);
                        }
                    }
                    let (t2, rt, r2) = outer.finish();
                    (t2, rt, r2, h_b_col(n))
                } else {
                    let mut outer = OuterQuadAccum::new();
                    for k in 0..t_len {
                        let mut t_tree = BinaryTree::new();
                        let mut r_tree = BinaryTree::new();
                        for j0 in (0..n).step_by(ROW_BLK) {
                            let len = (n - j0).min(ROW_BLK);
                            let (mut s, mut m) = ([0.0_f64; 16], [0.0_f64; 16]);
                            for off in 0..len {
                                let lane = off & 15;
                                let (bkj, vj) = (b[(k, j0 + off)], v[j0 + off]);
                                s[lane] = bkj.mul_add(vj, s[lane]);
                                m[lane] = bkj.abs().mul_add(vj.abs(), m[lane]);
                            }
                            t_tree.push(reduce16(s));
                            r_tree.push(reduce16(m));
                        }
                        outer.push(t_tree.finish(), r_tree.finish());
                    }
                    let (t2, rt, r2) = outer.finish();
                    (t2, rt, r2, h_b_row(n))
                }
            },
        )
    }

    fn fast_quad_form(&self, v: &[f64]) -> Option<f64> {
        let n = self.dim();
        let t_len = self.b.nrows();
        let active_lr = self.alpha != 0.0 && t_len > 0;
        let (sum_t2, sum_rt, sum_r2, hb) = if !active_lr {
            (0.0, 0.0, 0.0, 0_usize)
        } else if let Some((data, ld)) = self.b.try_strided_row_major() {
            Self::fast_quad_lr_row_fma(data, ld, t_len, v)
        } else {
            Self::fast_quad_lr_col_or_strided_fma(self.b, v)
        };
        let lr_signed = self.alpha * sum_t2;
        let lr_abs = lr_signed.abs();
        let (diag_signed, diag_abs) = match self.diag {
            DiagKind::Scalar(0.0) => (0.0, 0.0),
            DiagKind::Scalar(d) => with_fma(
                #[inline(always)]
                || {
                    let val = d * sum_squares_tree16(v);
                    (val, val.abs())
                },
            ),
            DiagKind::Vector(d) => with_fma(
                #[inline(always)]
                || weighted_squares_tree16(d, v),
            ),
        };
        let (signed, abs_total) = (lr_signed + diag_signed, lr_abs + diag_abs);

        if !signed.is_finite() || !abs_total.is_finite() {
            return None;
        }
        if signed == 0.0 {
            return (abs_total == 0.0 && sum_r2 == 0.0).then_some(0.0);
        }
        if abs_total > MAX_FAST_QUAD_CANCEL * signed.abs() {
            return None;
        }

        let u = 0.5 * f64::EPSILON;
        let lr_err_units = if active_lr {
            let hb_f = hb as f64;
            self.alpha.abs() * hb_f * (2.0 * sum_rt + (hb_f * u) * sum_r2)
        } else {
            0.0
        };
        let h_outer = (h_k(t_len) + 1).max(h_d(n) + 1) + 1;
        let total_err_units = CERT_SAFETY * (lr_err_units + (h_outer as f64) * abs_total);
        if !total_err_units.is_finite() || total_err_units > MAX_FAST_ROW_ERR_UNITS * signed.abs() {
            return None;
        }

        Some(signed)
    }

    /// Tier 2 warm path: 4-way Ogita–Rump–Oishi `Dot2` + double-double accumulation on the safe
    /// domain `S`, certifying pre-rounding relative error `<= 2^-44` with `0` heap allocations.
    #[cold]
    fn compensated_quad_form_safe(&self, v: &[f64]) -> Option<f64> {
        let n = self.dim();
        let t_len = self.b.nrows();
        let active_lr = self.alpha != 0.0 && t_len > 0;
        let l_d = (n / 4 + 5) as f64;
        if l_d >= TIER2_MAX_STEPS {
            return None;
        }

        with_fma(
            #[inline(always)]
            || {
                let u = 0.5 * f64::EPSILON;
                let u2 = u * u;

                let ((slr_hi, slr_lo), total_lr_err) = if active_lr {
                    let mut lr = (0.0_f64, 0.0_f64, 0.0_f64);
                    if let Some((data, ld)) = self.b.try_strided_row_major() {
                        let l_row = (n / 4 + 5) as f64;
                        if l_row >= TIER2_MAX_STEPS {
                            return None;
                        }
                        let eta_row = 1.01 * (l_row * u) * (l_row * u);
                        for k in 0..t_len {
                            let (t_pair, rk) = dot2_4way_uncollapsed(&data[k * ld..k * ld + n], v);
                            accum_eft_row_sq(t_pair, rk, eta_row, u2, &mut lr)?;
                        }
                    } else {
                        let l_row = (n + 2) as f64;
                        if l_row >= TIER2_MAX_STEPS {
                            return None;
                        }
                        let eta_row = 1.01 * (l_row * u) * (l_row * u);
                        let cm = self.b.try_strided_col_major();
                        for k0 in (0..t_len).step_by(EFT_COL_STRIP) {
                            let len = (t_len - k0).min(EFT_COL_STRIP);
                            let mut s_s = [0.0; EFT_COL_STRIP];
                            let mut c_s = [0.0; EFT_COL_STRIP];
                            let mut r_s = [0.0; EFT_COL_STRIP];
                            for (j, &vj) in v.iter().enumerate() {
                                if vj == 0.0 {
                                    continue;
                                }
                                if let Some((data, ld)) = cm {
                                    let col = &data[j * ld + k0..j * ld + k0 + len];
                                    for r in 0..len {
                                        dot2_step(
                                            &mut s_s[r],
                                            &mut c_s[r],
                                            &mut r_s[r],
                                            col[r],
                                            vj,
                                        );
                                    }
                                } else {
                                    for r in 0..len {
                                        let bkj = self.b[(k0 + r, j)];
                                        dot2_step(&mut s_s[r], &mut c_s[r], &mut r_s[r], bkj, vj);
                                    }
                                }
                            }
                            for r in 0..len {
                                accum_eft_row_sq(
                                    two_sum(s_s[r], c_s[r]),
                                    r_s[r],
                                    eta_row,
                                    u2,
                                    &mut lr,
                                )?;
                            }
                        }
                    }

                    let (lr_hi, lr_lo, lr_err) = lr;
                    let (ah, al1) = two_prod(self.alpha, lr_hi);
                    let (sh, sl) = two_sum(ah, al1 + self.alpha * lr_lo);
                    let err =
                        self.alpha.abs() * lr_err + (4.0 * u2) * (self.alpha.abs() * lr_hi.abs());
                    ((sh, sl), err)
                } else {
                    ((0.0, 0.0), 0.0)
                };

                let ((diag_hi, diag_lo), diag_err) = match self.diag {
                    DiagKind::Scalar(0.0) => ((0.0, 0.0), 0.0),
                    DiagKind::Scalar(d) => {
                        let ((vh, vl), vmag) = dot2_4way_uncollapsed(v, v);
                        let verr = 1.01 * (l_d * u) * (l_d * u) * vmag;
                        let (dh, dl1) = two_prod(d, vh);
                        let (sh, sl) = two_sum(dh, dl1 + d * vl);
                        let err = d.abs() * verr + (4.0 * u2) * (d.abs() * vh.abs());
                        ((sh, sl), err)
                    }
                    DiagKind::Vector(d) => {
                        let ((dh, dl), dmag) = dot2_weighted_squares_4way(d, v);
                        let err = 1.01 * ((l_d * l_d + 2.0) * u2) * dmag;
                        ((dh, dl), err)
                    }
                };

                let ((tot_hi, tot_lo), merge_err) =
                    dd_add_with_err(slr_hi, slr_lo, diag_hi, diag_lo).ok()?;
                let total = tot_hi + tot_lo;
                let eft_err = 1.02 * (total_lr_err + diag_err + merge_err);
                if total.is_finite()
                    && total != 0.0
                    && eft_err.is_finite()
                    && eft_err <= TIER2_REL_BOUND * total.abs()
                {
                    Some(total)
                } else {
                    None
                }
            },
        )
    }

    #[cold]
    fn exact_matvec(&self, v: &[f64], out: &mut [f64], ws: Option<&mut Workspace>) -> Result<()> {
        let n = self.dim();
        let t_len = self.b.nrows();
        if self.alpha == 0.0 || t_len == 0 {
            if matches!(self.diag, DiagKind::Scalar(0.0)) {
                out.fill(0.0);
                return Ok(());
            }
            for (i, &vi) in v.iter().enumerate() {
                let di = self.diag_at(i);
                let p = di * vi;
                if !p.is_finite() || (di != 0.0 && vi != 0.0 && p == 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: "LowRankPlusDiag::matvec diagonal entry outside f64 range"
                            .to_owned(),
                    });
                }
            }
            for (i, (slot, &vi)) in out.iter_mut().zip(v).enumerate() {
                *slot = self.diag_at(i) * vi;
            }
            return Ok(());
        }

        let commit_exact = |out: &mut [f64],
                            row_term: &dyn Fn(usize) -> (f64, i32)|
         -> Result<()> {
            for commit in [false, true] {
                for (i, &vi) in v.iter().enumerate() {
                    let di = self.diag_at(i);
                    let lr = (0..t_len).map(|k| {
                        let (mk, ek) = row_term(k);
                        ([self.alpha, self.b[(k, i)], mk], ek)
                    });
                    let yi =
                        sum_scaled_triple_products(lr.chain(core::iter::once(([di, vi, 1.0], 0))))?;
                    if commit {
                        out[i] = yi;
                    }
                }
            }
            Ok(())
        };

        if t_len <= STACK_SCRATCH_LEN {
            let mut m_arr = [0.0_f64; STACK_SCRATCH_LEN];
            let mut e_arr = [0_i32; STACK_SCRATCH_LEN];
            for k in 0..t_len {
                let (mk, ek) = scaled_triple_sum((0..n).map(|j| [self.b[(k, j)], v[j], 1.0]))?;
                m_arr[k] = mk;
                e_arr[k] = ek;
            }
            return commit_exact(out, &|k| (m_arr[k], e_arr[k]));
        }

        let Some(ws) = ws else {
            return Err(Error::AllocationFailed {
                bytes: self.ws_bytes,
                align: 64,
            });
        };

        // First try storing all scaled row products in the single O(T) f64 scratch slice around
        // the first nonzero row exponent (covers a 2045-binade window with zero extra storage).
        let mut anchor_e: Option<i32> = None;
        let mut wide_span = false;
        {
            let (t_buf, _) = ws.try_alloc::<f64>(t_len)?;
            for (k, slot) in t_buf.iter_mut().enumerate() {
                let (mk, ek) = scaled_triple_sum((0..n).map(|j| [self.b[(k, j)], v[j], 1.0]))?;
                if mk == 0.0 {
                    *slot = 0.0;
                    continue;
                }
                let anchor = *anchor_e.get_or_insert(ek);
                let rel = ek - anchor;
                if !(-1022..=1023).contains(&rel) {
                    wide_span = true;
                    break;
                }
                *slot = scale_by_pow2_exp(mk, rel);
            }
            if !wide_span {
                let shift = anchor_e.unwrap_or(0);
                return commit_exact(out, &|k| (t_buf[k], shift));
            }
        }

        // Ultra-wide multi-row span (> 2^1022 across > 64 rows): keep separate mantissa and exponent slices
        // inside the pre-computed `self.ws_bytes` budget (`bytes_for::<f64>(T) + bytes_for::<u32>(T)`).
        let frame = ws.try_scope(self.ws_bytes)?;
        let (m_buf, frame) = frame.try_alloc::<f64>(t_len)?;
        let (e_buf, _) = frame.try_alloc::<u32>(t_len)?;
        for k in 0..t_len {
            let (mk, ek) = scaled_triple_sum((0..n).map(|j| [self.b[(k, j)], v[j], 1.0]))?;
            m_buf[k] = mk;
            e_buf[k] = ek as u32;
        }
        commit_exact(out, &|k| (m_buf[k], e_buf[k] as i32))
    }

    /// Exact `O(T * N)` fixed-point evaluation of `alpha * sum_k (B * v)_k^2 + sum_i d_i * v_i^2`
    /// in units of `2^-5370`, using fixed stack storage (`0` heap allocations) and rounding once
    /// to IEEE-754 binary64 round-to-nearest-even.
    #[cold]
    fn exact_quad_form(&self, v: &[f64]) -> Result<f64> {
        let n = self.dim();
        let t_len = self.b.nrows();
        let mut total_pos = [0_u64; TOTAL_WORDS];
        let mut total_neg = [0_u64; TOTAL_WORDS];

        if self.alpha != 0.0 && t_len > 0 {
            let a_bits = self.alpha.to_bits();
            let a_neg = (a_bits >> 63) != 0;
            let (sig_a, sh_a) = integer_parts(a_bits);
            let dst_limbs = if a_neg {
                &mut total_neg
            } else {
                &mut total_pos
            };

            let rm = self.b.try_strided_row_major();
            let cm = self.b.try_strided_col_major();
            let mut row_pos = [0_u64; ROW_WORDS];
            let mut row_neg = [0_u64; ROW_WORDS];
            let mut sq = [0_u64; 2 * ROW_WORDS + 1];

            for k in 0..t_len {
                row_pos.fill(0);
                row_neg.fill(0);
                if let Some((data, ld)) = rm {
                    let row = &data[k * ld..k * ld + n];
                    for (&bkj, &vj) in row.iter().zip(v.iter()) {
                        add_exact_row_prod(&mut row_pos, &mut row_neg, bkj, vj);
                    }
                } else if let Some((data, ld)) = cm {
                    for (j, &vj) in v.iter().enumerate().take(n) {
                        add_exact_row_prod(&mut row_pos, &mut row_neg, data[j * ld + k], vj);
                    }
                } else {
                    for (j, &vj) in v.iter().enumerate().take(n) {
                        add_exact_row_prod(&mut row_pos, &mut row_neg, self.b[(k, j)], vj);
                    }
                }

                let Some((mag, _, msb)) = difference_words(&row_pos, &row_neg) else {
                    continue;
                };
                let hi_word = msb / 64;
                let mut lo_word = 0_usize;
                while lo_word < hi_word && mag[lo_word] == 0 {
                    lo_word += 1;
                }
                let active = &mag[lo_word..=hi_word];
                let len = active.len();
                let sq_len = 2 * len;
                sq[..=sq_len].fill(0);

                for (p, &ap_u64) in active.iter().enumerate() {
                    if ap_u64 == 0 {
                        continue;
                    }
                    let ap = u128::from(ap_u64);
                    let mut carry = 0_u128;
                    for (q, &aq_u64) in active.iter().enumerate() {
                        let acc = ap * u128::from(aq_u64) + u128::from(sq[p + q]) + carry;
                        sq[p + q] = acc as u64;
                        carry = acc >> 64;
                    }
                    sq[p + len] = carry as u64;
                }

                let mut mul_carry = 0_u128;
                for word in &mut sq[..sq_len] {
                    let acc = u128::from(*word) * u128::from(sig_a) + mul_carry;
                    *word = acc as u64;
                    mul_carry = acc >> 64;
                }
                sq[sq_len] = mul_carry as u64;
                add_shifted_words(dst_limbs, &sq[..=sq_len], 128 * lo_word + sh_a);
            }
        }

        for (i, &vi) in v.iter().enumerate() {
            if vi == 0.0 {
                continue;
            }
            let di = self.diag_at(i);
            if di == 0.0 {
                continue;
            }
            let db = di.to_bits();
            let vb = vi.to_bits();
            let (sd, shd) = integer_parts(db);
            let (sv, shv) = integer_parts(vb);
            let v_sq = u128::from(sv) * u128::from(sv);
            let w0 = v_sq as u64;
            let w1 = (v_sq >> 64) as u64;
            let p0 = u128::from(w0) * u128::from(sd);
            let p1 = u128::from(w1) * u128::from(sd) + (p0 >> 64);
            let words = [p0 as u64, p1 as u64, (p1 >> 64) as u64];
            let diag_limbs = if (db >> 63) != 0 {
                &mut total_neg
            } else {
                &mut total_pos
            };
            add_shifted_words(diag_limbs, &words, 2148 + shd + 2 * shv);
        }

        let Some((mag, sign, msb)) = difference_words(&total_pos, &total_neg) else {
            return Ok(0.0);
        };
        let value = round_fixed_binary64(&mag, sign, msb, TOTAL_UNIT);
        if value == 0.0 || !value.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "LowRankPlusDiag::quad_form is outside the representable f64 range"
                    .to_owned(),
            });
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Col, Error, Mat, MatRef, Par, Workspace, norm::scale_by_pow2_exp};

    use super::LowRankPlusDiag;
    use crate::{dot, gemv, quad_form, syrk_plus_diag_into};

    fn pow2(e: i32) -> f64 {
        scale_by_pow2_exp(1.0, e)
    }

    #[test]
    fn dense_parity_across_shapes_layouts_and_diagonals() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 1), (3, 7), (7, 3)]
        } else {
            &[(1, 1), (1, 6), (3, 8), (5, 5), (9, 4), (67, 9)]
        };

        for &(t_len, n) in shapes {
            let b_cm = Mat::from_fn(t_len, n, |k, j| {
                ((k * 7 + j * 13 + 3) % 29) as f64 * 0.125 - 1.75
            });
            let b_rm = b_cm.to_row_major();

            // Padded strided view with poisoned NaNs outside the active submatrix.
            let mut padded_cm = Mat::from_fn(t_len + 2, n + 2, |_, _| f64::NAN);
            for j in 0..n {
                for k in 0..t_len {
                    padded_cm[(k + 1, j + 1)] = b_cm[(k, j)];
                }
            }
            let b_sub_cm = padded_cm.as_ref().submatrix(1, 1, t_len, n).unwrap();
            let padded_rm = padded_cm.to_row_major();
            let b_sub_rm = padded_rm.as_ref().submatrix(1, 1, t_len, n).unwrap();

            let v: Vec<f64> = (0..n)
                .map(|i| ((i * 11 + 5) % 19) as f64 * 0.25 - 2.0)
                .collect();
            let vec_diag: Vec<f64> = (0..n)
                .map(|i| ((i * 5 + 2) % 13) as f64 * 0.3 - 1.1)
                .collect();

            for alpha in [1.75, -0.625, 0.0] {
                let mut dense = Mat::<f64>::zeros(n, n);
                let mut dense_ws = Workspace::new();

                // 1. Vector diagonal parity across all 4 layouts of B.
                syrk_plus_diag_into(
                    dense.as_mut(),
                    &vec_diag,
                    alpha,
                    b_cm.as_ref(),
                    Par::Seq,
                    &mut dense_ws,
                )
                .unwrap();
                let want_mv = gemv(dense.as_ref(), &v).unwrap();
                let want_qf = quad_form(&v, dense.as_ref()).unwrap();

                for view in [b_cm.as_ref(), b_rm.as_ref(), b_sub_cm, b_sub_rm] {
                    let op = LowRankPlusDiag::with_diag(alpha, view, &vec_diag).unwrap();
                    assert_eq!(op.dim(), n);
                    assert_eq!(op.rank_dim(), t_len);
                    assert_eq!(op.alpha(), alpha);
                    assert_eq!(op.factor().shape(), (t_len, n));

                    let mut ws = Workspace::with_capacity_bytes(op.workspace_bytes()).unwrap();
                    let cap_before = ws.capacity_bytes();
                    let mut out = vec![f64::NAN; n];
                    op.matvec_into(&v, &mut out, &mut ws).unwrap();
                    assert_eq!(ws.capacity_bytes(), cap_before);

                    let got_alloc = op.matvec(&v).unwrap();
                    for i in 0..n {
                        assert!((out[i] - got_alloc[i]).abs() <= 1e-15);
                        let scale = want_mv[i].abs().max(1.0);
                        assert!(
                            (out[i] - want_mv[i]).abs() <= 1e-13 * scale,
                            "matvec mismatch at i={i}: got={} want={}",
                            out[i],
                            want_mv[i]
                        );
                    }

                    let qf_ws = op.quad_form_with_workspace(&v, &mut ws).unwrap();
                    let qf_direct = op.quad_form(&v).unwrap();
                    assert_eq!(ws.capacity_bytes(), cap_before);
                    assert_eq!(qf_ws.to_bits(), qf_direct.to_bits());
                    let q_scale = want_qf.abs().max(1.0);
                    assert!(
                        (qf_ws - want_qf).abs() <= 1e-13 * q_scale,
                        "quad_form mismatch: got={qf_ws} want={want_qf}"
                    );
                    let v_dot_hv = dot(&v, &out).unwrap();
                    assert!((qf_ws - v_dot_hv).abs() <= 1e-13 * q_scale);
                }

                // 2. Scalar diagonal parity across d = 0.0, positive, and negative.
                for d_scalar in [0.0, 2.25, -1.5] {
                    let scalar_vec = vec![d_scalar; n];
                    syrk_plus_diag_into(
                        dense.as_mut(),
                        &scalar_vec,
                        alpha,
                        b_cm.as_ref(),
                        Par::Seq,
                        &mut dense_ws,
                    )
                    .unwrap();
                    let want_mv = gemv(dense.as_ref(), &v).unwrap();
                    let want_qf = quad_form(&v, dense.as_ref()).unwrap();

                    for view in [b_cm.as_ref(), b_rm.as_ref(), b_sub_cm, b_sub_rm] {
                        let op = LowRankPlusDiag::with_scalar_diag(alpha, view, d_scalar).unwrap();
                        let mut ws = Workspace::with_capacity_bytes(op.workspace_bytes()).unwrap();
                        let mut out = vec![f64::INFINITY; n];
                        op.matvec_into(&v, &mut out, &mut ws).unwrap();
                        let got_alloc = op.matvec(&v).unwrap();
                        for i in 0..n {
                            assert_eq!(out[i].to_bits(), got_alloc[i].to_bits());
                            let scale = want_mv[i].abs().max(1.0);
                            assert!((out[i] - want_mv[i]).abs() <= 1e-13 * scale);
                        }
                        let qf = op.quad_form_with_workspace(&v, &mut ws).unwrap();
                        assert_eq!(qf.to_bits(), op.quad_form(&v).unwrap().to_bits());
                        assert!((qf - want_qf).abs() <= 1e-13 * want_qf.abs().max(1.0));
                    }
                }
            }
        }
    }

    #[test]
    fn edge_cases_zero_dims_zero_alpha_and_zero_diag() {
        let mut ws = Workspace::new();

        // N = 0 with T = 0, T = 5, and T = usize::MAX (empty 0-column view).
        for t_len in [0, 5, usize::MAX] {
            let empty_b = MatRef::from_strided_slice(&[], t_len, 0, 0, 0).unwrap();
            let op_s = LowRankPlusDiag::with_scalar_diag(2.0, empty_b, 3.0).unwrap();
            let op_v = LowRankPlusDiag::with_diag(2.0, empty_b, &[]).unwrap();
            for op in [op_s, op_v] {
                assert_eq!(op.dim(), 0);
                assert_eq!(op.rank_dim(), t_len);
                assert_eq!(op.workspace_bytes(), 0);
                let mut out: [f64; 0] = [];
                op.matvec_into(&[], &mut out, &mut ws).unwrap();
                assert_eq!(op.matvec(&[]).unwrap(), Col::zeros(0));
                assert_eq!(op.quad_form(&[]).unwrap(), 0.0);
                assert_eq!(op.quad_form_with_workspace(&[], &mut ws).unwrap(), 0.0);
            }
        }

        // T = 0, N = 4 (pure diagonal operator).
        let b_t0 = MatRef::from_col_major_slice(&[], 0, 4).unwrap();
        let diag = [-2.0, 0.0, 1.5, 4.0];
        let v = [3.0, -5.0, 2.0, -0.5];
        let op = LowRankPlusDiag::with_diag(7.0, b_t0, &diag).unwrap();
        assert_eq!(op.dim(), 4);
        assert_eq!(op.rank_dim(), 0);
        assert_eq!(op.workspace_bytes(), 0);
        let mut out = [f64::NAN; 4];
        op.matvec_into(&v, &mut out, &mut ws).unwrap();
        assert_eq!(out, [-6.0, 0.0, 3.0, -2.0]);
        assert_eq!(op.matvec(&v).unwrap().as_slice(), &[-6.0, 0.0, 3.0, -2.0]);
        // (-2)*9 + 0*25 + 1.5*4 + 4*0.25 = -18 + 6 + 1 = -11
        assert_eq!(op.quad_form(&v).unwrap(), -11.0);
        assert_eq!(op.quad_form_with_workspace(&v, &mut ws).unwrap(), -11.0);

        // Zero scalar diagonal + T = 0 overwrites NaN destination cleanly with zeros.
        let op_z = LowRankPlusDiag::with_scalar_diag(1.0, b_t0, 0.0).unwrap();
        out.fill(f64::NAN);
        op_z.matvec_into(&v, &mut out, &mut ws).unwrap();
        assert_eq!(out, [0.0; 4]);
        assert_eq!(op_z.quad_form(&v).unwrap(), 0.0);

        // Nullspace vector (B * v == 0 while v != 0 and diag == 0) returns exact 0.0.
        let b_null = MatRef::from_row_major_slice(&[1.0, -1.0], 1, 2).unwrap();
        let op_null = LowRankPlusDiag::with_scalar_diag(3.0, b_null, 0.0).unwrap();
        assert_eq!(op_null.quad_form(&[2.5, 2.5]).unwrap(), 0.0);
    }

    #[test]
    fn extreme_scales_and_subnormals_without_spurious_overflow_or_underflow() {
        let mut ws = Workspace::new();

        // 1. Intermediate (B v)_0 = 1e200 is finite, (B v)_0^2 = 1e400 overflows f64,
        //    but alpha = 1e-200 brings alpha * ||B v||^2 + d * ||v||^2 back to 1e200.
        let b1 = MatRef::from_row_major_slice(&[3.0, 4.0], 1, 2).unwrap();
        let op1 = LowRankPlusDiag::with_scalar_diag(1e-200, b1, 1e-200).unwrap();
        let v_hi = [1e200, 0.0];
        let q1 = op1.quad_form_with_workspace(&v_hi, &mut ws).unwrap();
        // 1e-200 * (3e200)^2 + 1e-200 * (1e200)^2 = 10 * 1e200 = 1e201
        assert!((q1 / 1e201 - 1.0).abs() <= 4.0 * f64::EPSILON);
        let y1 = op1.matvec(&v_hi).unwrap();
        // y[0] = 1e-200 * 9 * 1e200 + 1e-200 * 1e200 = 10.0, y[1] = 1e-200 * 12 * 1e200 = 12.0
        assert!((y1[0] - 10.0).abs() <= 4.0 * f64::EPSILON);
        assert!((y1[1] - 12.0).abs() <= 4.0 * f64::EPSILON);

        // 2. Intermediate (B v)_0 = 2^-800 squared is 2^-1600 (far below 2^-1074),
        //    rescued by alpha = 2^1000 -> exact 2^-600.
        let b2_data = [pow2(-400)];
        let b2 = MatRef::from_col_major_slice(&b2_data, 1, 1).unwrap();
        let op2 = LowRankPlusDiag::with_scalar_diag(pow2(1000), b2, 0.0).unwrap();
        assert_eq!(op2.quad_form(&[pow2(-400)]).unwrap(), pow2(-600));
        assert_eq!(op2.matvec(&[pow2(-400)]).unwrap()[0], pow2(-200));

        // 3. Intermediate (B v)_0 = 2^1200 (above f64::MAX), rescued in matvec by alpha = 2^-1000.
        let b3_data = [pow2(600)];
        let b3 = MatRef::from_col_major_slice(&b3_data, 1, 1).unwrap();
        let op3 = LowRankPlusDiag::with_scalar_diag(pow2(-1000), b3, 0.0).unwrap();
        assert_eq!(op3.matvec(&[pow2(600)]).unwrap()[0], pow2(800));

        // 4. Least subnormal u = 2^-1074 preserved without flushing.
        let u = f64::from_bits(1);
        let b_unit = MatRef::from_col_major_slice(&[1.0], 1, 1).unwrap();
        let op_sub = LowRankPlusDiag::with_scalar_diag(u, b_unit, 0.0).unwrap();
        assert_eq!(op_sub.quad_form(&[1.0]).unwrap().to_bits(), 1);
        assert_eq!(op_sub.matvec(&[1.0]).unwrap()[0].to_bits(), 1);

        // 5. Multi-row T = 70 > STACK_SCRATCH_LEN (64) at extreme scale (1e-200 and 1e200),
        //    including an ultra-wide exponent span across rows of B * v.
        let t_big = 70;
        let b_wide = Mat::from_fn(t_big, 2, |k, j| {
            if k == 0 && j == 0 {
                pow2(600)
            } else if k == t_big - 1 && j == 1 {
                pow2(-600)
            } else {
                0.0
            }
        });
        let d_wide = [0.0, pow2(601)];
        let op_wide = LowRankPlusDiag::with_diag(pow2(-600), b_wide.as_ref(), &d_wide).unwrap();
        let v_wide = [pow2(-300), pow2(-300)];
        let mut wide_ws = Workspace::with_capacity_bytes(op_wide.workspace_bytes()).unwrap();
        let wide_cap_before = wide_ws.capacity_bytes();
        // Row 0: (B v)_0 = 2^300 -> alpha * B[0,0] * t_0 = 2^-600 * 2^600 * 2^300 = 2^300.
        // Row 69: (B v)_69 = 2^-900 -> alpha * B[69,1] * t_69 = 2^-600 * 2^-600 * 2^-900 (negligible next to d_1 v_1 = 2^301).
        let mut out_wide = [0.0; 2];
        op_wide
            .matvec_into(&v_wide, &mut out_wide, &mut wide_ws)
            .unwrap();
        assert_eq!(wide_ws.capacity_bytes(), wide_cap_before);
        assert_eq!(out_wide, [pow2(300), pow2(301)]);
        assert_eq!(
            op_wide.matvec(&v_wide).unwrap().as_slice(),
            &[pow2(300), pow2(301)]
        );
        // quad_form: 2^-600 * (2^600 + 2^-1800) + 2^601 * 2^-600 = 1.0 + 2.0 = 3.0
        assert_eq!(
            op_wide
                .quad_form_with_workspace(&v_wide, &mut wide_ws)
                .unwrap(),
            3.0
        );
        assert_eq!(wide_ws.capacity_bytes(), wide_cap_before);
        assert_eq!(op_wide.quad_form(&v_wide).unwrap(), 3.0);

        // 6. Regression for T = 65 > STACK_SCRATCH_LEN (64) ultra-wide multi-row span (> 1023 binades,
        //    both `!safe_op` and `safe_op && !safe_v`) with pre-sized `op.workspace_bytes()` (zero growth).
        for (b_exp, v_exp, want_0, want_1) in [
            (300, 300, pow2(900), pow2(-900)),
            (100, 500, pow2(700), pow2(-700)),
        ] {
            let b65 = Mat::from_fn(65, 2, |k, j| {
                if k == 0 && j == 0 {
                    pow2(b_exp)
                } else if k == 1 && j == 1 {
                    pow2(-b_exp)
                } else {
                    0.0
                }
            });
            let op65 = LowRankPlusDiag::with_scalar_diag(1.0, b65.as_ref(), 0.0).unwrap();
            let mut ws65 = Workspace::with_capacity_bytes(op65.workspace_bytes()).unwrap();
            let cap65 = ws65.capacity_bytes();
            let mut out65 = [f64::NAN; 2];
            op65.matvec_into(&[pow2(v_exp), pow2(-v_exp)], &mut out65, &mut ws65)
                .unwrap();
            assert_eq!(ws65.capacity_bytes(), cap65);
            assert_eq!(out65, [want_0, want_1]);
            assert_eq!(
                op65.matvec(&[pow2(v_exp), pow2(-v_exp)])
                    .unwrap()
                    .as_slice(),
                &[want_0, want_1]
            );
        }
    }

    #[test]
    fn heavy_mixed_sign_cancellation_recovers_exact_unit_residual() {
        let mut ws = Workspace::new();

        // 1. Positive alpha * ||B v||^2 (1e20 + 1.0) cancelling negative sum d_i v_i^2 (-1e20) -> 1.0.
        let b1 = MatRef::from_row_major_slice(&[1e10, 0.0, 0.0, 1.0], 2, 2).unwrap();
        let op1 = LowRankPlusDiag::with_diag(1.0, b1, &[-1e20, 0.0]).unwrap();
        assert_eq!(op1.quad_form(&[1.0, 1.0]).unwrap(), 1.0);
        assert_eq!(
            op1.quad_form_with_workspace(&[1.0, 1.0], &mut ws).unwrap(),
            1.0
        );

        // 2. Negative alpha * ||B v||^2 (-1e20) cancelling positive sum d_i v_i^2 (1e20 + 1.0) -> 1.0.
        let b2 = MatRef::from_row_major_slice(&[1e10, 0.0], 1, 2).unwrap();
        let op2 = LowRankPlusDiag::with_diag(-1.0, b2, &[1e20, 1.0]).unwrap();
        assert_eq!(op2.quad_form(&[1.0, 1.0]).unwrap(), 1.0);

        // 3. Low bit of single row square: (2^30 + 1)^2 = 2^60 + 2^31 + 1 cancelling -(2^60 + 2^31) -> 1.0.
        let b3_data = [pow2(30), 1.0];
        let b3 = MatRef::from_row_major_slice(&b3_data, 1, 2).unwrap();
        let d3 = [-(pow2(60) + pow2(31)), 0.0];
        let op3 = LowRankPlusDiag::with_diag(1.0, b3, &d3).unwrap();
        assert_eq!(op3.quad_form(&[1.0, 1.0]).unwrap(), 1.0);

        // 4. Intra-row cancellation inside B * v when signed sum vanishes OR when diag != 0 / other rows
        //    keep outer `signed > 0` (Blocking Bug 1A regressions across row-major, col-major, and T > 64).
        let b4 = MatRef::from_row_major_slice(&[1e20, 1.0, -1e20], 1, 3).unwrap();
        let op4 = LowRankPlusDiag::with_scalar_diag(1.0, b4, 0.0).unwrap();
        assert_eq!(op4.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 1.0);

        let b4_diag_rm = Mat::from_row_major_slice(&[1e20, 1.0, -1e20], 1, 3).unwrap();
        let b4_diag_cm = b4_diag_rm.as_ref().to_owned_mat();
        for view in [b4_diag_rm.as_ref(), b4_diag_cm.as_ref()] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
            assert_eq!(op.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 4.0);
            assert_eq!(
                op.quad_form_with_workspace(&[1.0, 1.0, 1.0], &mut ws)
                    .unwrap(),
                4.0
            );
        }

        let row_80 = [pow2(80), 1.0e6, -pow2(80)];
        let b_80_rm = MatRef::from_row_major_slice(&row_80, 1, 3).unwrap();
        let b_80_cm2 = Mat::from_fn(2, 3, |k, j| if k == 0 { row_80[j] } else { 0.0 });
        let mut strided_80 = [0.0; 16];
        for (j, &val) in row_80.iter().enumerate() {
            strided_80[j * 5] = val;
        }
        let b_80_gen = MatRef::from_strided_slice(&strided_80, 2, 3, 2, 5).unwrap();
        for view in [b_80_rm, b_80_cm2.as_ref(), b_80_gen] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
            assert_eq!(op.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 1_000_000_000_003.0);
            assert_eq!(
                op.quad_form_with_workspace(&[1.0, 1.0, 1.0], &mut ws)
                    .unwrap(),
                1_000_000_000_003.0
            );
        }

        // Multi-row (including T = 66 > 64) where row 0 is well-conditioned and last row cancels.
        let t_multi = if cfg!(miri) { 5 } else { 66 };
        let b_multi_cm = Mat::from_fn(t_multi, 3, |k, j| {
            if k == 0 {
                [2.0, 0.0, 0.0][j]
            } else if k == t_multi - 1 {
                [1e20, 1.0e3, -1e20][j]
            } else {
                0.0
            }
        });
        let b_multi_rm = b_multi_cm.to_row_major();
        for view in [b_multi_cm.as_ref(), b_multi_rm.as_ref()] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
            assert_eq!(op.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 1_000_007.0);
        }

        // 5. Intra-diagonal same-lane cancellation across 4-way lanes: indices 0, 4, 8 cancel, leaving 1.0.
        let b5 = MatRef::from_col_major_slice(&[], 0, 9).unwrap();
        let mut d5 = [0.0; 9];
        d5[0] = 1e20;
        d5[4] = 1.0;
        d5[8] = -1e20;
        let op5 = LowRankPlusDiag::with_diag(0.0, b5, &d5).unwrap();
        assert_eq!(op5.quad_form(&[1.0; 9]).unwrap(), 1.0);

        // 6. Extreme-exponent cross-term beyond f64::MAX AND 600 bits wide:
        //    (2^600 + 1)^2 - (2^600)^2 - 2^601 = 2^1200 + 2^601 + 1 - 2^1200 - 2^601 == 1.0!
        let b6 = MatRef::from_row_major_slice(&[1.0, 1.0], 1, 2).unwrap();
        let d6 = [-1.0, -pow2(601)];
        let op6 = LowRankPlusDiag::with_diag(1.0, b6, &d6).unwrap();
        assert_eq!(op6.quad_form(&[pow2(600), 1.0]).unwrap(), 1.0);

        // 7. Cancelling overflow above f64::MAX in matvec recovers exact finite entries.
        let b7_data = [pow2(600), 0.0];
        let b7 = MatRef::from_row_major_slice(&b7_data, 1, 2).unwrap();
        let d7 = [-pow2(600), 3.0];
        let op7 = LowRankPlusDiag::with_diag(pow2(-600), b7, &d7).unwrap();
        let mut out7 = [99.0; 2];
        op7.matvec_into(&[pow2(600), 1.0], &mut out7, &mut ws)
            .unwrap();
        assert_eq!(out7, [0.0, 3.0]);
    }

    #[test]
    fn fail_closed_validation_and_overflow_errors_preserve_outputs() {
        let mut ws = Workspace::new();
        let clean_b = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();

        // 1. Constructor dimension mismatch and oversized logical factor rejection.
        assert!(matches!(
            LowRankPlusDiag::with_diag(1.0, clean_b, &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        let huge_b = MatRef::from_strided_slice(&[1.0], usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            LowRankPlusDiag::with_scalar_diag(1.0, huge_b, 0.0),
            Err(Error::InvalidInput { .. })
        ));

        // 2. Constructor non-finite checks on alpha, diag, and B (canonical col-major offset).
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                LowRankPlusDiag::with_scalar_diag(bad, clean_b, 1.0),
                Err(Error::NonFiniteInput {
                    name: "alpha".into(),
                    index: 0,
                })
            );
            assert_eq!(
                LowRankPlusDiag::with_scalar_diag(1.0, clean_b, bad),
                Err(Error::NonFiniteInput {
                    name: "diag".into(),
                    index: 0,
                })
            );
            assert_eq!(
                LowRankPlusDiag::with_diag(1.0, clean_b, &[1.0, bad]),
                Err(Error::NonFiniteInput {
                    name: "diag".into(),
                    index: 1,
                })
            );
        }
        // Row-major [1.0, NaN; Inf, 4.0] has col-major entries [1.0, Inf, NaN, 4.0] -> earliest index 1.
        let bad_b_rm =
            MatRef::from_row_major_slice(&[1.0, f64::NAN, f64::INFINITY, 4.0], 2, 2).unwrap();
        assert_eq!(
            LowRankPlusDiag::with_scalar_diag(0.0, bad_b_rm, 1.0),
            Err(Error::NonFiniteInput {
                name: "b".into(),
                index: 1,
            })
        );

        // 3. Method dimension mismatch & non-finite v leave destination untouched.
        let op = LowRankPlusDiag::with_diag(1.0, clean_b, &[0.5, 1.5]).unwrap();
        let mut out = [99.0, -99.0];
        assert!(matches!(
            op.matvec_into(&[1.0], &mut out, &mut ws),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            op.matvec_into(&[1.0, 2.0], &mut out[..1], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            op.matvec(&[1.0, 2.0, 3.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            op.quad_form(&[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            op.quad_form_with_workspace(&[1.0, 2.0, 3.0], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert_eq!(
            op.matvec_into(&[1.0, f64::NAN], &mut out, &mut ws),
            Err(Error::NonFiniteInput {
                name: "v".into(),
                index: 1,
            })
        );
        assert_eq!(
            op.quad_form(&[f64::NEG_INFINITY, 1.0]),
            Err(Error::NonFiniteInput {
                name: "v".into(),
                index: 0,
            })
        );
        assert_eq!(out, [99.0, -99.0]);

        // 4. Genuine overflow and nonzero underflow fail closed with NumericalInstability
        //    (never returning Ok(inf) or flushing a nonzero extreme result) and preserve `out`.
        let b_1 = MatRef::from_col_major_slice(&[1e200], 1, 1).unwrap();
        let op_ovf = LowRankPlusDiag::with_scalar_diag(1.0, b_1, 0.0).unwrap();
        let mut out1 = [77.0];
        assert!(matches!(
            op_ovf.quad_form(&[1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_ovf.matvec_into(&[1.0], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out1, [77.0]);

        let b_udf = MatRef::from_col_major_slice(&[1e-200], 1, 1).unwrap();
        let op_udf = LowRankPlusDiag::with_scalar_diag(1.0, b_udf, 0.0).unwrap();
        assert!(matches!(
            op_udf.quad_form(&[1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_udf.matvec_into(&[1.0], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out1, [77.0]);

        // Pure diagonal overflow & underflow when alpha = 0.0 also fail closed without mutating `out`.
        let op_diag_ovf = LowRankPlusDiag::with_scalar_diag(0.0, b_1, f64::MAX).unwrap();
        assert!(matches!(
            op_diag_ovf.matvec_into(&[2.0], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_diag_ovf.quad_form(&[2.0]),
            Err(Error::NumericalInstability { .. })
        ));
        let op_diag_udf = LowRankPlusDiag::with_scalar_diag(0.0, b_1, f64::from_bits(1)).unwrap();
        assert!(matches!(
            op_diag_udf.matvec_into(&[0.5], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_diag_udf.quad_form(&[0.5]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out1, [77.0]);
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum QuadTier {
        FastTree,
        CompensatedEft,
        ExactFixedPoint,
    }

    impl LowRankPlusDiag<'_> {
        fn quad_form_classified(&self, v: &[f64]) -> linearspan_core::Result<(f64, QuadTier)> {
            let n = self.dim();
            if v.len() != n {
                return Err(Error::DimensionMismatch {
                    context: "LowRankPlusDiag::quad_form vector length".to_owned(),
                    expected: n,
                    actual: v.len(),
                });
            }
            if n == 0 {
                return Ok((0.0, QuadTier::FastTree));
            }
            let safe_v = super::safe_slice("v", v)?;
            if self.safe_op && safe_v {
                if let Some(q) = self.fast_quad_form(v) {
                    return Ok((q, QuadTier::FastTree));
                }
                if let Some(q) = self.compensated_quad_form_safe(v) {
                    return Ok((q, QuadTier::CompensatedEft));
                }
            }
            Ok((self.exact_quad_form(v)?, QuadTier::ExactFixedPoint))
        }
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_uniform01(&mut self) -> f64 {
            let u = (self.next_u64() >> 11) as f64 * f64::from_bits((1023 - 53) << 52);
            u.max(1e-15)
        }

        fn next_normal(&mut self) -> f64 {
            let u1 = self.next_uniform01();
            let u2 = self.next_uniform01();
            (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
        }
    }

    #[test]
    fn issue39_gaussian_fast_tree_zero_fallback_and_certified_accuracy() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 64), (3, 129), (16, 128), (17, 131)]
        } else {
            &[
                (1, 2000),
                (3, 2000),
                (16, 1999),
                (16, 2000),
                (16, 2001),
                (17, 2000),
                (17, 2001),
                (64, 2000),
                (64, 10000),
            ]
        };

        let mut rng = SplitMix64(0x39_2026_0001);
        for &(k_rows, n_cols) in shapes {
            let b_cm = Mat::from_fn(k_rows, n_cols, |_, _| rng.next_normal());
            let b_rm = b_cm.to_row_major();
            let v: Vec<f64> = (0..n_cols).map(|_| rng.next_normal()).collect();
            let d_vec: Vec<f64> = (0..n_cols)
                .map(|_| 0.25 + 3.75 * rng.next_uniform01())
                .collect();

            // Padded strided views with poisoned NaN padding.
            let mut pad_cm = Mat::from_fn(k_rows + 2, n_cols + 2, |_, _| f64::NAN);
            for j in 0..n_cols {
                for k in 0..k_rows {
                    pad_cm[(k + 1, j + 1)] = b_cm[(k, j)];
                }
            }
            let sub_cm = pad_cm.as_ref().submatrix(1, 1, k_rows, n_cols).unwrap();
            let pad_rm = pad_cm.to_row_major();
            let sub_rm = pad_rm.as_ref().submatrix(1, 1, k_rows, n_cols).unwrap();

            let alphas: &[f64] = if n_cols >= 10000 {
                &[1.75]
            } else {
                &[1.75, -0.5]
            };
            for &alpha in alphas {
                // Vector diagonal (d ~ U(0.25, 4.0)) and scalar diagonal (d = 0.0).
                let op_ref_vec = LowRankPlusDiag::with_diag(alpha, b_cm.as_ref(), &d_vec).unwrap();
                let exact_vec = op_ref_vec.exact_quad_form(&v).unwrap();
                let op_ref_zero =
                    LowRankPlusDiag::with_scalar_diag(alpha, b_cm.as_ref(), 0.0).unwrap();
                let exact_zero = op_ref_zero.exact_quad_form(&v).unwrap();

                for (name, view) in [
                    ("cm", b_cm.as_ref()),
                    ("rm", b_rm.as_ref()),
                    ("sub_cm", sub_cm),
                    ("sub_rm", sub_rm),
                ] {
                    let op_v = LowRankPlusDiag::with_diag(alpha, view, &d_vec).unwrap();
                    let (q_v, tier_v) = op_v.quad_form_classified(&v).unwrap();
                    assert_eq!(
                        tier_v,
                        QuadTier::FastTree,
                        "expected FastTree on ({k_rows}x{n_cols}) {name} alpha={alpha} vec-diag"
                    );
                    assert_eq!(q_v.to_bits(), op_v.quad_form(&v).unwrap().to_bits());
                    let rel_v = (q_v - exact_vec).abs() / exact_vec.abs().max(1.0);
                    assert!(
                        rel_v <= 1e-12,
                        "({k_rows}x{n_cols}) {name} vec-diag rel_err={rel_v:e} > 1e-12"
                    );

                    let op_z = LowRankPlusDiag::with_scalar_diag(alpha, view, 0.0).unwrap();
                    let (q_z, tier_z) = op_z.quad_form_classified(&v).unwrap();
                    assert_eq!(
                        tier_z,
                        QuadTier::FastTree,
                        "expected FastTree on ({k_rows}x{n_cols}) {name} alpha={alpha} d=0"
                    );
                    let rel_z = (q_z - exact_zero).abs() / exact_zero.abs().max(1.0);
                    assert!(
                        rel_z <= 1e-12,
                        "({k_rows}x{n_cols}) {name} d=0 rel_err={rel_z:e} > 1e-12"
                    );
                }
            }
        }
    }

    #[test]
    fn tier2_compensated_eft_handoff_on_moderate_cancellation() {
        let (k_rows, n_cols) = if cfg!(miri) { (4, 64) } else { (16, 2000) };
        let mut rng = SplitMix64(0x71e2_cafe);

        // 1. Uncentered design B[k, j] = 1e6 + perturbation with exact zero-sum v (paired ±x).
        let b_cm = Mat::from_fn(k_rows, n_cols, |_, _| 1.0e6 + rng.next_normal());
        let b_rm = b_cm.to_row_major();
        let mut v = vec![0.0_f64; n_cols];
        for pair in v.as_chunks_mut::<2>().0 {
            let x = rng.next_normal();
            pair[0] = x;
            pair[1] = -x;
        }
        for (name, view) in [("cm", b_cm.as_ref()), ("rm", b_rm.as_ref())] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 0.0).unwrap();
            let (q, tier) = op.quad_form_classified(&v).unwrap();
            assert_eq!(
                tier,
                QuadTier::CompensatedEft,
                "expected CompensatedEft on uncentered design ({name})"
            );
            let exact = op.exact_quad_form(&v).unwrap();
            let rel = (q - exact).abs() / exact.abs().max(1.0);
            assert!(
                rel <= 1e-13,
                "uncentered design ({name}) rel_err={rel:e} > 1e-13"
            );
        }

        // 2. Indefinite outer cancellation: alpha * ||B v||^2 ≈ -sum d_i v_i^2 * (1 + 1e-7).
        let b_ind_cm = Mat::from_fn(k_rows, n_cols, |_, _| rng.next_normal());
        let b_ind_rm = b_ind_cm.to_row_major();
        let op_pos = LowRankPlusDiag::with_scalar_diag(1.0, b_ind_cm.as_ref(), 0.0).unwrap();
        let lr_exact = op_pos.exact_quad_form(&v).unwrap();
        let v_norm2: f64 = v.iter().map(|x| x * x).sum();
        let d_cancel = -(lr_exact / v_norm2) / (1.0 + 1.0e-7);
        let d_vec = vec![d_cancel; n_cols];

        for (name, view) in [("cm", b_ind_cm.as_ref()), ("rm", b_ind_rm.as_ref())] {
            let op_s = LowRankPlusDiag::with_scalar_diag(1.0, view, d_cancel).unwrap();
            let (qs, tiers) = op_s.quad_form_classified(&v).unwrap();
            assert_eq!(
                tiers,
                QuadTier::CompensatedEft,
                "indefinite scalar ({name})"
            );
            let exact_s = op_s.exact_quad_form(&v).unwrap();
            assert!((qs - exact_s).abs() <= 1e-13 * exact_s.abs());

            let op_v = LowRankPlusDiag::with_diag(1.0, view, &d_vec).unwrap();
            let (qv, tierv) = op_v.quad_form_classified(&v).unwrap();
            assert_eq!(tierv, QuadTier::CompensatedEft, "indefinite vec ({name})");
            let exact_v = op_v.exact_quad_form(&v).unwrap();
            assert!((qv - exact_v).abs() <= 1e-13 * exact_v.abs());
        }
    }

    #[test]
    fn tier3_catastrophic_cancellation_exact_zero_and_extreme_scales() {
        // 1. Intra-row cancellation near 1e-16 and beyond: 1e16 (exact via EFT/Exact) and
        //    1e18 / 1e20 / 2^80 (strictly Tier 3 ExactFixedPoint, 0-ULP exact).
        let b16 = MatRef::from_row_major_slice(&[1e16, 1.0, -1e16], 1, 3).unwrap();
        let op16 = LowRankPlusDiag::with_scalar_diag(1.0, b16, 0.0).unwrap();
        let (q16, t16) = op16.quad_form_classified(&[1.0, 1.0, 1.0]).unwrap();
        assert_ne!(t16, QuadTier::FastTree);
        assert_eq!(q16, 1.0);

        for row in [
            [1e18, 1.0, -1e18],
            [1e20, 1.0, -1e20],
            [pow2(80), 1e6, -pow2(80)],
        ] {
            let b_rm = MatRef::from_row_major_slice(&row, 1, 3).unwrap();
            let b_cm = Mat::from_fn(2, 3, |k, j| if k == 0 { row[j] } else { 0.0 });
            let want_d0 = row[1] * row[1];
            for view in [b_rm, b_cm.as_ref()] {
                let op0 = LowRankPlusDiag::with_scalar_diag(1.0, view, 0.0).unwrap();
                let (q0, tier0) = op0.quad_form_classified(&[1.0, 1.0, 1.0]).unwrap();
                assert_eq!(tier0, QuadTier::ExactFixedPoint);
                assert_eq!(q0.to_bits(), want_d0.to_bits());

                let op1 = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
                let (q1, tier1) = op1.quad_form_classified(&[1.0, 1.0, 1.0]).unwrap();
                assert_eq!(tier1, QuadTier::ExactFixedPoint);
                assert_eq!(q1.to_bits(), (want_d0 + 3.0).to_bits());
            }
        }

        // 2. Exact-zero cancellation (nullspace and outer alpha * ||Bv||^2 + sum d_i v_i^2 == 0)
        //    must return +0.0 (to_bits() == 0) via ExactFixedPoint.
        let b_null = MatRef::from_row_major_slice(&[1.0, -1.0], 1, 2).unwrap();
        let op_null = LowRankPlusDiag::with_scalar_diag(3.0, b_null, 0.0).unwrap();
        let (qn, tn) = op_null.quad_form_classified(&[2.5, 2.5]).unwrap();
        assert_eq!(tn, QuadTier::ExactFixedPoint);
        assert_eq!(qn.to_bits(), 0);

        let b_outer_zero = MatRef::from_row_major_slice(&[3.0, 4.0], 1, 2).unwrap();
        let op_outer_zero = LowRankPlusDiag::with_diag(1.0, b_outer_zero, &[-49.0, 0.0]).unwrap();
        let (qo, to) = op_outer_zero.quad_form_classified(&[1.0, 1.0]).unwrap();
        assert_eq!(to, QuadTier::ExactFixedPoint);
        assert_eq!(qo.to_bits(), 0);

        // 3. Low-bit square cancellation & cross-exponent cancellation (Tier 3 exact 1.0).
        let b_low_data = [pow2(30), 1.0];
        let d_low = [-(pow2(60) + pow2(31)), 0.0];
        let b_low = MatRef::from_row_major_slice(&b_low_data, 1, 2).unwrap();
        let op_low = LowRankPlusDiag::with_diag(1.0, b_low, &d_low).unwrap();
        let (ql, tl) = op_low.quad_form_classified(&[1.0, 1.0]).unwrap();
        assert_eq!(tl, QuadTier::ExactFixedPoint);
        assert_eq!(ql.to_bits(), 1.0_f64.to_bits());

        let d_cross = [-1.0, -pow2(601)];
        let b_cross = MatRef::from_row_major_slice(&[1.0, 1.0], 1, 2).unwrap();
        let op_cross = LowRankPlusDiag::with_diag(1.0, b_cross, &d_cross).unwrap();
        let (qc, tc) = op_cross.quad_form_classified(&[pow2(600), 1.0]).unwrap();
        assert_eq!(tc, QuadTier::ExactFixedPoint);
        assert_eq!(qc.to_bits(), 1.0_f64.to_bits());

        // 4. Extreme scales 1e±300 & subnormal 2^-1074 go straight to Tier 3 ExactFixedPoint.
        let b_hi = MatRef::from_col_major_slice(&[1e200], 1, 1).unwrap();
        let op_hi = LowRankPlusDiag::with_scalar_diag(1e-300, b_hi, 0.0).unwrap();
        let (q_hi, t_hi) = op_hi.quad_form_classified(&[1e100]).unwrap();
        assert_eq!(t_hi, QuadTier::ExactFixedPoint);
        assert!((q_hi / 1e300 - 1.0).abs() <= 4.0 * f64::EPSILON);

        let b_lo = MatRef::from_col_major_slice(&[1e-200], 1, 1).unwrap();
        let op_lo = LowRankPlusDiag::with_scalar_diag(1e300, b_lo, 0.0).unwrap();
        let (q_lo, t_lo) = op_lo.quad_form_classified(&[1e-100]).unwrap();
        assert_eq!(t_lo, QuadTier::ExactFixedPoint);
        assert!((q_lo / 1e-300 - 1.0).abs() <= 4.0 * f64::EPSILON);

        let min_sub = f64::from_bits(1);
        let b_u = MatRef::from_col_major_slice(&[1.0], 1, 1).unwrap();
        let op_sub = LowRankPlusDiag::with_scalar_diag(min_sub, b_u, 0.0).unwrap();
        let (q_sub, t_sub) = op_sub.quad_form_classified(&[1.0]).unwrap();
        assert_eq!(t_sub, QuadTier::ExactFixedPoint);
        assert_eq!(q_sub.to_bits(), 1);
    }

    #[test]
    fn signed_zeros_odd_dimensions_and_general_strided_views_parity() {
        // -0.0 in B, v, diag, alpha never produces -0.0 on exact-zero quad_form.
        let b_nz = MatRef::from_row_major_slice(&[-0.0, -0.0, -0.0, -0.0], 2, 2).unwrap();
        let op_nz = LowRankPlusDiag::with_diag(-0.0, b_nz, &[-0.0, -0.0]).unwrap();
        assert_eq!(op_nz.quad_form(&[-0.0, -0.0]).unwrap().to_bits(), 0);
        let op_nz2 = LowRankPlusDiag::with_scalar_diag(-1.0, b_nz, -0.0).unwrap();
        assert_eq!(op_nz2.quad_form(&[-0.0, 0.0]).unwrap().to_bits(), 0);

        let ks: &[usize] = if cfg!(miri) {
            &[0, 1, 3, 17]
        } else {
            &[0, 1, 3, 16, 17, 65]
        };
        let ns: &[usize] = if cfg!(miri) {
            &[0, 1, 7, 129]
        } else {
            &[0, 1, 7, 127, 128, 129, 2000, 2001]
        };

        let mut ws = Workspace::new();
        for &k in ks {
            for &n in ns {
                let b_cm = Mat::from_fn(k, n, |r, c| {
                    ((r * 13 + c * 7 + 1) % 31) as f64 * 0.125 - 1.5
                });
                let b_rm = b_cm.to_row_major();
                let v: Vec<f64> = (0..n)
                    .map(|j| ((j * 5 + 3) % 19) as f64 * 0.25 - 2.0)
                    .collect();
                let d: Vec<f64> = (0..n).map(|j| 0.5 + (j % 7) as f64 * 0.25).collect();

                // Build general non-unit strided views (rs=3, cs=7) and (rs=7, cs=3) on compact sizes.
                let mut gen_buf1 = Vec::new();
                let mut gen_buf2 = Vec::new();
                let mut views: Vec<MatRef<'_, f64>> = vec![b_cm.as_ref(), b_rm.as_ref()];
                if k > 0 && n > 0 && k <= 17 && n <= 129 {
                    let (rs1, cs1) = (3_usize, 7_usize.max(3 * k + 1));
                    gen_buf1.resize((k - 1) * rs1 + (n - 1) * cs1 + 1, f64::NAN);
                    for r in 0..k {
                        for c in 0..n {
                            gen_buf1[r * rs1 + c * cs1] = b_cm[(r, c)];
                        }
                    }
                    views.push(MatRef::from_strided_slice(&gen_buf1, k, n, rs1, cs1).unwrap());

                    let (cs2, rs2) = (3_usize, 7_usize.max(3 * n + 1));
                    gen_buf2.resize((k - 1) * rs2 + (n - 1) * cs2 + 1, f64::NAN);
                    for r in 0..k {
                        for c in 0..n {
                            gen_buf2[r * rs2 + c * cs2] = b_cm[(r, c)];
                        }
                    }
                    views.push(MatRef::from_strided_slice(&gen_buf2, k, n, rs2, cs2).unwrap());
                }

                let mut want_q: Option<f64> = None;
                let mut want_y: Option<Vec<f64>> = None;
                for view in views {
                    let op = LowRankPlusDiag::with_diag(1.25, view, &d).unwrap();
                    let mut out = vec![f64::NAN; n];
                    op.matvec_into(&v, &mut out, &mut ws).unwrap();
                    let out_alloc = op.matvec(&v).unwrap();
                    for i in 0..n {
                        assert_eq!(out[i].to_bits(), out_alloc[i].to_bits());
                    }
                    let q1 = op.quad_form(&v).unwrap();
                    let q2 = op.quad_form_with_workspace(&v, &mut ws).unwrap();
                    assert_eq!(q1.to_bits(), q2.to_bits());

                    if let Some(wq) = want_q {
                        assert!((q1 - wq).abs() <= 1e-12 * wq.abs().max(1.0));
                    } else {
                        want_q = Some(q1);
                    }
                    if let Some(wy) = &want_y {
                        for i in 0..n {
                            assert!((out[i] - wy[i]).abs() <= 1e-12 * wy[i].abs().max(1.0));
                        }
                    } else {
                        want_y = Some(out);
                    }
                }
            }
        }
    }
}
