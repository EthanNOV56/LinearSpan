//! Exact determinant signs for Cholesky pivots and thin SVD rounding.
//! Cholesky certifies only the last pivot of each leading submatrix.
//! Each reconstruction uses enough 31-bit primes for a Hadamard bound.
use crate::error::{Error, Result};
use crate::exact::{integer_parts, scaled_triple_sum};
use crate::norm::{pow2_exponent, scale_by_pow2_exp};

/// Largest leading minor supported by the bounded Cholesky fallback.
pub const MAX_ORDER: usize = 64;
// Diagonal congruence shifts by -511..=537 per index. Each nonzero
// scaled entry has low bit >= -1074-2*511 and high bit <= 1 (otherwise
// a 2x2 principal minor rules out SPD). The row norm costs <= 3 more
// bits for sqrt(64). One sign bit and 30..31 bits per prime suffice.
const MAX_BITS: usize = (2098 + 3) * MAX_ORDER;
const MAX_DIGITS: usize = ((MAX_BITS + 1).div_ceil(30) * 31).div_ceil(32);

fn field_power(mut x: u64, mut exp: u64, p: u64) -> u64 {
    let mut out = 1;
    while exp != 0 {
        if exp & 1 != 0 {
            out = out * x % p;
        }
        exp >>= 1;
        x = x * x % p;
    }
    out
}

// Adjacent midpoint tests each start with the same small moduli. Sieve
// a single page of odd candidates once at compile time. An odd composite
// here has a divisor between 3 and sqrt(2^31 - 1), inclusive.
static FIRST_PRIMES: [u32; 512] = {
    const TOP: usize = (1 << 31) - 1;
    let mut composite = [false; 8192];
    let mut d = 3;
    while d * d <= TOP {
        // Find the first i with d dividing TOP - 2*i.
        let rem = TOP % d;
        let mut i = if rem.is_multiple_of(2) {
            rem / 2
        } else {
            (rem + d) / 2
        };
        while i < composite.len() {
            composite[i] = true;
            i += d;
        }
        d += 2;
    }
    let mut primes = [0; 512];
    let mut next = 0;
    let mut i = 0;
    while next < primes.len() {
        if !composite[i] {
            primes[next] = (TOP - 2 * i) as u32;
            next += 1;
        }
        i += 1;
    }
    primes
};

/// A proven 31-bit prime shared by spectral rank checks and
/// Cholesky certification. Private construction keeps products within u64.
#[derive(Clone, Copy, Debug)]
pub struct Prime31(u64);

impl Prime31 {
    /// Enumerate distinct primes above 2^30, largest first.
    pub fn descending() -> impl Iterator<Item = Self> {
        let mut p = u64::from(FIRST_PRIMES[FIRST_PRIMES.len() - 1]) - 2;
        FIRST_PRIMES
            .iter()
            .map(|&x| Self(u64::from(x)))
            .chain(core::iter::from_fn(move || {
                while p > 1 << 30 {
                    let candidate = p;
                    p -= 2;
                    let mut d = 3;
                    while d * d <= candidate && !candidate.is_multiple_of(d) {
                        d += 2;
                    }
                    if d * d > candidate {
                        return Some(Self(candidate));
                    }
                }
                None
            }))
    }

    /// Modulus for dense rank elimination.
    pub fn modulus(self) -> u64 {
        self.0
    }

    /// Reduce the integer x * 2^1074 for a prevalidated finite matrix entry.
    pub fn residue(self, x: f64) -> u64 {
        let (mantissa, shift) = integer_parts(x.to_bits());
        self.reduce(x, mantissa, shift as u64)
    }

    fn reduce(self, x: f64, mantissa: u64, shift: u64) -> u64 {
        let p = self.0;
        let r = (mantissa % p) * field_power(2, shift, p) % p;
        if x < 0. && r != 0 { p - r } else { r }
    }
}

// Nonzero finite value as an odd mantissa and a binary exponent.
fn odd(x: f64) -> (u64, i32) {
    let (m, shift) = integer_parts(x.to_bits());
    let t = m.trailing_zeros();
    (m >> t, shift as i32 - 1074 + t as i32)
}

// Determinants of full matrix, first n-1 rows/columns, modulo p.
// If a pivot requires the last row before the last step, det(n-1) ≡ 0.
fn pair_mod(a: &mut [u32], n: usize, p: u64) -> (u64, u64) {
    let mut det = 1;
    let mut prev = 0;
    let mut used_last = false;
    for j in 0..n {
        if j + 1 == n && !used_last {
            prev = det;
        }
        let Some(r) = (j..n).find(|&r| a[r * n + j] != 0) else {
            return (0, prev);
        };
        if r != j {
            used_last |= r + 1 == n;
            for k in j..n {
                a.swap(j * n + k, r * n + k)
            }
            det = p - det;
        }
        let (done, rest) = a.split_at_mut((j + 1) * n);
        let pivot = &done[j * n..];
        let top = u64::from(pivot[j]);
        det = det * top % p;
        if j + 1 == n {
            break;
        }
        let inv = field_power(top, p - 2, p);
        for row in rest.chunks_exact_mut(n) {
            if row[j] == 0 {
                continue;
            }
            let factor = (p - u64::from(row[j])) * inv % p;
            for (dest, &src) in row[j + 1..].iter_mut().zip(&pivot[j + 1..]) {
                *dest = ((u64::from(*dest) + factor * u64::from(src)) % p) as u32;
            }
        }
    }
    (det, prev)
}

// Integers stored as little-endian base-2^32 digits.
fn modulo(limbs: &[u32], p: u64) -> u64 {
    limbs
        .iter()
        .rev()
        .fold(0, |r, &v| ((r << 32) + u64::from(v)) % p)
}

fn garner(a: &mut [u32], m: &[u32], inverse: u64, residue: u64, p: u64) {
    let digit = (p + residue - modulo(a, p)) * inverse % p;
    let mut carry = 0;
    for (v, &q) in a.iter_mut().zip(m) {
        let s = u64::from(q) * digit + u64::from(*v) + carry;
        *v = s as u32;
        carry = s >> 32;
    }
}

fn multiply(m: &mut [u32], p: u64) {
    let mut carry = 0;
    for v in m {
        let s = u64::from(*v) * p + carry;
        *v = s as u32;
        carry = s >> 32;
    }
}

// 0 <= det < 2^bits while a negative determinant maps to m+det > 2^bits.
// Retain top three limbs, at least 65 significant bits unless already exact.
fn signed(a: &mut [u32], modulus: &[u32], bits: usize) -> (f64, i32) {
    let Some(top) = a.iter().rposition(|&v| v != 0) else {
        return (0., 0);
    };
    let negative = top * 32 + (32 - a[top].leading_zeros()) as usize > bits;
    if negative {
        let mut borrow = false;
        for (v, &m) in a.iter_mut().zip(modulus) {
            let (u, b1) = m.overflowing_sub(*v);
            let (x, b2) = u.overflowing_sub(u32::from(borrow));
            *v = x;
            borrow = b1 || b2;
        }
    }
    let Some(top) = a.iter().rposition(|&v| v != 0) else {
        return (0., 0);
    };
    let first = top.saturating_sub(2);
    let m = a[first..=top]
        .iter()
        .rev()
        .fold(0u128, |r, &v| (r << 32) + u128::from(v));
    (
        if negative { -(m as f64) } else { m as f64 },
        (first * 32) as i32,
    )
}

// Let M = 2^1075 A. Each entry is an even integer. For odd r,
// det(M^T M - r² I) is odd, hence no singular value can sit exactly
// on this midpoint between two consecutive subnormal numbers.
fn gram_residue(a: crate::MatRef<'_, f64>, r: u64, prime: Prime31, field: &mut [u32]) -> u64 {
    let n = a.ncols();
    let p = prime.modulus();
    let (gram, row) = field.split_at_mut(n * n);
    gram.fill(0);
    for i in 0..a.nrows() {
        for (j, slot) in row.iter_mut().enumerate() {
            let x = a[(i, j)];
            *slot = if x == 0. {
                0
            } else {
                (2 * prime.residue(x) % p) as u32
            };
        }
        for (j, (&v, col)) in row.iter().zip(gram.chunks_exact_mut(n)).enumerate() {
            if v != 0 {
                for (slot, &x) in col[..=j].iter_mut().zip(row.iter()) {
                    *slot = ((u64::from(*slot) + u64::from(v) * u64::from(x)) % p) as u32;
                }
            }
        }
    }
    let q = r % p;
    let offset = p - q * q % p;
    for i in 0..n {
        let diag = &mut gram[i * n + i];
        *diag = ((u64::from(*diag) + offset) % p) as u32;
        for j in 0..i {
            gram[j * n + i] = gram[i * n + j];
        }
    }
    pair_mod(gram, n, p).0
}

fn gram_sign(a: crate::MatRef<'_, f64>, r: u64, bits: usize, work: &mut [u32]) -> Result<bool> {
    let n = a.ncols();
    let (field, buf) = work.split_at_mut(n * n + n);
    let (full, modulus) = buf.split_at_mut(buf.len() / 2);
    modulus[0] = 1;
    let mut primes = Prime31::descending();
    for i in 1..=(bits + 1).div_ceil(30) {
        let prime = primes.next().ok_or_else(|| Error::NumericalInstability {
            detail: "Gram sign certification exhausted its prime field budget".to_owned(),
        })?;
        let p = prime.modulus();
        let det = gram_residue(a, r, prime, field);
        let used = (31 * i).div_ceil(32);
        let m = &mut modulus[..used];
        let inverse = field_power(modulo(m, p), p - 2, p);
        garner(&mut full[..used], m, inverse, det, p);
        multiply(m, p);
    }
    Ok(signed(full, modulus, bits).0 < 0.)
}

// Keep short SVDs independent of the caller's scratch on this cold path.
// The largest frame is below 210 KiB, with no recursion.
#[inline(never)]
fn short_gram<const N: usize>(a: crate::MatRef<'_, f64>, r: u64, bits: usize) -> Result<bool> {
    gram_sign(a, r, bits, &mut [0; N])
}

const fn gram_words(n: usize) -> usize {
    // At most 2099 bits per scaled input, plus ceil(log2 n) <= 64
    // for each summation and row norm. Each 31-bit prime buys 30 bits.
    n * n + n + 2 * ((n * (2 * 2099 + 2 * 64 + 1) + 1).div_ceil(30) * 31).div_ceil(32)
}

/// Is an odd number of singular values of the tall or square matrix `a`
/// below `(lower + 1/2) * 2^-1074`? The thin SVD uses column prefixes
/// to count roots via leading principal minors of the shifted Gram matrix.
/// Every sign is exact. The input need not be triangular.
///
/// # Errors
/// Returns a typed error for invalid order, non-finite entries, a lower
/// endpoint beyond the first normal binade, or exhausted scratch or primes.
pub fn gram_midpoint_negative(
    a: crate::MatRef<'_, f64>,
    lower: u64,
    ws: &mut crate::Workspace,
) -> Result<bool> {
    let (m, n) = a.shape();
    if m < n {
        return Err(Error::DimensionMismatch {
            context: "Gram sign needs at least as many rows as columns".to_owned(),
            expected: n,
            actual: m,
        });
    }
    if n == 0 || lower >= 1 << 53 {
        return Err(Error::InvalidInput {
            detail: "expected a nonempty matrix and a midpoint below twice MIN_POSITIVE".to_owned(),
        });
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let entries = n
        .checked_mul(n)
        .and_then(|v| v.checked_add(n))
        .ok_or_else(overflow)?;
    crate::validate_finite_mat_named("a", a)?;
    let r = 2 * lower + 1;
    let mut width = r.ilog2() as usize + 1;
    for j in 0..n {
        for i in 0..m {
            let x = a[(i, j)].abs();
            if x != 0. {
                width = width.max((pow2_exponent(x) + 1076) as usize);
            }
        }
    }
    // Each shifted Gram entry has magnitude < 2^(2w + ceil(log2 m) + 1).
    // Bound each row norm by its 1-norm, then apply Hadamard.
    let log_m = (usize::BITS - (m - 1).leading_zeros()) as usize;
    let bits = n
        .checked_mul(2 * width + 2 * log_m + 1)
        .ok_or_else(overflow)?;
    match n {
        1..=8 => short_gram::<{ gram_words(8) }>(a, r, bits),
        9..=32 => short_gram::<{ gram_words(32) }>(a, r, bits),
        33..=127 => short_gram::<{ gram_words(127) }>(a, r, bits),
        _ => {
            let digits = (bits + 1)
                .div_ceil(30)
                .checked_mul(31)
                .ok_or_else(overflow)?
                .div_ceil(32);
            let size = entries.checked_add(2 * digits).ok_or_else(overflow)?;
            let (work, _) = ws.try_alloc_zeroed::<u32>(size)?;
            gram_sign(a, r, bits, work)
        }
    }
}

type Scaled = Option<(f64, i32)>;

fn ratio((a, ea): (f64, i32), (b, eb): (f64, i32), shift: i32) -> Result<Scaled> {
    if b <= 0. {
        return Ok(None);
    }
    Ok(Some((a / b, ea - eb + shift)))
}

// Return the exact sign and a scaled estimate of
// det(A[0..n-1 + last, 0..n]) / det(A[0..n-1, 0..n-1]).
// 'get' reads only the lower triangle of the original symmetric matrix.
fn schur_ratio(n: usize, last: usize, get: &impl Fn(usize, usize) -> f64) -> Result<Scaled> {
    match n {
        1 => ratio(scaled_triple_sum([[get(last, 0), 1., 1.]])?, (1., 0), 0),
        2 => {
            let (a, x, h, k) = (get(0, 0), get(1, 0), get(last, 0), get(last, 1));
            ratio(
                scaled_triple_sum([[a, k, 1.], [-h, x, 1.]])?,
                scaled_triple_sum([[a, 1., 1.]])?,
                0,
            )
        }
        3 => {
            let (a, x, b, y, z) = (get(0, 0), get(1, 0), get(1, 1), get(2, 0), get(2, 1));
            let (h, k, t) = (get(last, 0), get(last, 1), get(last, 2));
            ratio(
                scaled_triple_sum([
                    [a, b, t],
                    [x, z, h],
                    [y, x, k],
                    [-y, b, h],
                    [-x, x, t],
                    [-a, z, k],
                ])?,
                scaled_triple_sum([[a, b, 1.], [-x, x, 1.]])?,
                0,
            )
        }
        _ => crt_ratio(n, last, get),
    }
}

/// Cold fallback for dense, banded, and sparse SPD solves.
///
/// For `1 <= n <= MAX_ORDER`, let `k = n - 1`. With `edge = None` certify the
/// sign of pivot k and estimate L(k,k). With `Some(L(k,k))`, return L(n,k)
/// for an extra row. The caller must have certified the earlier pivots.
/// `get` must consistently return finite entries of the original lower triangle
/// through row k (through row n including its diagonal for an extra row).
///
/// `Ok(None)` means SPD failed. The determinant sign is exact; the quotient
/// and square root are floating-point approximations.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n` is outside `1..=MAX_ORDER` or `edge`
/// is non-finite or non-positive, or [`Error::NumericalInstability`] if a
/// nonzero result is outside the representable `f64` range.
pub fn cholesky_entry(
    n: usize,
    edge: Option<f64>,
    get: impl Fn(usize, usize) -> f64,
) -> Result<Option<f64>> {
    if !(1..=MAX_ORDER).contains(&n) {
        return Err(Error::InvalidInput {
            detail: "Cholesky minor order outside 1..=64".to_owned(),
        });
    }
    if edge.is_some_and(|x| !x.is_finite() || x <= 0.) {
        return Err(Error::InvalidInput {
            detail: "Cholesky edge must be positive and finite".to_owned(),
        });
    }
    let last = n - 1 + usize::from(edge.is_some());
    let Some((m, e)) = schur_ratio(n, last, &get)? else {
        return Ok(None);
    };
    if m <= 0. && edge.is_none() {
        return Ok(None);
    }
    let v = if let Some(lkk) = edge {
        let p = pow2_exponent(lkk);
        scale_by_pow2_exp(m / scale_by_pow2_exp(lkk, -p), e - p)
    } else {
        scale_by_pow2_exp(
            scale_by_pow2_exp(m, e.rem_euclid(2)).sqrt(),
            e.div_euclid(2),
        )
    };
    if !v.is_finite() || (v == 0. && m != 0.) {
        return Err(Error::NumericalInstability {
            detail: "Cholesky factor entry is not representable".to_owned(),
        });
    }
    Ok(Some(v))
}

#[inline(never)]
fn crt_ratio(n: usize, last: usize, get: &impl Fn(usize, usize) -> f64) -> Result<Scaled> {
    let mut scale = [0i32; MAX_ORDER + 1];
    let mut low = [0i32; MAX_ORDER];
    for (i, s) in scale[..=last].iter_mut().enumerate() {
        let x = get(i, i);
        if !x.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "Cholesky minor".to_owned(),
                index: i * (last + 1) + i,
            });
        }
        if x <= 0. {
            return Ok(None);
        }
        *s = -pow2_exponent(x).div_euclid(2);
    }
    // Clear powers of two per row. The leading minor uses a subset
    // of these same rows and columns, so the bound covers both determinants.
    let mut bits = 0;
    for (i, row_low) in low[..n].iter_mut().enumerate() {
        let mut high = i32::MIN;
        let mut lo = i32::MAX;
        let mut nnz = 0usize;
        for j in 0..n {
            let r = if i + 1 == n { last } else { i };
            let v = get(r.max(j), r.min(j));
            if v == 0. {
                continue;
            }
            if !v.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: "Cholesky minor".to_owned(),
                    index: r.max(j) * (last + 1) + r.min(j),
                });
            }
            let h = pow2_exponent(v.abs()) + scale[r] + scale[j];
            if h > 1 {
                return Ok(None);
            } // |Cij| >= 4 while Cii, Cjj < 4.
            let l = odd(v).1 + scale[r] + scale[j];
            high = high.max(h);
            lo = lo.min(l);
            nnz += 1;
        }
        // Only the optional border row can be all zero, since each
        // leading diagonal was checked positive.
        if nnz == 0 {
            return Ok(Some((0., 0)));
        }
        *row_low = lo;
        bits += (high - lo + 1) as usize + nnz.next_power_of_two().ilog2().div_ceil(2) as usize;
    }
    // The product must exceed twice the absolute bound for signed CRT.
    let primes = (bits + 1).div_ceil(30);
    let mut field = [0u32; MAX_ORDER * MAX_ORDER];
    let a = &mut field[..n * n];
    let mut full = [0u32; MAX_DIGITS];
    let mut prev = [0u32; MAX_DIGITS];
    let mut modulus = [0u32; MAX_DIGITS];
    modulus[0] = 1;
    let mut fields = Prime31::descending();
    for t in 0..primes {
        let prime = fields.next().ok_or_else(|| Error::NumericalInstability {
            detail: "Cholesky certification exhausted its prime field budget".to_owned(),
        })?;
        let p = prime.modulus();
        for i in 0..n {
            for j in 0..n {
                let r = if i + 1 == n { last } else { i };
                let v = get(r.max(j), r.min(j));
                if v == 0. {
                    a[i * n + j] = 0;
                    continue;
                }
                let (mant, e) = odd(v);
                let shift = e + scale[r] + scale[j] - low[i];
                a[i * n + j] = prime.reduce(v, mant, shift as u64) as u32;
            }
        }
        let (f, g) = pair_mod(a, n, p);
        let used = ((t + 1) * 31).div_ceil(32);
        let m = &mut modulus[..used];
        let inverse = field_power(modulo(m, p), p - 2, p);
        garner(&mut full[..used], m, inverse, f, p);
        garner(&mut prev[..used], m, inverse, g, p);
        multiply(m, p);
    }

    let (a, ea) = signed(&mut full, &modulus, bits);
    let (b, eb) = signed(&mut prev, &modulus, bits);
    // All other row and column factors cancel between the two minors.
    ratio((a, ea), (b, eb), low[n - 1] - scale[n - 1] - scale[last])
}

/// Screening level for the normalized inverse triangular row. Dense, sparse,
/// and banded Cholesky solvers share this trigger. It is not a numerical rank
/// threshold. Only the cold path decides a disputed sign.
pub const PROBE_LIMIT: f64 = 131_072.0;

/// Accumulate a signed triangular solve and a bound that ignores cancellation.
/// The latter is useful on short chains but grows too fast in dense factors.
/// This is a screening heuristic, not a positive-definiteness certificate.
#[derive(Debug, Clone, Copy, Default)]
pub struct PivotProbe {
    signed: f64,
    absolute: f64,
    height: u8,
    required: bool,
}

impl PivotProbe {
    /// Form the probe from pending column-oriented updates. Dense Cholesky
    /// maintains two contiguous work vectors. A chain of consecutive nonzero
    /// subdiagonals bounds the component size below.
    #[inline]
    #[must_use]
    pub fn from_sums(signed: f64, absolute: f64, preceding: usize) -> Self {
        Self {
            signed,
            absolute,
            height: preceding.min(MAX_ORDER) as u8,
            required: !signed.is_finite(),
        }
    }

    /// Multipliers for the next dense triangular updates after an
    /// unmodified pivot. Corrected columns propagate separately.
    #[inline]
    #[must_use]
    pub const fn multipliers(self) -> (f64, f64) {
        (self.signed, self.absolute)
    }

    /// Add a nonzero factor entry of the row being tested and the finalized
    /// probe for its column. Called by the CSC and banded Cholesky kernels.
    #[inline]
    pub fn add(&mut self, value: f64, previous: Self) {
        if value != 0.0 {
            self.signed += value * previous.signed;
            self.absolute += value.abs() * previous.absolute;
            self.height = self.height.max(previous.height);
            self.required |= previous.required;
        }
    }

    /// Finish with the original A(k,k) and the proposed L(k,k), or zero if
    /// the floating-point elimination found a nonpositive pivot.
    #[inline]
    pub fn finish(&mut self, diagonal: f64, pivot: f64) {
        let root = diagonal.sqrt();
        self.height = self.height.saturating_add(1);
        self.required |= !(pivot > 0.0 && pivot.is_finite())
            || (diagonal < f64::MIN_POSITIVE && self.height > 1);
        if self.required {
            return;
        }
        self.signed = -(root + self.signed.abs()).copysign(self.signed) / pivot;
        self.absolute = if usize::from(self.height) <= MAX_ORDER {
            (root + self.absolute) / pivot
        } else {
            // A chain this long cannot fit in a small connected component.
            0.0
        };
    }

    /// Does a caller need to inspect the original entries before accepting
    /// the proposed pivot? A non-finite estimate always triggers inspection.
    #[inline]
    pub fn suspect(&self) -> bool {
        self.required || !(self.signed.abs() < PROBE_LIMIT && self.absolute < PROBE_LIMIT)
    }

    /// Inspect the connected component at `k` in the original leading matrix.
    /// `get` reads its original lower triangle. `factor` reads the computed
    /// lower triangle through row k, excluding L(k,k) supplied as `pivot`.
    /// On `Ok(None)` the absolute bound was pessimistic. On `Ok(Some(col))`
    /// use both `col.diagonal()` and `col.edge` for subsequent entries.
    ///
    /// # Errors
    ///
    /// A nonpositive minor gives [`Error::NotPositiveDefinite`]. An unresolved
    /// large component or unrepresentable factor gives [`Error::NumericalInstability`].
    #[cold]
    pub fn verify(
        &mut self,
        k: usize,
        pivot: f64,
        get: impl Fn(usize, usize) -> f64,
        factor: impl Fn(usize, usize) -> f64,
    ) -> Result<Option<CertifiedColumn>> {
        if !self.suspect() {
            return Ok(None);
        }
        let mut col = CertifiedColumn::singleton(k);
        let fits = col.connect(k, &get);
        if !self.required && self.signed.abs() < PROBE_LIMIT {
            if !fits {
                self.absolute = 0.0;
                self.height = (MAX_ORDER + 1) as u8;
                return Ok(None);
            }
            // Solve L^T z=e_k. Sum |z_i| sqrt(A_ii) estimates the row
            // norm directly and avoids propagating an exponential overestimate.
            let tighter = 2.0 * col.inverse_row(pivot, &get, factor);
            if tighter < PROBE_LIMIT {
                self.absolute = tighter;
                return Ok(None);
            }
        }
        if fits {
            col.certify(k, &get)?;
        } else {
            col = CertifiedColumn::restricted(k, &get)?;
        }
        self.required = true;
        Ok(Some(col))
    }
}

/// A bounded set of original indices sufficient for a disputed Cholesky
/// column. The sparse solver can revisit this column in later rows.
/// Only the signs are exact. The factor itself is rounded to binary64.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedColumn {
    indices: [usize; MAX_ORDER],
    len: usize,
    diagonal: f64,
}

impl CertifiedColumn {
    fn singleton(k: usize) -> Self {
        let mut indices = [0; MAX_ORDER];
        indices[0] = k;
        Self {
            indices,
            len: 1,
            diagonal: 0.0,
        }
    }

    fn support(&self) -> &[usize] {
        &self.indices[..self.len]
    }

    fn connect(&mut self, k: usize, get: &impl Fn(usize, usize) -> f64) -> bool {
        let mut head = 0;
        while head < self.len {
            let i = self.indices[head];
            head += 1;
            for j in 0..=k {
                if i == j || get(i.max(j), i.min(j)) == 0.0 || self.support().contains(&j) {
                    continue;
                }
                if self.len == MAX_ORDER {
                    return false;
                }
                self.indices[self.len] = j;
                self.len += 1;
            }
        }
        self.indices[..self.len].sort_unstable();
        true
    }

    fn inverse_row(
        &self,
        pivot: f64,
        get: &impl Fn(usize, usize) -> f64,
        factor: impl Fn(usize, usize) -> f64,
    ) -> f64 {
        let mut z = [0.0; MAX_ORDER];
        let mut h = 0.0;
        for j in (0..self.len).rev() {
            let col = self.indices[j];
            let last = j + 1 == self.len;
            let mut x = f64::from(last);
            for (&i, &v) in self.support()[j + 1..].iter().zip(&z[j + 1..]) {
                x = (-factor(i, col)).mul_add(v, x);
            }
            z[j] = x / if last { pivot } else { factor(col, col) };
            h += z[j].abs() * get(col, col).sqrt();
        }
        h
    }

    fn certify(&mut self, k: usize, get: &impl Fn(usize, usize) -> f64) -> Result<()> {
        self.diagonal =
            cholesky_entry(self.len, None, |i, j| get(self.indices[i], self.indices[j]))?
                .ok_or_else(|| nonpositive(k, get(k, k)))?;
        Ok(())
    }

    // With a positive leading block, the pivot is min x^T A x subject to
    // x_k=1. Restricting the support gives an upper bound. A nonpositive
    // bound rejects the pivot. For a positive bound also check the gradient
    // on *every* excluded coordinate via a mixed minor. Only an exactly
    // vanishing gradient makes the restricted minimizer a global one.
    fn restricted(k: usize, get: &impl Fn(usize, usize) -> f64) -> Result<Self> {
        let mut col = Self::singleton(k);
        // Keep this search small. Each extra order above three requires
        // modular elimination for every incident row in the prefix.
        for _ in 0..4 {
            col.certify(k, get)?;
            let mut next = None;
            let mut largest = 0.0;
            for r in 0..k {
                if col.support().contains(&r) {
                    continue;
                }
                let value = col.edge(r, get)?;
                if value != 0.0 {
                    let influence = value.abs() / get(r, r).sqrt();
                    if next.is_none() || influence > largest {
                        next = Some(r);
                        largest = influence;
                    }
                }
            }
            let Some(row) = next else {
                return Ok(col);
            };
            col.indices[col.len] = row;
            col.len += 1;
            col.indices[..col.len].sort_unstable();
        }
        Err(Error::NumericalInstability {
            detail: format!("cannot certify Cholesky pivot {k} within the minor budget"),
        })
    }

    /// Positive L(k,k) recovered from the original diagonal minor.
    #[inline]
    #[must_use]
    pub const fn diagonal(&self) -> f64 {
        self.diagonal
    }

    /// Evaluate L(row,k) using a mixed minor of the original lower triangle.
    /// The additional row's original diagonal must also be accessible.
    ///
    /// # Errors
    ///
    /// Reports an unrepresentable factor entry or a violated SPD condition.
    pub fn edge(&self, row: usize, get: impl Fn(usize, usize) -> f64) -> Result<f64> {
        let entry = |i: usize, j: usize| get(i.max(j), i.min(j));
        if self.support().iter().all(|&j| entry(row, j) == 0.0) {
            return Ok(0.0);
        }
        let at = |i: usize| if i == self.len { row } else { self.indices[i] };
        cholesky_entry(self.len, Some(self.diagonal), |i, j| entry(at(i), at(j)))?
            .ok_or_else(|| nonpositive(row, get(row, row)))
    }
}

fn nonpositive(k: usize, diagonal: f64) -> Error {
    Error::NotPositiveDefinite {
        pivot_index: k,
        pivot_value: diagonal.min(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(miri))]
    #[test]
    fn precomputed_fields_and_their_successors_are_consecutive_primes() {
        let primes = Prime31::descending();
        let mut next = (1_u32 << 31) - 1;
        for p in primes.take(FIRST_PRIMES.len() + 3) {
            while (3..=next.isqrt())
                .step_by(2)
                .any(|d| next.is_multiple_of(d))
            {
                next -= 2;
            }
            assert_eq!(p.modulus(), u64::from(next));
            next -= 2;
        }
    }

    #[test]
    fn shifted_gram_sign_counts_roots_modulo_two() {
        let mut ws = crate::Workspace::new();
        let mu = f64::from_bits(1);
        let mut a = crate::Mat::zeros(3, 3);
        a[(1, 0)] = -mu;
        a[(0, 1)] = 3. * mu;
        a[(2, 2)] = 4. * mu;
        for (lower, odd) in [(0, false), (1, true), (2, true), (3, false), (4, true)] {
            for input in [a.as_ref(), a.as_ref().transpose()] {
                assert_eq!(gram_midpoint_negative(input, lower, &mut ws).unwrap(), odd);
            }
        }
        a[(1, 0)] = 0.;
        assert!(gram_midpoint_negative(a.as_ref(), 0, &mut ws).unwrap());
        assert_eq!(ws.capacity_bytes(), 0);
        assert!(matches!(
            gram_midpoint_negative(a.as_ref(), 1 << 53, &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            gram_midpoint_negative(crate::Mat::zeros(0, 0).as_ref(), 0, &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            gram_midpoint_negative(crate::Mat::zeros(2, 3).as_ref(), 0, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        a[(2, 1)] = f64::NAN;
        assert!(matches!(
            gram_midpoint_negative(a.as_ref(), 0, &mut ws),
            Err(Error::NonFiniteInput { index: 5, .. })
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn shifted_gram_sign_covers_multiple_primes_and_dirty_workspace() {
        let mut ws = crate::Workspace::new();
        let mut a = crate::Mat::identity(3, 3);
        a[(1, 0)] = 1.;
        a[(1, 1)] = f64::from_bits(1);
        a[(2, 1)] = 1.;
        // The sign at half a tick depends on a term of order 2^-3222.
        for b in [-1., 0., 1.] {
            a[(2, 0)] = b;
            assert_eq!(
                gram_midpoint_negative(a.as_ref(), 0, &mut ws).unwrap(),
                b <= 0.
            );
        }
        let mut wide = crate::Mat::identity(2, 2);
        wide[(0, 0)] = f64::MAX;
        wide[(1, 1)] = f64::MIN_POSITIVE.next_up();
        let middle = 1 << 52;
        assert!(!gram_midpoint_negative(wide.as_ref(), middle, &mut ws).unwrap());
        assert!(gram_midpoint_negative(wide.as_ref(), middle + 1, &mut ws).unwrap());

        for n in [9, 33, 127, 128] {
            let mut diagonal =
                crate::Mat::from_fn(n, n, |i, j| if i == j { f64::from_bits(2) } else { 0. });
            let bytes = 3 * n * n * size_of::<f64>();
            let mut ws = crate::Workspace::with_capacity_bytes(bytes).unwrap();
            ws.try_alloc::<u32>(bytes / 4).unwrap().0.fill(u32::MAX);
            assert!(!gram_midpoint_negative(diagonal.as_ref(), 1, &mut ws).unwrap());
            diagonal[(n - 1, n - 1)] = f64::from_bits(1);
            assert!(gram_midpoint_negative(diagonal.as_ref(), 1, &mut ws).unwrap());
            assert_eq!(ws.capacity_bytes(), bytes.next_multiple_of(64));
        }
    }

    #[test]
    fn cancellation_across_scalar_and_crt_orders() {
        let u = f64::EPSILON;
        let t = f64::from_bits((1023 - 26) << 52);
        let (x, z, y) = (1. + u, 1. + t + u, 1. + 2. * t + 2. * u);
        // x*y - z^2 = u^2 exactly, while the mixed numerator x-z = -t.
        for n in [2, 3, 4, 7] {
            let get = |i, j| match (i, j) {
                (0, 0) => x,
                (_, 0) if i == n - 1 => z,
                (_, _) if i == n - 1 && j == i => y,
                (_, _) if i == n && j == i => f64::from_bits((1023 + 54) << 52),
                (_, _) if i == n && (j == 0 || j == n - 1) => 1.,
                _ => f64::from(i == j),
            };
            let l = cholesky_entry(n, None, get).unwrap().unwrap();
            assert!((l / u - 1.).abs() <= 2. * u);
            let mixed = cholesky_entry(n, Some(l), get).unwrap().unwrap();
            assert!((mixed * (u / t) + 1.).abs() <= 3. * u);
            assert_eq!(
                cholesky_entry(n, None, |i, j| if i == n - 1 && i == j {
                    y - u
                } else {
                    get(i, j)
                })
                .unwrap(),
                None
            );
            assert_eq!(
                cholesky_entry(n, None, |i, j| if i == j || (i == n - 1 && j == 0) {
                    1.
                } else {
                    0.
                })
                .unwrap(),
                None
            );
        }
    }

    #[test]
    fn modular_swaps_preserve_both_determinants() {
        // The first prime divides the first pivot. Swapping in the
        // last row makes the preceding minor zero modulo p, unlike
        // swapping two rows internal to the leading minor.
        for r in [1, 3] {
            let p = 2147483647.;
            let v = cholesky_entry(4, None, |i, j| match (i, j) {
                (0, 0) => p,
                (_, 0) if i == r => 1.,
                _ => f64::from(i == j),
            })
            .unwrap();
            let expected = if r == 3 { (1. - 1. / p).sqrt() } else { 1. };
            assert_eq!(v, Some(expected));
        }
    }

    #[test]
    fn validates_order_and_handles_zero_border() {
        for n in [0, MAX_ORDER + 1, usize::MAX] {
            assert!(matches!(
                cholesky_entry(n, None, |_, _| 0.),
                Err(Error::InvalidInput { .. })
            ));
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(cholesky_entry(1, Some(bad), |_, _| 1.).is_err());
            assert!(cholesky_entry(4, None, |i, j| if i == j { 1. } else { bad }).is_err());
        }
        assert!(cholesky_entry(1, Some(2.), |_, _| f64::from_bits(1)).is_err());
        let identity = |i, j| f64::from(i == j);
        assert_eq!(cholesky_entry(MAX_ORDER, None, identity).unwrap(), Some(1.));
        assert_eq!(
            cholesky_entry(MAX_ORDER, Some(1.), identity).unwrap(),
            Some(0.)
        );
    }

    #[test]
    fn extreme_scale_mixed_minor() {
        let tiny = if cfg!(miri) {
            f64::from_bits((1023 - 12) << 52)
        } else {
            f64::from_bits(1)
        };
        let get = |i, j| match (i, j) {
            (4, 3) => -tiny,
            (3, 3) => 1.,
            _ if i == j => {
                if cfg!(miri) {
                    1.0
                } else {
                    f64::MAX
                }
            }
            _ => 0.,
        };
        assert_eq!(cholesky_entry(4, Some(1.), get).unwrap(), Some(-tiny));
    }
}
