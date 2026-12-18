//! Resolve an ambiguous subnormal rounding without building a Gram matrix.
//! T = t A^-1 for the isolated diagonal t of a lower triangle. The largest
//! eigenvalue of T^T T is (t/sigma_min)^2. A failed bound or overflow in
//! these intervals sends the comparison to the exact determinant.
use crate::ilog2_floor_pos;
use linearspan_core::{MatRef, Result, Workspace, minor::gram_midpoint_negative};

// Fixed point with two integer digits. Products use at most 31+53+31
// magnitude bits before shifting. Round each endpoint outwards.
const W: usize = 138;
const HALF: i128 = 1 << 31;
type Num = [i64; W];
type Bounds = [Num; 2];

fn parts(x: f64, e: i32) -> (i128, usize) {
    let b = x.abs().to_bits();
    let field = (b >> 52) as i32;
    let frac = b & ((1 << 52) - 1);
    let m = i128::from(frac | (u64::from(field != 0) << 52));
    (
        if x < 0. { -m } else { m },
        (1075 + e - field.max(1)) as usize,
    )
}

// Add (x / 2^e) * v. Sweep past discarded digits first, using floor
// carries. On the upper endpoint also add one unit for any remainder.
fn add(s: &mut Bounds, v: &Bounds, x: f64, e: i32) -> Option<()> {
    if x == 0. {
        return Some(());
    }
    let (m, r) = parts(x, e);
    let skip = r.div_ceil(32);
    let factor = m << (skip * 32 - r);
    for (side, dst) in s.iter_mut().enumerate() {
        let src = &v[side ^ usize::from(m < 0)];
        let mut carry = 0i128;
        let mut sticky = false;
        for &a in &src[..skip] {
            let z = carry + i128::from(a) * factor;
            sticky |= z as u32 != 0;
            carry = z >> 32;
        }
        carry += i128::from(side == 1 && sticky);
        for (a, b) in dst
            .iter_mut()
            .zip(src[skip..].iter().copied().chain(core::iter::repeat(0)))
        {
            let z = i128::from(*a) + i128::from(b) * factor + carry;
            carry = (z + HALF) >> 32;
            *a = (z as i32).into();
        }
        if carry != 0 {
            return None;
        }
    }
    Some(())
}

// Divide by a nonzero x / 2^e. Long division proceeds from the high
// end. Normalize the signed base-2^32 digits from the low end.
fn divide(v: &mut Bounds, x: f64, e: i32) -> Option<()> {
    let (m, r) = parts(x, e);
    if m == 0 {
        return None;
    }
    if m < 0 {
        v.swap(0, 1);
    }
    for (side, row) in v.iter_mut().enumerate() {
        // Visit whole-word shifts as extra high digits. The remaining
        // shift is at most 31, so even before division a digit times
        // the residual scale occupies at most 63 bits.
        let mut rem = 0i128;
        let words = r / 32;
        for i in (0..W + words).rev() {
            let digit = if i >= words { row[i - words] } else { 0 };
            let a = (rem << 32) + ((i128::from(digit) * m.signum()) << (r % 32));
            let q = a / m.abs();
            rem = a % m.abs();
            if i < W {
                row[i] = i64::try_from(q).ok()?;
            } else if q != 0 {
                return None;
            }
        }
        let mut carry = match side {
            0 => -i128::from(rem < 0),
            _ => i128::from(rem > 0),
        };
        for digit in row.iter_mut() {
            let a = carry + i128::from(*digit);
            *digit = (a as i32).into();
            carry = (a + HALF) >> 32;
        }
        if carry != 0 {
            return None;
        }
    }
    Some(())
}

// Deleting row and column j gives B. T minus the embedded t B^-1
// has rank one. Bound both the 1 and infinity norms of t B^-1 by
// comparison solves so all eigenvalues but the largest are <= 1/4.
fn bounded(a: MatRef<'_, f64>, j: usize, rev: bool, b: &mut [f64]) -> bool {
    let n = a.ncols();
    let index = |k| if rev { n - 1 - k } else { k };
    for row in 0..n {
        let i = index(row);
        if i == j {
            b[i] = 0.;
            continue;
        }
        let mut s = a[(j, j)].abs();
        for k in (0..row).map(index) {
            s = (s + (a[(i, k)].abs() * b[k]).next_up()).next_up();
        }
        b[i] = (s / a[(i, i)].abs()).next_up();
        if !b[i].is_finite() || b[i] > 0.5 {
            return false;
        }
    }
    true
}

// Apply T (or T^T) in place. Before reaching j solve for 2^e A^-1
// instead. At j the tiny diagonal cancels exactly against t.
fn apply(a: MatRef<'_, f64>, j: usize, rev: bool, e: i32, v: &mut [Bounds]) -> Option<()> {
    let n = a.ncols();
    let index = |k| if rev { n - 1 - k } else { k };
    let t = a[(j, j)];
    for row in 0..n {
        let i = index(row);
        let mut b = [[0; W]; 2];
        if (i < j) ^ rev || i == j {
            b = v[i];
        } else {
            add(&mut b, &v[i], t, e)?;
        }
        for k in (0..row).map(index) {
            add(&mut b, &v[k], -a[(i, k)], e)?;
        }
        if i == j {
            for k in (0..row).map(index) {
                let mut z = [[0; W]; 2];
                add(&mut z, &v[k], t, e)?;
                v[k] = z;
            }
        } else {
            divide(&mut b, a[(i, i)], e)?;
        }
        v[i] = b;
    }
    Some(())
}

// Split each signed digit into bytes. We have p < 2^116, q < 2^108
// and |x|+|y|+|z| <= 3(p+q). A byte-weighted sum and carry fit i128.
fn negative(a: &Num, b: &Num, c: &Num, [x, y, z]: [i128; 3]) -> bool {
    let mut carry = 0i128;
    for i in 0..W {
        for shift in [0, 8, 16, 24] {
            let part = |v: i64| {
                if shift == 24 {
                    i128::from(v >> 24)
                } else {
                    i128::from((v >> shift) as u8)
                }
            };
            carry = (carry + part(a[i]) * x + part(b[i]) * y + part(c[i]) * z) >> 8;
        }
    }
    // Floor carries leave a nonnegative remainder, including for zero.
    carry < 0
}

// A triangular inverse has diagonal 1/t, so sigma_min <= |t|.
// Start beside the projection. Usually two adjacent signs suffice.
// If its error exceeds one tick, retain the enclosing interval.
fn locate<E>(
    ticks: u64,
    estimate: u64,
    mut below: impl FnMut(u64) -> core::result::Result<bool, E>,
) -> core::result::Result<u64, E> {
    // Subnormals and the first normal binade have the same spacing.
    // Preserve the upper neighbor when an estimate straddles MIN_POSITIVE.
    let (mut lo, mut hi) = (0, ticks.min(1 << 53));
    let mut mid = estimate.min(hi - 1);
    let mut first = true;
    while lo < hi {
        if below(mid)? {
            hi = mid;
            if first && lo < hi {
                mid -= 1;
            }
        } else {
            lo = mid + 1;
            if first {
                mid = lo;
            }
        }
        if !first {
            mid = lo + (hi - lo) / 2;
        }
        first = false;
    }
    Ok(lo)
}

fn moments(a: MatRef<'_, f64>, j: usize, estimate: u64, v: &mut [Bounds]) -> Option<u64> {
    let n = a.ncols();
    let mut max = 0f64;
    for k in 0..n {
        for i in k..n {
            max = max.max(a[(i, k)].abs());
        }
    }
    let e = ilog2_floor_pos(max);
    // Called only for |t| < 32 * MIN_POSITIVE. The quotient is exact
    // even when the tick count is larger than 2^53.
    let ticks = (a[(j, j)].abs() / f64::from_bits(1)) as u64;
    let p = i128::from(2 * ticks).pow(2);
    v[j][0][W - 2] = 1;
    v[j][1][W - 2] = 1;
    let mut prev = v[j];
    let mut old = prev;
    // d_k = e_j^T (T^T T)^k e_j is a positive weighted sum of powers.
    // A nonnegative difference witnesses an eigenvalue >= p/q.
    // A negative weighted sum for (2x-1)(qx-p) witnesses an eigenvalue
    // strictly between 1/2 and p/q, which can only be the largest.
    for step in 1..=4 {
        apply(a, j, false, e, v)?;
        apply(a.transpose(), j, true, e, v)?;
        let d = &v[j];
        let answer = locate(ticks, estimate, |low| {
            let q = i128::from(2 * low + 1).pow(2);
            if !negative(&d[0], &prev[1], &old[0], [q, -p, 0]) {
                return Ok(true);
            }
            if step > 1 && negative(&d[1], &prev[0], &old[1], [2 * q, -2 * p - q, p]) {
                return Ok(false);
            }
            Err(())
        });
        if let Ok(units) = answer {
            return Some(units);
        }
        old = prev;
        prev = *d;
    }
    None
}

#[inline(never)]
fn short<const N: usize>(a: MatRef<'_, f64>, j: usize, estimate: u64) -> Option<u64> {
    let mut b = [0.; N];
    if !bounded(a, j, false, &mut b) || !bounded(a.transpose(), j, true, &mut b) {
        return None;
    }
    moments(a, j, estimate, &mut [[[0; W]; 2]; N])
}

// A single large inverse column certifies underflow. Enclose
// mu A^-1 e_j (or its transpose) by directed triangular substitution.
// Any magnitude above two proves sigma_min < mu/2. No full inverse
// or unrepresentable threshold is formed.
fn witness(a: MatRef<'_, f64>, j: usize, rev: bool, x: &mut [[f64; 2]]) -> bool {
    let n = a.ncols();
    let index = |k| if rev { n - 1 - k } else { k };
    let start = index(j);
    for row in start..n {
        let i = index(row);
        let mut b = if i == j {
            [f64::from_bits(1); 2]
        } else {
            [0.; 2]
        };
        for k in (start..row).map(index) {
            let v = -a[(i, k)];
            if v != 0. {
                let side = usize::from(v < 0.);
                b[0] = v.mul_add(x[k][side], b[0]).next_down();
                b[1] = v.mul_add(x[k][1 - side], b[1]).next_up();
            }
        }
        let d = a[(i, i)];
        if d < 0. {
            b.swap(0, 1);
        }
        x[i] = [(b[0] / d).next_down(), (b[1] / d).next_up()];
        if x[i][0] > 2. || x[i][1] < -2. {
            return true;
        }
        if !x[i][0].is_finite() || !x[i][1].is_finite() {
            return false;
        }
    }
    false
}

// An odd determinant precludes a zero leading minor, so unpivoted
// LDL^T is well-defined. Each sign change is a negative pivot and
// counts one singular value below the requested midpoint.
fn count_below(a: MatRef<'_, f64>, lower: u64, ws: &mut Workspace) -> Result<usize> {
    let mut previous = false;
    let mut count = 0;
    for k in 1..=a.ncols() {
        let negative = gram_midpoint_negative(a.subcols(0, k)?, lower, ws)?;
        count += usize::from(negative != previous);
        previous = negative;
    }
    Ok(count)
}

// Two roots near the bottom of the representable range cannot be
// distinguished by parity alone. Count them separately on short blocks.
pub(super) fn pair(
    a: MatRef<'_, f64>,
    estimates: [f64; 2],
    ws: &mut Workspace,
) -> Result<[f64; 2]> {
    let mut out = [0.; 2];
    for (index, estimate) in estimates.into_iter().enumerate() {
        let ticks = locate(1 << 53, estimate.to_bits(), |low| {
            count_below(a, low, ws).map(|count| count > index)
        })?;
        if ticks == 1 << 53 {
            return Err(linearspan_core::Error::NumericalInstability {
                detail: "triangular singular value outside its rounding interval".to_owned(),
            });
        }
        out[index] = f64::from_bits(ticks);
    }
    Ok(out)
}

// The caller supplies a nonsingular lower triangle. Workspace for
// n >= 128 fits in the 3n² f64 slots reserved by the SVD merge.
pub(super) fn rounded(
    a: MatRef<'_, f64>,
    j: usize,
    estimate: u64,
    isolated: bool,
    ws: &mut Workspace,
) -> Result<u64> {
    let n = a.ncols();
    if estimate == 0 {
        let (x, _) = ws.try_alloc::<f64>(2 * n)?;
        let pairs = x.as_chunks_mut::<2>().0;
        if witness(a, j, false, pairs) || witness(a.transpose(), j, true, pairs) {
            return Ok(0);
        }
    }
    let exact = if a[(j, j)].abs() >= 32. * f64::MIN_POSITIVE {
        None
    } else {
        match n {
            1..=8 => short::<8>(a, j, estimate),
            9..=32 => short::<32>(a, j, estimate),
            33..=127 => short::<127>(a, j, estimate),
            _ => {
                let (b, _) = ws.try_alloc_zeroed::<f64>(n)?;
                if bounded(a, j, false, b) && bounded(a.transpose(), j, true, b) {
                    let (w, _) = ws.try_alloc_zeroed::<i64>(n * 2 * W)?;
                    moments(
                        a,
                        j,
                        estimate,
                        w.as_chunks_mut::<W>().0.as_chunks_mut::<2>().0,
                    )
                } else {
                    None
                }
            }
        }
    };
    if let Some(units) = exact {
        return Ok(units);
    }
    // Up to 2^53 units the bits give the tick count. Larger diagonal
    // entries already exceed the search interval.
    locate(a[(j, j)].abs().to_bits(), estimate, |low| {
        if isolated {
            gram_midpoint_negative(a, low, ws)
        } else {
            count_below(a, low, ws).map(|count| count != 0)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use linearspan_core::{Mat, minor::gram_midpoint_negative};

    #[test]
    fn bracket_recovers_after_a_bad_initial_estimate() {
        for ticks in [1, 2, 5, 37, 1 << 52, (1 << 53) + 2] {
            let top = ticks.min(1 << 53);
            for root in [0, 1, top / 2, top - 1, top] {
                for guess in [0, root, top / 2, top, top + 1] {
                    let found = locate(ticks, guess, |k| Ok::<_, ()>(k >= root)).unwrap();
                    assert_eq!(found, root);
                }
            }
        }
    }

    #[test]
    fn inverse_moment_bounds_agree_with_exact_determinants() {
        let mut ws = Workspace::new();
        let mut a = Mat::identity(3, 3);
        a[(1, 0)] = -1.;
        a[(2, 1)] = -1.;
        for t in [1, 3, 11, (1 << 52) + 1, (1 << 53) + 1] {
            for b in [-1., 0., 1.] {
                a[(2, 0)] = b;
                a[(1, 1)] = -f64::from_bits(t);
                let expected = short::<8>(a.as_ref(), 1, t / 2).unwrap();
                if expected != 0 {
                    assert!(!gram_midpoint_negative(a.as_ref(), expected - 1, &mut ws).unwrap());
                }
                assert!(gram_midpoint_negative(a.as_ref(), expected, &mut ws).unwrap());
            }
        }
    }

    #[test]
    fn unresolved_moments_fall_back_and_a_large_inverse_proves_underflow() {
        let mut ws = Workspace::new();
        let mut a = Mat::identity(3, 3);
        a[(1, 0)] = 1.;
        a[(1, 1)] = f64::from_bits(3);
        a[(2, 0)] = 1.;
        a[(2, 1)] = 2_f64.powi(-96);
        a[(2, 2)] = a[(2, 1)];
        // Mixed diagonal scales exceed the interval divider's range.
        assert!(short::<8>(a.as_ref(), 1, 1).is_none());
        let exact = rounded(a.as_ref(), 1, 1, true, &mut ws).unwrap();
        assert!(exact > 0);
        assert!(!gram_midpoint_negative(a.as_ref(), exact - 1, &mut ws).unwrap());
        assert!(gram_midpoint_negative(a.as_ref(), exact, &mut ws).unwrap());
        a[(0, 0)] = 1e-280;
        a[(1, 1)] = 1e-280;
        let mut buf = [[f64::NAN; 2]; 3];
        assert!(witness(a.as_ref(), 0, false, &mut buf));
        assert!(witness(a.as_ref().transpose(), 1, true, &mut buf));
        assert_eq!(rounded(a.as_ref(), 0, 0, true, &mut ws).unwrap(), 0);
    }
}
