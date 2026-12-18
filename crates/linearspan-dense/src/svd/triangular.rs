//! Restore isolated triangular modes below the reduction error.
use super::ThinSvd;
use crate::{ilog2_floor_pos, scale_by_pow2_exp};
use linearspan_core::{Error, Mat, MatMut, MatRef, Result, Workspace};

// Use the same backward-error scale to select suspect roots and to
// cover estimates just above the normal/subnormal boundary.
fn tolerance(n: usize) -> f64 {
    16. * n as f64 * f64::EPSILON
}

fn near_underflow(s: f64, n: usize) -> bool {
    s <= f64::MIN_POSITIVE * (1. + tolerance(n))
}

// Only a nonsingular block gets here. Zero would lose a real mode.
fn check_tiny(
    a: MatRef<'_, f64>,
    j: usize,
    estimate: f64,
    isolated: bool,
    ws: &mut Workspace,
) -> Result<f64> {
    let units = super::midpoint::rounded(a, j, estimate.to_bits(), isolated, ws)?;
    if units == 0 {
        return Err(Error::NumericalInstability {
            detail: "an isolated triangular singular value underflowed".to_owned(),
        });
    }
    Ok(f64::from_bits(units))
}

// If two small values lose relative accuracy, use the adjugate J.
// Its restriction to the complements of the leading vectors has
// singular values s0*s1 and s0*s2, in reverse order of the original
// directions. Work with the larger product and the determinant.
fn cofactor_pair(
    a: MatRef<'_, f64>,
    f: &mut ThinSvd,
    start: usize,
    j: usize,
    transposed: bool,
    ws: &mut Workspace,
) -> Result<bool> {
    use linearspan_core::{exact::scaled_triple_sum as exact, l2_norm};
    let mut cols = [0; 3];
    // local_modes has already checked the dimension of this subspace.
    let modes = (0..f.s.len()).filter(|&k| supported(f, start, start + 3, k));
    for (index, k) in cols.iter_mut().zip(modes) {
        *index = k;
    }
    let [first, mid, last] = cols;
    let a = a.submatrix(start, start, 3, 3)?;
    let (d, b, c, t, h, g) = (
        a[(0, 0)],
        a[(1, 0)],
        a[(2, 0)],
        a[(1, 1)],
        a[(2, 1)],
        a[(2, 2)],
    );
    let product = |x, y| exact([[x, y, 1.]]);
    let entries = [
        product(t, g)?,
        (0., 0),
        (0., 0),
        product(-b, g)?,
        product(d, g)?,
        (0., 0),
        exact([[b, h, 1.], [-c, t, 1.]])?,
        product(-d, h)?,
        product(d, t)?,
    ];
    let Some(shift) = entries
        .iter()
        .filter_map(|&(m, e)| (m != 0.).then_some(e))
        .max()
    else {
        // Every order-two minor is exactly zero, proving rank at most
        // one even when the input is outside the short outer-product range.
        f.s[mid] = 0.;
        f.s[last] = 0.;
        return Ok(true);
    };
    let adj = entries.map(|(m, e)| scale_by_pow2_exp(m, e - shift));
    // B = V_tail^T adj(A) U_tail. The available adjugate is for
    // the lower orientation, so transpose it along with the input.
    let reduced = [mid, last].map(|p| {
        [mid, last].map(|q| {
            let mut value = 0.;
            for i in 0..3 {
                for j in 0..3 {
                    let at = if transposed { 3 * j + i } else { 3 * i + j };
                    value += f.v[(start + i, p)] * adj[at] * f.u[(start + j, q)];
                }
            }
            value
        })
    });
    let (length, left, right) = super::qr_iter::leading_pair(reduced);
    if length == 0. || !length.is_finite() {
        return Ok(false);
    }
    let (det, de) = exact([[d, t, g]])?;
    let m = f.s[first];
    let e = ilog2_floor_pos(m);
    let mut second = scale_by_pow2_exp(length / scale_by_pow2_exp(m, -e), shift - e);
    let mut small = scale_by_pow2_exp(det.abs() / length, de - shift);
    if !second.is_finite() || second > m {
        return Ok(false);
    }
    // Use the recovered second root for the separation check. The
    // reduction can perturb both small values on the scale of the first.
    if near_underflow(second, 3) {
        [small, second] = super::midpoint::pair(a, [small, second], ws)?;
        if second == 0. || (det != 0. && small == 0.) {
            return Err(Error::NumericalInstability {
                detail: "a nonzero cofactor mode underflowed".to_owned(),
            });
        }
    } else if det != 0. && near_underflow(small, 3) {
        small = check_tiny(
            a,
            j - start,
            small,
            second > 2. * f64::MIN_POSITIVE * (1. + tolerance(3)),
            ws,
        )?;
    }
    let expand = |q: &Mat<f64>, [x, y]: [f64; 2]| {
        std::array::from_fn(|i| x * q[(start + i, mid)] + y * q[(start + i, last)])
    };
    let u = expand(&f.u, right);
    let v = expand(&f.v, left).map(|x| x * det.signum());
    // Normalize each cross product. Pick the middle pair's orientation
    // so det(U)det(V) has the required sign, including after transposition.
    let cross = |[x, y, z]: [f64; 3], [a, b, c]: [f64; 3]| -> Result<[f64; 3]> {
        let mut d = [y * c - z * b, z * a - x * c, x * b - y * a];
        let norm = l2_norm(&d);
        if norm == 0. || !norm.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "dependent cofactor directions in triangular SVD".to_owned(),
            });
        }
        for item in &mut d {
            *item /= norm;
        }
        Ok(d)
    };
    for (basis, tiny, sign) in [(&mut f.u, u, 1.), (&mut f.v, v, det.signum())] {
        let big = std::array::from_fn(|i| basis[(start + i, first)]);
        let next = cross(tiny, big)?;
        let end = cross(big, next)?;
        for i in 0..3 {
            basis[(start + i, mid)] = sign * next[i];
            basis[(start + i, last)] = end[i];
        }
    }
    f.s[mid] = second;
    f.s[last] = small;
    Ok(true)
}

// The determinant divided by all well-separated roots supplies a
// second estimate when the two components of the projection are small.
// Normalize after every factor to avoid either end of the binary64 range.
fn from_diagonal(a: MatRef<'_, f64>, f: &ThinSvd, start: usize, end: usize, last: usize) -> f64 {
    let mut m = 1.;
    let mut e = 0i64;
    let mut update = |x: f64, divide: bool| {
        let r = ilog2_floor_pos(x);
        let term = scale_by_pow2_exp(x, -r);
        if divide {
            m /= term;
            e -= i64::from(r);
        } else {
            m *= term;
            e += i64::from(r);
        }
        let power = ilog2_floor_pos(m);
        m = scale_by_pow2_exp(m, -power);
        e += i64::from(power);
    };
    for i in start..end {
        update(a[(i, i)].abs(), false);
    }
    for k in 0..last {
        if supported(f, start, end, k) {
            update(f.s[k], true);
        }
    }
    super::scale_by_pow2_i64(m, e)
}

// Retrieve det(U_block) and det(V_block) by orthogonal QR. Each
// nonidentity reflector contributes one minus sign.
fn basis_negative(
    q: MatRef<'_, f64>,
    f: &ThinSvd,
    start: usize,
    end: usize,
    ws: &mut Workspace,
) -> Result<bool> {
    let size = end - start;
    let (buf, _) = ws.try_alloc::<f64>(size * size)?;
    let modes = (0..f.s.len()).filter(|&k| supported(f, start, end, k));
    for (col, k) in buf.chunks_exact_mut(size).zip(modes) {
        for (i, val) in col.iter_mut().enumerate() {
            *val = q[(i + start, k)];
        }
    }
    let mut neg = false;
    crate::qr_small::factor_packed(size, size, buf, |_, beta, tau| {
        crate::spectral::checked_reflector((beta, tau))?;
        if beta == 0. {
            return Err(Error::NumericalInstability {
                detail: "could not determine triangular SVD orientation".to_owned(),
            });
        }
        neg ^= beta.is_sign_negative() ^ (tau != 0.);
        Ok(true)
    })?;
    Ok(neg)
}

fn supported(f: &ThinSvd, start: usize, end: usize, k: usize) -> bool {
    end - start == f.s.len() || (start..end).any(|i| f.u[(i, k)] != 0. || f.v[(i, k)] != 0.)
}

// Only use a diagonal block when the reduction has kept its singular
// vectors separate. Equal roots may mix across a boundary. Requiring
// exactly 'len' supported columns avoids guessing their correspondence.
fn local_modes(f: &ThinSvd, start: usize, end: usize) -> Option<(f64, f64, usize)> {
    let n = f.s.len();
    if end - start == n {
        return Some((f.s[0], f.s[n - 2], n - 1));
    }
    let mut count = 0;
    let (mut peak, mut gap, mut last) = (0f64, 0f64, 0);
    for k in 0..n {
        if supported(f, start, end, k) {
            count += 1;
            peak = peak.max(f.s[k]);
            gap = f.s[last];
            last = k;
        }
    }
    (count == end - start).then_some((peak, gap, last))
}

// At an isolated small diagonal t, (A^-1)[j,j] = 1/t =
// sum_i V[j,i] U[j,i] / s[i]. The contribution of all but the last
// local mode after scaling by t is at most |t| / s[penultimate]
// by Cauchy-Schwarz. Recover the magnitude and sign separately.
fn refine_block(
    a: MatRef<'_, f64>,
    f: &mut ThinSvd,
    start: usize,
    end: usize,
    transposed: bool,
    ws: &mut Workspace,
) -> Result<bool> {
    let mut j = start;
    for i in start + 1..end {
        if a[(i, i)].abs() < a[(j, j)].abs() {
            j = i;
        }
    }
    let t = a[(j, j)];
    if end - start == 1 {
        return Ok(t == 0.);
    }
    let Some((peak, gap, k)) = local_modes(f, start, end) else {
        return Ok(t == 0.);
    };
    let noise = tolerance(end - start) * peak;
    let uncertain = f.s[k] <= f64::EPSILON.sqrt() * peak;
    if uncertain
        && end - start == 3
        && gap < peak / 16.
        && cofactor_pair(a, f, start, j, transposed, ws)?
    {
        return Ok(t == 0.);
    }
    if end - start == 3 && t != 0. && near_underflow(gap, 3) {
        let Some(mid) = (0..k).rev().find(|&i| supported(f, start, end, i)) else {
            return Ok(false);
        };
        let block = a.submatrix(start, start, 3, 3)?;
        let [small, second] = super::midpoint::pair(block, [f.s[k], gap], ws)?;
        if small == 0. {
            return Err(Error::NumericalInstability {
                detail: "a triangular singular value underflowed".to_owned(),
            });
        }
        f.s[mid] = second;
        f.s[k] = small;
        return Ok(false);
    }
    // A zero pivot proves a null direction independently of the
    // computed gap. Keep this proof local to its own invariant block.
    if t == 0. {
        f.s[k] = 0.;
        return Ok(true);
    }
    if gap <= noise || !uncertain {
        return Ok(false);
    }
    let coeff = f.u[(j, k)] * f.v[(j, k)];
    let projected = t.abs() <= f64::EPSILON * gap && coeff.abs() >= 1. / 16.;
    let mut sigma = if projected {
        (t * coeff).abs()
    } else {
        from_diagonal(a, f, start, end, k)
    };
    // Dividing the determinant by a poorly resolved neighbor transfers
    // that neighbor's relative error to the smallest root. When the two
    // estimates agree to within this uncertainty, retain the QR result.
    // At the normal boundary decide the rounding from the input instead.
    let uncertainty = noise / gap;
    if (f.s[k] - sigma).abs() <= uncertainty * sigma {
        sigma = f.s[k];
    }
    let tiny = sigma <= (1. + uncertainty) * f64::MIN_POSITIVE;
    if tiny {
        let block = a.submatrix(start, start, end - start, end - start)?;
        sigma = check_tiny(
            block,
            j - start,
            sigma,
            gap > noise + 2. * f64::MIN_POSITIVE,
            ws,
        )?;
    }
    if !sigma.is_finite() || sigma > gap {
        return Err(Error::NumericalInstability {
            detail: "inconsistent isolated triangular singular value".to_owned(),
        });
    }
    let flip = if projected || (t.abs() <= f64::EPSILON * gap && coeff.abs() > noise / gap) {
        t.is_sign_negative() != coeff.is_sign_negative()
    } else {
        let det = (start..end).fold(false, |negative, i| negative ^ a[(i, i)].is_sign_negative());
        det ^ basis_negative(f.u.as_ref(), f, start, end, ws)?
            ^ basis_negative(f.v.as_ref(), f, start, end, ws)?
    };
    if flip {
        for i in 0..f.s.len() {
            f.u[(i, k)] = -f.u[(i, k)];
        }
    }
    f.s[k] = sigma;
    Ok(false)
}

fn refine_triangular(a: MatRef<'_, f64>, f: &mut ThinSvd, ws: &mut Workspace) -> Result<bool> {
    let n = a.ncols();
    if n < 3
        || n != a.nrows()
        || (f.s[n - 1] > f64::EPSILON.sqrt() * f.s[0] && !near_underflow(f.s[n - 1], n))
    {
        return Ok(false);
    }
    let Some((a, lower)) = triangular_lower(a) else {
        return Ok(false);
    };
    let mut start = 0;
    let mut end = 1;
    let mut nulls = 0;
    for i in 0..n {
        if let Some(k) = (end..n).rev().find(|&k| a[(k, i)] != 0.) {
            end = k + 1;
        }
        if i + 1 == end {
            nulls += usize::from(refine_block(a, f, start, end, !lower, ws)?);
            start = end;
            end += 1;
        }
    }
    super::dc::sort_svd_descending_in_place(&mut f.s, f.u.as_mut(), f.v.as_mut().transpose_mut())?;
    Ok(nulls > 0 && f.s.iter().filter(|&&s| s == 0.).count() <= nulls)
}

fn triangular_lower(a: MatRef<'_, f64>) -> Option<(MatRef<'_, f64>, bool)> {
    let n = a.ncols();
    let mut lower = true;
    let mut upper = true;
    for col in 0..n {
        for row in col + 1..n {
            lower &= a[(col, row)] == 0.;
            upper &= a[(row, col)] == 0.;
            if !(upper || lower) {
                return None;
            }
        }
    }
    Some((if lower { a } else { a.transpose() }, lower))
}

pub(super) fn refine(
    a: MatRef<'_, f64>,
    f: &mut ThinSvd,
    work: &mut Mat<f64>,
    ordered: bool,
    ws: &mut Workspace,
) -> Result<bool> {
    if ordered {
        refine_ordered(a, f, work, ws)
    } else {
        refine_triangular(a, f, ws)
    }
}

// Sorting both axes by connected component reveals independent triangular
// blocks even when their original indices alternate. Stable index order
// inside a component preserves triangularity. When gathering, report
// whether upper orientation requires exchanging the two bases.
pub(super) fn gather_if_interleaved(
    a: MatRef<'_, f64>,
    dst: MatMut<'_, f64>,
    shift: i32,
    ws: &mut Workspace,
) -> Result<Option<bool>> {
    let n = a.nrows();
    let Some((lower, transpose)) = triangular_lower(a) else {
        return Ok(None);
    };
    if (1..n).all(|i| lower[(i, i - 1)] != 0.) {
        return Ok(None);
    }
    let mut low = f64::MAX;
    let mut peak = 0.0_f64;
    for j in 0..n {
        low = low.min(lower[(j, j)].abs());
        for i in j..n {
            peak = peak.max(lower[(i, j)].abs());
        }
    }
    if low > tolerance(n) * peak {
        return Ok(None);
    }
    let mut short_order = [0usize; crate::qr_small::SHORT_ROWS];
    let (order, recoverable) = component_order(a, ws, &mut short_order)?;
    if !recoverable || order.is_sorted() {
        return Ok(None);
    }
    // A dense 3x3 block may coexist with a long bidiagonal. Keep all
    // bidiagonal components upper to avoid a destructive left reflector.
    gather(lower.transpose(), dst, order, shift);
    Ok(Some(transpose))
}

// A short-lived permutation shares the preallocated reduction workspace.
// Rebuild it on the exceptional path after each consumer of that storage.
fn component_order<'a>(
    a: MatRef<'_, f64>,
    ws: &'a mut Workspace,
    short: &'a mut [usize],
) -> Result<(&'a mut [usize], bool)> {
    let n = a.ncols();
    let order = if n <= short.len() {
        &mut short[..n]
    } else {
        ws.try_alloc::<usize>(n)?.0
    };
    for (i, entry) in order.iter_mut().enumerate() {
        *entry = i;
    }
    let mut recoverable = true;
    // Flood fill in place. At most n rows are visited in total.
    let mut start = 0;
    while start < n {
        let mut first = start;
        for i in start + 1..n {
            if order[i] < order[first] {
                first = i;
            }
        }
        order.swap(start, first);
        let mut end = start + 1;
        let mut next = start;
        while next < end {
            let i = order[next];
            // Each newly found neighbor joins the front of the unvisited
            // suffix. A swapped-out index was already checked for this row.
            let unvisited = end..n;
            for p in unvisited {
                let j = order[p];
                if a[(i, j)] != 0. || a[(j, i)] != 0. {
                    order.swap(p, end);
                    end += 1;
                }
            }
            next += 1;
        }
        let block = &mut order[start..end];
        block.sort_unstable();
        // Every affected component must have a direct bidiagonal
        // reduction or an independent cofactor recovery.
        if block.len() > 3 {
            for i in 2..block.len() {
                let p = block[i];
                recoverable &= block[..i - 1]
                    .iter()
                    .all(|&q| a[(p, q)] == 0. && a[(q, p)] == 0.);
            }
        }
        start = end;
    }
    Ok((order, recoverable))
}

fn gather(a: MatRef<'_, f64>, mut dst: MatMut<'_, f64>, order: &[usize], shift: i32) {
    for (j, &src_j) in order.iter().enumerate() {
        for (i, &src_i) in order.iter().enumerate() {
            dst[(i, j)] = scale_by_pow2_exp(a[(src_i, src_j)], shift);
        }
    }
}

#[inline(never)]
fn refine_ordered(
    a: MatRef<'_, f64>,
    f: &mut ThinSvd,
    work: &mut Mat<f64>,
    ws: &mut Workspace,
) -> Result<bool> {
    let n = a.ncols();
    let mut short_order = [0usize; crate::qr_small::SHORT_ROWS];
    let mut short = [0.; crate::qr_small::SHORT_ROWS * crate::qr_small::SHORT_ROWS];
    let mut original = if n <= crate::qr_small::SHORT_ROWS {
        MatMut::from_col_major_slice_mut(&mut short[..n * n], n, n)?
    } else {
        work.as_mut()
    };
    // Restore unscaled entries without relying on an inverse scaling.
    gather(
        a,
        original.reborrow_mut(),
        component_order(a, ws, &mut short_order)?.0,
        0,
    );
    let structural_zero = refine_triangular(original.as_ref(), f, ws)?;
    let order = if n <= short_order.len() {
        &mut short_order[..n]
    } else {
        component_order(a, ws, &mut short_order)?.0
    };
    // Undo the same row permutation in both recovered bases.
    for i in 0..n {
        while order[i] != i {
            let j = order[i];
            for q in [&mut f.u, &mut f.v] {
                for col in 0..n {
                    let x = q[(i, col)];
                    q[(i, col)] = q[(j, col)];
                    q[(j, col)] = x;
                }
            }
            order.swap(i, j);
        }
    }
    Ok(structural_zero)
}
