//! Multi-column Woodbury update. B = A^-1 and D = C^-1.
use linearspan_blas::{gemm, gemm_into};
use linearspan_core::{
    AlignedVec, Error, Mat, MatMut, MatRef, Result, Workspace, auto_gemm_par,
    exact::sum_triple_products, minor::Prime31, validate_finite_mat_named,
};

use crate::{ColPivQr, EquilibratedLu, ilog2_floor_pos, scale_by_pow2_exp};

type View<'a> = MatRef<'a, f64>;

fn copy(a: View<'_>) -> Result<Mat<f64>> {
    let mut out = Mat::try_zeros(a.nrows(), a.ncols())?;
    out.as_mut().copy_from(a)?;
    Ok(out)
}

// Scaling a column of U and D (or a row of V and D) together preserves
// U D^-1 V. Only take shifts that preserve every participating bit.
fn balance(mut u: MatMut<'_, f64>, mut d: MatMut<'_, f64>) {
    for j in 0..u.ncols() {
        let peak = (0..u.nrows()).map(|i| u[(i, j)].abs()).fold(0.0, f64::max);
        let shift = -ilog2_floor_pos(peak);
        if shift == 0 {
            continue;
        }
        let exact = |x| scale_by_pow2_exp(scale_by_pow2_exp(x, shift), -shift) == x;
        if (0..u.nrows()).all(|i| exact(u[(i, j)])) && (0..d.nrows()).all(|i| exact(d[(i, j)])) {
            for i in 0..u.nrows() {
                u[(i, j)] = scale_by_pow2_exp(u[(i, j)], shift);
            }
            for i in 0..d.nrows() {
                d[(i, j)] = scale_by_pow2_exp(d[(i, j)], shift);
            }
        }
    }
}

pub(super) fn update(b: View<'_>, u: View<'_>, d: View<'_>, v: View<'_>) -> Result<Mat<f64>> {
    let (n, k) = (b.nrows(), d.nrows());
    let par = auto_gemm_par(n, n, k);
    let mut ws = Workspace::new();
    let (mut us, mut ds, mut vs) = (copy(u)?, copy(d)?, copy(v)?);
    balance(us.as_mut(), ds.as_mut());
    balance(vs.as_mut().transpose_mut(), ds.as_mut().transpose_mut());
    let (u, d, v) = (us.as_ref(), ds.as_ref(), vs.as_ref());
    let mut h = Mat::try_zeros(n, k)?;
    let mut w = Mat::try_zeros(k, n)?;
    gemm_into(0., h.as_mut(), 1., b, u, par, &mut ws)?;
    gemm_into(0., w.as_mut(), 1., v, b, par, &mut ws)?;
    let mut cap = copy(d)?;
    gemm_into(1., cap.as_mut(), 1., v, h.as_ref(), par, &mut ws)?;

    // Revisit entries where D and/or terms of V(BU) cancel, before LU
    // can mistake a rounded zero for an exact zero pivot.
    for j in 0..k {
        for i in 0..k {
            let peak = (0..n)
                .map(|r| (v[(i, r)] * h[(r, j)]).abs())
                .fold(d[(i, j)].abs(), f64::max);
            if cap[(i, j)].abs() * 512. < peak || !cap[(i, j)].is_finite() {
                let terms = (0..n).filter(|&r| v[(i, r)] != 0.).flat_map(|r| {
                    (0..n)
                        .filter(|&s| u[(s, j)] != 0.)
                        .map(move |s| [v[(i, r)], b[(r, s)], u[(s, j)]])
                });
                cap[(i, j)] =
                    sum_triple_products(core::iter::once([d[(i, j)], 1., 1.]).chain(terms))?;
            }
        }
    }
    // Repeated directions can be ill-conditioned well before LU
    // declares numerical singularity. Compress them while D still
    // contributes a few low bits to K.
    if weak_shift(cap.as_ref(), d) && (support(v)?.len() < k || support(u.transpose())?.len() < k) {
        return supported(b, u, d, v);
    }
    let lu = EquilibratedLu::factor(cap.as_ref())?;
    let mut y = Mat::try_zeros(k, n)?;
    lu.solve_mat_into(w.as_ref(), y.as_mut(), par, &mut ws)?;
    let mut x = copy(b)?;
    gemm_into(1., x.as_mut(), -1., h.as_ref(), y.as_ref(), par, &mut ws)?;

    // K Y = V B and P K = B U imply V X = D Y and X U = P D.
    // Identify both sets before modifying either one.
    let rows = cancelled(b, x.as_ref())?;
    let cols = cancelled(b.transpose(), x.as_ref().transpose())?;
    if !rows.is_empty() && rows.len() <= k {
        recover(v, d, y.as_ref(), x.as_mut(), rows.as_slice())?;
    }
    if !cols.is_empty() && cols.len() <= k {
        let pt =
            EquilibratedLu::factor(cap.as_ref().transpose())?.solve_mat(h.as_ref().transpose())?;
        recover(
            u.transpose(),
            d.transpose(),
            pt.as_ref(),
            x.as_mut().transpose_mut(),
            cols.as_slice(),
        )?;
    }
    checked(x)
}

fn checked(x: Mat<f64>) -> Result<Mat<f64>> {
    // A nonsingular inverse cannot contain a wholly zero row or column.
    if validate_finite_mat_named("out", x.as_ref()).is_err()
        || (0..x.nrows()).any(|i| {
            (0..x.ncols()).all(|j| x[(i, j)] == 0.) || (0..x.ncols()).all(|j| x[(j, i)] == 0.)
        })
    {
        return Err(Error::NumericalInstability {
            detail: "Woodbury inverse overflowed or lost a whole row or column".to_owned(),
        });
    }
    Ok(x)
}

fn row_peak(a: View<'_>, i: usize) -> f64 {
    (0..a.ncols()).map(|j| a[(i, j)].abs()).fold(0., f64::max)
}

fn cancelled(b: View<'_>, x: View<'_>) -> Result<AlignedVec<usize>> {
    let mut rows = AlignedVec::try_with_capacity(b.nrows())?;
    for i in 0..b.nrows() {
        if row_peak(x, i) * 512. < row_peak(b, i) {
            rows.try_push(i)?;
        }
    }
    Ok(rows)
}

fn gather(a: View<'_>, rows: &[usize]) -> Result<Mat<f64>> {
    let mut out = Mat::try_zeros(rows.len(), a.ncols())?;
    for (r, &i) in rows.iter().enumerate() {
        for j in 0..a.ncols() {
            out[(r, j)] = a[(i, j)];
        }
    }
    Ok(out)
}

fn scatter(mut x: MatMut<'_, f64>, rows: &[usize], z: View<'_>) {
    for (r, &i) in rows.iter().enumerate() {
        for j in 0..x.ncols() {
            x[(i, j)] = z[(r, j)];
        }
    }
}

// V[:,S] X[S,:] = D Y - V[:,!S] X[!S,:]. The transposed update
// gives the column version. Never infer missing rows from a deficient panel.
fn recover(
    v: View<'_>,
    d: View<'_>,
    y: View<'_>,
    x: MatMut<'_, f64>,
    rows: &[usize],
) -> Result<()> {
    let panel = gather(v.transpose(), rows)?;
    let par = auto_gemm_par(v.nrows(), x.ncols(), v.ncols());
    let mut rhs = gemm(d, y, par)?;
    let mut rest = copy(v)?;
    for &j in rows {
        for i in 0..v.nrows() {
            rest[(i, j)] = 0.;
        }
    }
    if rows.len() < v.ncols() {
        gemm_into(
            1.,
            rhs.as_mut(),
            -1.,
            rest.as_ref(),
            x.as_ref(),
            par,
            &mut Workspace::new(),
        )?;
    }
    let mut a = copy(panel.as_ref().transpose())?;
    if rows.len() < v.nrows() {
        // A large cancellation in one equation can swamp an accurate
        // constraint in ordinary least squares. Pivot using estimated
        // absolute error scales, then solve the original equations.
        let weights = weighted_panel(panel, d, y, rest.as_ref(), x.as_ref())?;
        let qr = ColPivQr::factor(weights.as_ref())?;
        let pivots = qr.independent_columns();
        if pivots.len() != rows.len() {
            return Ok(());
        }
        a = gather(a.as_ref(), pivots)?;
        rhs = gather(rhs.as_ref(), pivots)?;
    }
    let lu = match EquilibratedLu::factor(a.as_ref()) {
        Ok(lu) => lu,
        Err(Error::SingularMatrix { .. }) => return Ok(()),
        Err(e) => return Err(e),
    };
    let z = lu.solve_mat(rhs.as_ref())?;
    scatter(x, rows, z.as_ref());
    Ok(())
}

fn peaks(x: View<'_>) -> Result<AlignedVec<f64>> {
    let mut norms = AlignedVec::try_with_capacity(x.nrows())?;
    for i in 0..x.nrows() {
        norms.try_push(row_peak(x, i))?;
    }
    Ok(norms)
}

fn weighted_panel(
    mut panel: Mat<f64>,
    d: View<'_>,
    y: View<'_>,
    rest: View<'_>,
    x: View<'_>,
) -> Result<Mat<f64>> {
    let yn = peaks(y)?;
    let xn = peaks(x)?;
    let mut weights = AlignedVec::<i32>::try_with_capacity(panel.ncols())?;
    for i in 0..panel.ncols() {
        let a = (0..d.ncols())
            .map(|j| d[(i, j)].abs() * yn[j])
            .fold(0., f64::max);
        let b = (0..rest.ncols())
            .map(|j| rest[(i, j)].abs() * xn[j])
            .fold(0., f64::max);
        weights.try_push(ilog2_floor_pos(a.max(b)))?;
    }
    // Normalize each unknown too so disparate scales do not lower
    // the numerical rank of the weighted constraints.
    for j in 0..panel.nrows() {
        let top = (0..panel.ncols())
            .filter(|&i| panel[(j, i)] != 0.)
            .map(|i| ilog2_floor_pos(panel[(j, i)]) - weights[i])
            .max()
            .unwrap_or(0);
        for i in 0..panel.ncols() {
            panel[(j, i)] = scale_by_pow2_exp(panel[(j, i)], -weights[i] - top);
        }
    }
    Ok(panel)
}

fn support(v: View<'_>) -> Result<AlignedVec<usize>> {
    let mut rows = AlignedVec::try_with_capacity(v.ncols())?;
    for j in 0..v.ncols() {
        if (0..v.nrows()).any(|i| v[(i, j)] != 0.) {
            rows.try_push(j)?;
        }
    }
    Ok(rows)
}

// Solving D Z = V introduces roundoff which can make an exactly singular
// update look invertible. Only compress when at least eight bits of a
// shift in D are at risk, and no row or column vanished.
fn weak_shift(cap: View<'_>, d: View<'_>) -> bool {
    let k = cap.nrows();
    (0..k).all(|i| row_peak(cap, i) > 0. && row_peak(cap.transpose(), i) > 0.)
        && (0..k).any(|i| {
            (0..k).any(|j| {
                let a = cap[(i, j)].abs();
                let shift = d[(i, j)].abs();
                shift != 0. && a > 256. * shift
            })
        })
}

// Before switching formulations, require a full-rank witness for the
// *unrounded* K. Each residue carries a 2^1074 factor, so scale D by two
// additional units. The common scale (including rank_mod's conversion)
// is invertible modulo every odd prime. A failed search is inconclusive:
// conservatively retain the singularity error. Each product plus a
// residue is below 2^62, and each reduced entry fits exactly in f64.
fn witnessed(
    b: View<'_>,
    u: View<'_>,
    d: View<'_>,
    v: View<'_>,
    rows: &[usize],
    cols: &[usize],
) -> Result<bool> {
    let k = d.nrows();
    let mut cap = Mat::<f64>::try_zeros(k, k)?;
    let mut basis =
        AlignedVec::<f64>::try_zeroed(k.checked_mul(k).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?)?;
    let mut row = AlignedVec::<f64>::try_zeroed(k)?;
    for prime in Prime31::descending().take(3) {
        let p = prime.modulus();
        let unit = prime.residue(1.);
        for i in 0..k {
            for j in 0..k {
                cap[(i, j)] = (prime.residue(d[(i, j)]) * unit % p * unit % p) as f64;
            }
            for &s in cols {
                let vb = rows.iter().fold(0, |a, &r| {
                    (a + prime.residue(v[(i, r)]) * prime.residue(b[(r, s)])) % p
                });
                for j in 0..k {
                    cap[(i, j)] = ((cap[(i, j)] as u64 + vb * prime.residue(u[(s, j)])) % p) as f64;
                }
            }
        }
        if crate::spectral_rank::rank_mod(
            cap.as_ref(),
            false,
            prime,
            k - 1,
            basis.as_mut_slice(),
            row.as_mut_slice(),
        ) {
            return Ok(true);
        }
    }
    Ok(false)
}

// A row or column of I + G at the level of unit roundoff after adding
// the identity is not a pivot that equilibration may safely magnify.
fn shifted_factor(a: View<'_>, k: usize) -> Result<EquilibratedLu> {
    let noise = 8. * k as f64 * f64::EPSILON;
    if (0..a.nrows()).any(|i| row_peak(a, i) <= noise || row_peak(a.transpose(), i) <= noise) {
        return Err(Error::SingularMatrix {
            detail: "unresolved Woodbury support pivot".to_owned(),
        });
    }
    EquilibratedLu::factor(a)
}

// Repeated directions can hide D entirely in the rounded capacitance.
// For a small coordinate support S of V, form G = BU D^-1 V[:,S]
// and solve (I + G[S,:]) X[S,:] = B[S,:] instead. Order never exceeds k.
fn supported(b: View<'_>, u: View<'_>, d: View<'_>, v: View<'_>) -> Result<Mat<f64>> {
    let rows = support(v)?;
    let cols = support(u.transpose())?;
    let (r, k, n) = (rows.len(), d.nrows(), b.nrows());
    if r >= k && cols.len() < k {
        let xt = supported(b.transpose(), v.transpose(), d.transpose(), u.transpose())?;
        return copy(xt.as_ref().transpose());
    }
    if r >= k
        || r == 0
        || cols.is_empty()
        || !witnessed(b, u, d, v, rows.as_slice(), cols.as_slice())?
    {
        return Err(Error::SingularMatrix {
            detail: "singular Woodbury capacitance".to_owned(),
        });
    }
    let par = auto_gemm_par(n, n, r);
    let vr = gather(v.transpose(), rows.as_slice())?;
    let cv = EquilibratedLu::factor(d)?.solve_mat(vr.as_ref().transpose())?;
    // Reserve exponent headroom when several near-maximum terms
    // combine. Both the identity and the product receive this factor.
    let scale = if (0..k).any(|i| row_peak(cv.as_ref(), i) > f64::MAX / (2. * k as f64)) {
        scale_by_pow2_exp(1., -2 - k.ilog2() as i32)
    } else {
        1.
    };
    // This path is also used when opposite updates nearly cancel.
    // Sum the compressed product once, preserving small intervening terms.
    let mut t = Mat::try_zeros(n, r)?;
    for &i in cols.as_slice() {
        for j in 0..r {
            t[(i, j)] = sum_triple_products((0..k).map(|s| [u[(i, s)], cv[(s, j)], scale]))?;
        }
    }
    let g = gemm(b, t.as_ref(), par)?;
    let mut small = gather(g.as_ref(), rows.as_slice())?;
    for i in 0..r {
        small[(i, i)] += scale;
    }
    let br = gather(b, rows.as_slice())?;
    let mut xr = shifted_factor(small.as_ref(), k)?.solve_mat(br.as_ref())?;
    let mut x = copy(b)?;
    if r < n {
        gemm_into(
            1.,
            x.as_mut(),
            -1.,
            g.as_ref(),
            xr.as_ref(),
            par,
            &mut Workspace::new(),
        )?;
    }
    for i in 0..r {
        for j in 0..n {
            xr[(i, j)] *= scale;
        }
    }
    scatter(x.as_mut(), rows.as_slice(), xr.as_ref());
    if cols.len() <= k && r < n {
        let bc = gather(b.transpose(), cols.as_slice())?;
        let tc = gather(t.as_ref(), cols.as_slice())?;
        let sub = gather(bc.as_ref().transpose(), rows.as_slice())?;
        let mut other = gemm(tc.as_ref(), sub.as_ref(), par)?;
        for j in 0..cols.len() {
            other[(j, j)] += scale;
        }
        let mut xc = shifted_factor(other.as_ref().transpose(), k)?.solve_mat(bc.as_ref())?;
        for i in 0..cols.len() {
            for j in 0..n {
                xc[(i, j)] *= scale;
            }
        }
        scatter(x.as_mut().transpose_mut(), cols.as_slice(), xc.as_ref());
    }
    checked(x)
}
