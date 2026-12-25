//! Public-path regressions for spectral bases, scaling and solves.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use linearspan_blas::gemm;
use linearspan_core::{
    Col, Error, Mat, MatRef, Par, Result, Workspace, frobenius_norm, norm::scale_by_pow2_exp,
};
use linearspan_dense::{ColPivQr, GenSymEig, SymEig, SymEigBuffer, ThinSvd, ThinSvdBuffer};

struct ThreadCountingAllocator;

static THREAD_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static THREAD_REALLOCS: AtomicUsize = AtomicUsize::new(0);
static THREAD_DEALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNT_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[global_allocator]
static GLOBAL_ALLOC: ThreadCountingAllocator = ThreadCountingAllocator;

#[inline]
fn should_count_thread() -> bool {
    COUNT_THIS_THREAD
        .try_with(|flag| flag.get())
        .unwrap_or(false)
}

#[allow(
    unsafe_code,
    reason = "GlobalAlloc implementation required to verify zero heap allocations on warmed spectral Workspace reuse."
)]
// SAFETY: Delegates every allocation call directly to `std::alloc::System` while reading a
// `const`-initialized thread-local boolean and updating lock-free atomic counters without
// re-entering the allocator.
unsafe impl GlobalAlloc for ThreadCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_count_thread() {
            THREAD_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout preconditions for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_count_thread() {
            THREAD_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout preconditions for `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_count_thread() {
            THREAD_REALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer and layout preconditions for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if should_count_thread() {
            THREAD_DEALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` pointer and layout preconditions for `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn assert_zero_heap_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    static ALLOC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            let _ = COUNT_THIS_THREAD.try_with(|flag| flag.set(false));
        }
    }

    let _serial = ALLOC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    COUNT_THIS_THREAD.with(|flag| flag.set(false));
    THREAD_ALLOCS.store(0, Ordering::SeqCst);
    THREAD_REALLOCS.store(0, Ordering::SeqCst);
    THREAD_DEALLOCS.store(0, Ordering::SeqCst);
    COUNT_THIS_THREAD.with(|flag| flag.set(true));
    let _guard = ResetGuard;
    let out = f();
    COUNT_THIS_THREAD.with(|flag| flag.set(false));
    let allocs = THREAD_ALLOCS.load(Ordering::SeqCst);
    let reallocs = THREAD_REALLOCS.load(Ordering::SeqCst);
    let deallocs = THREAD_DEALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs, deallocs),
        (0, 0, 0),
        "{label}: expected 0 heap alloc/realloc/dealloc calls on warmed Workspace, got ({allocs}, {reallocs}, {deallocs})"
    );
    out
}

fn same_bits(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
    assert_eq!(a.shape(), b.shape());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            assert_eq!(a[(i, j)].to_bits(), b[(i, j)].to_bits(), "({i}, {j})");
        }
    }
}

// Checked GEMM rejects entries below half the least subnormal. A norm
// can still be measured in that case. Accumulate with an unrestricted
// exponent, and round only for the norm. Never accept overflow.
fn residual_product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let error = match gemm(a, b, Par::Seq) {
        Err(e @ Error::NumericalInstability { .. }) => e,
        result => return result,
    };
    let mut underflow = false;
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    for j in 0..b.ncols() {
        for i in 0..a.nrows() {
            let (m, e) = linearspan_core::exact::scaled_triple_sum(
                (0..a.ncols()).map(|k| [a[(i, k)], b[(k, j)], 1.]),
            )?;
            out[(i, j)] = scale_by_pow2_exp(m, e);
            if !out[(i, j)].is_finite() {
                return Err(error);
            }
            underflow |= m != 0. && out[(i, j)] == 0.;
        }
    }
    if underflow { Ok(out) } else { Err(error) }
}

fn orthogonality_defect(q: MatRef<'_, f64>) -> Result<f64> {
    let g = residual_product(q.transpose(), q)?;
    let err = Mat::from_fn(q.ncols(), q.ncols(), |i, j| g[(i, j)] - f64::from(i == j));
    frobenius_norm(err.as_ref())
}

fn reconstruction_error(
    a: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    d: &[f64],
    v: MatRef<'_, f64>,
) -> Result<f64> {
    let ud = Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)] * d[j]);
    let reconstructed = residual_product(ud.as_ref(), v.transpose())?;
    let err = Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        a[(i, j)] - reconstructed[(i, j)]
    });
    Ok(frobenius_norm(err.as_ref())? / frobenius_norm(a)?)
}

#[test]
fn isolated_pairs_keep_small_and_large_roots_in_their_original_units() {
    let tiny = f64::from_bits(1);
    let mut out = SymEigBuffer::default();
    let mut ws = Workspace::new();
    for n in [2, 3, 129] {
        let mut a = Mat::zeros(n, n);
        let par = Par::Threads(4);
        for sign in [1., -1.] {
            // The unscaled tangent denominator overflows, even though
            // both eigenvalues are finite. Evaluate the residual in units
            // of MAX to avoid overflowing the norm of the input.
            let x = sign * (f64::MAX * 0.5);
            a[(0, 0)] = x;
            a[(1, 1)] = tiny;
            a[(0, 1)] = x;
            a[(1, 0)] = x;
            let eig = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
            let q = eig.eigenvectors();
            let vals = eig.eigenvalues();
            assert!(vals[0] < 0. && vals[n - 1] > 0.);
            for j in [0, n - 1] {
                let lambda = vals[j] / f64::MAX;
                let u = q[(0, j)];
                let v = q[(1, j)];
                assert!((u.hypot(v) - 1.).abs() < 8. * f64::EPSILON);
                assert!((0.5 * sign * (u + v) - lambda * u).abs() < 8. * f64::EPSILON);
                assert!((0.5 * sign * u - lambda * v).abs() < 8. * f64::EPSILON);
            }

            // The determinant is -1. A downward shift would discard the
            // isolated small root before the final rescaling.
            a[(0, 0)] = sign * f64::MAX;
            a[(1, 1)] = 0.;
            a[(0, 1)] = 1.;
            a[(1, 0)] = 1.;
            let eig = SymEig::factor(a.as_ref()).unwrap();
            let index = if sign > 0. { 0 } else { n - 1 };
            assert_eq!(eig.eigenvalues()[index], -sign / f64::MAX);
        }

        let h = 2_f64.powi(-26);
        a[(1, 1)] = tiny;
        a[(0, 1)] = h;
        a[(1, 0)] = h;
        // det=2^-52, and the large root is strictly above 2^1023,
        // so the small root falls just below half a subnormal.
        a[(0, 0)] = 2_f64.powi(1023);
        assert!(matches!(
            SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        // The neighboring off-diagonal gives a representable root.
        a[(0, 1)] = h.next_down();
        a[(1, 0)] = h.next_down();
        let f = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
        assert_eq!(f.eigenvalues()[n - 2], tiny);
        // With a smaller leading entry the determinant is exactly zero.
        a[(0, 0)] = 2_f64.powi(1022);
        a[(0, 1)] = h;
        a[(1, 0)] = h;
        let f = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
        assert_eq!(f.eigenvalues()[n - 2].to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn deflation_cannot_hide_overflow_at_the_last_finite_bin() {
    let tiny = f64::from_bits(1);
    for sign in [1., -1.] {
        // Equal diagonals give exact roots ±(MAX ± b). At the
        // overflow midpoint the tie rounds away from MAX.
        let half = 2.0_f64.powi(970);
        let mut a = Mat::from_fn(2, 2, |i, j| if i == j { sign * f64::MAX } else { half });
        assert!(matches!(
            SymEig::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        a[(1, 0)] = half.next_down();
        a[(0, 1)] = half.next_down();
        let eig = SymEig::factor(a.as_ref()).unwrap();
        assert_eq!(eig.eigenvalues()[usize::from(sign > 0.)], sign * f64::MAX);

        // At these exact binary64 entries the larger magnitude root
        // rounds to MAX. Raising |b| by one ulp takes it past the bin.
        let b = 1.5915490827265473e308_f64;
        a[(0, 0)] = sign * 3.8864926991941657e307;
        a[(1, 1)] = sign * tiny;
        a[(0, 1)] = b;
        a[(1, 0)] = b;
        let eig = SymEig::factor(a.as_ref()).unwrap();
        assert_eq!(eig.eigenvalues()[usize::from(sign > 0.)], sign * f64::MAX);
        a[(0, 1)] = b.next_up();
        a[(1, 0)] = b.next_up();
        assert!(matches!(
            SymEig::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
    }
}

#[test]
fn tiny_tridiagonal_roots_are_distinct_from_structural_zeros() {
    let t = f64::from_bits(1);
    for sign in [-1., 1.] {
        for (b, c, middle) in [(2., 1., None), (1., 2., Some(t)), (1., 1., Some(t))] {
            // On the unperturbed null vector (c,0,-b), the first-order
            // correction is t*c²/(b²+c²). For b=c=1 the midpoint
            // determinant det(T - (t/2)I) = -t³/8 is strictly negative.
            let mut a =
                Mat::from_row_major_slice(&[sign * t, b, 0., b, sign * t, c, 0., c, 0.], 3, 3)
                    .unwrap();
            for layout in 0..2 {
                let eig = SymEig::factor_with_par(a.as_ref(), Par::Threads(4));
                let mut projection = a.clone();
                let psd =
                    SymEig::nearest_psd_in_place(projection.as_mut(), 0., &mut Workspace::new());
                if let Some(v) = middle {
                    let f = eig.unwrap();
                    assert_eq!(f.eigenvalues()[1], sign * v);
                    assert!(orthogonality_defect(f.eigenvectors()).unwrap() < 1e-13);
                    assert!(
                        reconstruction_error(
                            a.as_ref(),
                            f.eigenvectors(),
                            f.eigenvalues(),
                            f.eigenvectors()
                        )
                        .unwrap()
                            < 1e-13
                    );
                    psd.unwrap();
                    same_bits(projection.as_ref(), projection.as_ref().transpose());
                } else {
                    assert!(matches!(eig, Err(Error::NumericalInstability { .. })));
                    assert!(matches!(psd, Err(Error::NumericalInstability { .. })));
                }
                if layout == 0 {
                    a = a.to_row_major();
                }
            }
            a[(0, 0)] = 0.;
            let f = SymEig::factor(a.as_ref()).unwrap();
            assert_eq!(f.eigenvalues()[1].to_bits(), 0);
        }
    }
}

#[test]
fn a_long_chain_can_underflow_despite_moderate_entries() {
    // The leading 12x12 block has determinant +1. The full determinant
    // is sign*b^12, and the product of the 12 large roots differs
    // from 1 by O(b^2). For b=2^-90 the magnitude
    // 2^-1080 is too small. For b=2^-89 the result rounds to 2^-1068.
    for sign in [1., -1.] {
        let mut out = SymEigBuffer::default();
        let mut ws = Workspace::new();
        for power in [-90, -89] {
            let b = 2_f64.powi(power);
            let a = Mat::from_fn(13, 13, |i, j| match i.abs_diff(j) {
                0 if i == 0 => sign,
                1 if i.min(j) % 2 == 0 => 1.,
                1 => b,
                _ => 0.,
            });
            let f = SymEig::factor_into(a.as_ref(), Par::Seq, &mut out, &mut ws);
            if power == -90 {
                assert!(matches!(f, Err(Error::NumericalInstability { .. })));
            } else {
                assert_eq!(f.unwrap().eigenvalues()[6], sign * f64::from_bits(64));
            }
        }
    }
}

#[test]
fn tridiagonal_overflow_requires_checking_the_entire_chain() {
    // The nontrivial block has roots sign*MAX and sign*MAX ± sqrt(2)*b.
    // Its outer root can overflow even if every 2x2 principal submatrix fits.
    let h = 2_f64.powi(968);
    for n in [3, 128, 129] {
        let mut ws = Workspace::new();
        let mut out = SymEigBuffer::default();
        for sign in [1., -1.] {
            for b in [3. * h, h] {
                let mut a = Mat::zeros(n, n);
                for i in 0..3 {
                    a[(i, i)] = sign * f64::MAX;
                    if i > 0 {
                        a[(i - 1, i)] = b;
                        a[(i, i - 1)] = b;
                    }
                }
                let f = SymEig::factor_into(a.as_ref(), Par::Threads(4), &mut out, &mut ws);
                if b == h {
                    let f = f.unwrap();
                    let roots = f.eigenvalues();
                    assert_eq!(roots.iter().filter(|&&v| v == sign * f64::MAX).count(), 3);
                    assert_eq!(roots.iter().filter(|&&v| v.to_bits() == 0).count(), n - 3);
                } else {
                    assert!(matches!(f, Err(Error::NumericalInstability { .. })));
                }
                if sign < 0. {
                    let r = SymEig::nearest_psd_in_place(a.as_mut(), 0., &mut ws);
                    if b == h {
                        r.unwrap();
                        assert_eq!(a, Mat::zeros(n, n));
                    } else {
                        assert!(matches!(r, Err(Error::NumericalInstability { .. })));
                    }
                }
            }
        }
    }
}

#[test]
fn finite_input_and_overflow_in_the_reduction_have_distinct_errors() {
    for n in [3, 37, 129] {
        let mut a = Mat::identity(n, n);
        a[(0, 0)] = f64::from_bits(1);
        for i in [1, 2] {
            a[(i, 0)] = f64::MAX;
            a[(0, i)] = f64::MAX;
        }
        assert!(matches!(
            SymEig::factor(a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        let mut projection = a.clone();
        assert!(matches!(
            SymEig::nearest_psd_in_place(projection.as_mut(), 0., &mut Workspace::new()),
            Err(Error::NumericalInstability { .. })
        ));
        a[(0, 0)] = f64::NAN;
        assert!(
            matches!(SymEig::factor(a.as_ref()),Err(Error::NonFiniteInput{name,index:0}) if name=="a")
        );
    }
}

// Each small root here is independently known. A small normwise
// reconstruction residual alone would also pass with that root set to zero.
#[test]
fn triangular_svd_rounds_on_both_sides_of_a_subnormal_midpoint() {
    let mut dst = ThinSvdBuffer::default();
    let mut ws = Workspace::new();
    let mut padded = Mat::from_fn_row_major(5, 6, |_, _| f64::NAN);
    let mu = f64::from_bits(1);
    for t in [
        0.,
        mu,
        3. * mu,
        11. * mu,
        f64::MIN_POSITIVE.next_up(),
        (2. * f64::MIN_POSITIVE).next_up(),
    ] {
        for sign in [-1., 1.] {
            for b in [-1., 0., 1.] {
                // At x=t/2, the sign of det(A^T A - x² I) is
                // sign(b * sign) for b != 0 and negative for b == 0.
                // The other two roots are well above the midpoint.
                let ticks = (t / mu) as u64;
                let units = ticks / 2 + u64::from(ticks % 2 == 1 && sign * b > 0.);
                for (i, row) in [[1., 0., 0.], [1., t * sign, 0.], [b, 1., 1.]]
                    .iter()
                    .enumerate()
                {
                    for (j, &x) in row.iter().enumerate() {
                        padded[(i + 1, j + 2)] = x;
                    }
                }
                let a = padded.as_ref().submatrix(1, 2, 3, 3).unwrap();
                for input in [a, a.transpose()] {
                    let result = ThinSvd::factor_thin_into(input, Par::Seq, &mut dst, &mut ws);
                    if units == 0 && t != 0. {
                        assert!(matches!(result, Err(Error::NumericalInstability { .. })));
                        continue;
                    }
                    let f = result.unwrap();
                    assert_eq!(f.singular_values()[2].to_bits(), units);
                    assert_eq!(f.rank(Some(0.)).unwrap(), 2 + usize::from(t != 0.));
                    assert_eq!(f.rank(None).unwrap(), 2);
                    if t != 0. {
                        assert!(sign * f.u()[(1, 2)] * f.v()[(1, 2)] > 0.);
                    }
                    assert!(orthogonality_defect(f.u()).unwrap() < 1e-13);
                    assert!(orthogonality_defect(f.v()).unwrap() < 1e-13);
                    assert!(
                        reconstruction_error(input, f.u(), f.singular_values(), f.v()).unwrap()
                            < 1e-13
                    );
                }
            }
        }
    }
}

#[test]
fn triangular_svd_preserves_inverse_orientation_and_small_products() {
    let mut a = Mat::identity(3, 3);
    a[(1, 0)] = 1.;
    a[(2, 0)] = 1.;
    a[(2, 1)] = 1.;
    let mut dst = ThinSvdBuffer::default();
    let mut ws = Workspace::new();
    for sign in [-1., 1.] {
        for t in [1e-40, 1e-150, 1e-290] {
            a[(1, 1)] = sign * t;
            for paired in [false, true] {
                a[(0, 0)] = if paired { t } else { 1. };
                for input in [a.as_ref(), a.as_ref().transpose()] {
                    let result = ThinSvd::factor_thin_into(input, Par::Seq, &mut dst, &mut ws);
                    // The product of the two large roots approaches sqrt(2)
                    // for paired pivots and 2 for a single small pivot.
                    let target = if paired {
                        t * t / std::f64::consts::SQRT_2
                    } else {
                        t * 0.5
                    };
                    if target == 0. {
                        assert!(matches!(result, Err(Error::NumericalInstability { .. })));
                        continue;
                    }
                    let f = result.unwrap();
                    assert!((f.singular_values()[2] / target - 1.).abs() < 1e-13);
                    assert!(orthogonality_defect(f.u()).unwrap() < 1e-13);
                    assert!(orthogonality_defect(f.v()).unwrap() < 1e-13);
                    assert!(
                        reconstruction_error(input, f.u(), f.singular_values(), f.v()).unwrap()
                            < 1e-13
                    );
                    let inverse = f.pinv(Some(0.)).unwrap();
                    if paired {
                        let entry = if input[(1, 0)] == 0. {
                            inverse[(0, 1)]
                        } else {
                            inverse[(1, 0)]
                        };
                        assert!((entry * t * (sign * t) + 1.).abs() < 1e-12);
                    } else {
                        assert!((inverse[(1, 1)] * (sign * t) - 1.).abs() < 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn triangular_svd_keeps_an_accurate_root_beside_an_unreliable_neighbor() {
    let mut a = Mat::identity(4, 4);
    a[(1, 0)] = 1.;
    a[(1, 1)] = 1e-13;
    a[(2, 0)] = 1.;
    a[(2, 1)] = 1.;
    a[(3, 0)] = 1e-40;
    a[(3, 3)] = 1e-20;
    // Removing the lone coupling leaves a block diagonal matrix.
    // Its removal changes the last root by at most 1e-40.
    for input in [a.as_ref(), a.as_ref().transpose()] {
        let f = ThinSvd::factor_thin(input).unwrap();
        assert!((f.singular_values()[3] / 1e-20 - 1.).abs() < 1e-13);
    }

    let mut b = Mat::identity(5, 5);
    b[(1, 0)] = 1.;
    b[(1, 1)] = 1e-12;
    b[(2, 0)] = 1.;
    b[(2, 1)] = 1.;
    b[(3, 0)] = 1e-100;
    b[(4, 3)] = 16.;
    // The last root is within a fraction of a tick of |t| / sqrt(257).
    // Compare squared integers to avoid rounding sqrt(257) first.
    for t in [3.567064716592362e-307, 1.60312195418814e-299] {
        b[(4, 4)] = t;
        for input in [b.as_ref(), b.as_ref().transpose()] {
            let f = ThinSvd::factor_thin(input).unwrap();
            let root = f.singular_values()[4];
            if t < 32. * f64::MIN_POSITIVE {
                let ticks = (t / f64::from_bits(1)) as u128;
                let q = (ticks * ticks / 257).isqrt();
                let up = 4 * ticks * ticks > 257 * (2 * q + 1).pow(2);
                assert_eq!(u128::from(root.to_bits()), q + u128::from(up));
            } else {
                assert!((root / 1e-300 - 1.).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn triangular_svd_separates_two_small_roots_from_exact_null_modes() {
    let mu = f64::from_bits(1);
    let n = 2_f64.powi(44);
    // In subnormal units the two small roots approach 3/sqrt(5)
    // and sqrt(5). At 2.5 the Gram determinant is positive because
    // both roots lie below the test point.
    let tick_pair = [[3., 0., 0.], [2. * n, n, 0.], [4. * n, 2. * n, 5.]];
    for (a, expected) in [
        (tick_pair.map(|row| row.map(|x| x * mu)), [2. * mu, mu]),
        ([[mu, 0., 0.], [1., 1., 0.], [1., 1., mu]], [mu, mu]),
        // Outside the short outer-product range. Every minor is zero.
        (
            [[0., 0., 0.], [1., 1., 0.], [1., 1., 0.]].map(|row| row.map(|x| x * 2_f64.powi(200))),
            [0., 0.],
        ),
    ] {
        let a = Mat::from_fn(3, 3, |i, j| a[i][j]);
        for input in [a.as_ref(), a.as_ref().transpose()] {
            let f = ThinSvd::factor_thin(input).unwrap();
            assert_eq!(&f.singular_values()[1..], &expected);
            assert!(orthogonality_defect(f.u()).unwrap() < 1e-13);
            assert!(orthogonality_defect(f.v()).unwrap() < 1e-13);
            assert!(
                reconstruction_error(input, f.u(), f.singular_values(), f.v()).unwrap() < 1e-13
            );
        }
    }
}

#[test]
fn triangular_svd_preserves_coupled_small_pivots_across_a_permutation() {
    let mut a = Mat::identity(4, 4);
    a[(0, 3)] = 1.;
    a[(2, 3)] = 1.;
    for (d, t) in [
        (1e-14, 1e-16),
        (1e-13, -1e-14),
        (2. * f64::MIN_POSITIVE, f64::from_bits(1)),
    ] {
        a[(0, 0)] = d;
        a[(2, 2)] = t;
        // Project the two small columns away from (1,1,1). The scaling
        // error in their two singular values is O(d²) in relative terms.
        let r = (t / d).powi(2);
        let scale = ((1. + r + (1. - r + r * r).sqrt()) / 3.).sqrt();
        for input in [a.as_ref(), a.as_ref().transpose()] {
            let f = ThinSvd::factor_thin(input).unwrap();
            let s = f.singular_values();
            assert!((s[2] / (d * scale) - 1.).abs() < 1e-13);
            assert!((s[3] / (t.abs() / (3_f64.sqrt() * scale)) - 1.).abs() < 1e-13);
            assert_eq!(f.rank(Some(0.)).unwrap(), 4);
            assert!(orthogonality_defect(f.u()).unwrap() < 1e-13);
            assert!(orthogonality_defect(f.v()).unwrap() < 1e-13);
        }
    }
    // A longer bidiagonal component shares the permutation with a
    // three-row block. Its two small directions must both survive.
    let mut a = Mat::identity(7, 7);
    a[(0, 0)] = 1e-14;
    a[(3, 3)] = 1e-20;
    a[(3, 0)] = 1e-16;
    a[(4, 3)] = 2.;
    a[(5, 4)] = 2.;
    a[(2, 1)] = 1.;
    a[(6, 1)] = 1.;
    for input in [a.as_ref(), a.as_ref().transpose()] {
        let f = ThinSvd::factor_thin(input).unwrap();
        let s = f.singular_values();
        assert_eq!(f.rank(Some(0.)).unwrap(), 7);
        assert!((s.iter().product::<f64>() / 1e-34 - 1.).abs() < 1e-13);
        assert!(reconstruction_error(input, f.u(), s, f.v()).unwrap() < 1e-13);
    }
}

#[test]
fn signed_terminal_pair_retains_a_small_rotation_across_scales() {
    let mut a = Mat::identity(3, 3);
    a[(1, 1)] = -0.005882110843711942;
    a[(2, 2)] = 0.028069092723772116;
    for e in -20..=20 {
        a[(1, 2)] = 4.43566884611446e-12 * 2_f64.powi(e);
        for input in [a.as_ref(), a.as_ref().transpose()] {
            let f = ThinSvd::factor_thin(input).unwrap();
            assert!(
                reconstruction_error(input, f.u(), f.singular_values(), f.v()).unwrap() < 1e-13
            );
        }
    }
}

#[test]
fn long_bidiagonal_qr_sweeps_preserve_both_clustered_bases() {
    let mut dst = ThinSvdBuffer::default();
    let mut ws = Workspace::new();
    for (n, noise) in [
        (64, 2_f64.powi(-40)),
        (96, 2_f64.powi(-53)),
        (127, 2_f64.powi(-53)),
    ] {
        let a = Mat::from_fn_row_major(n, n, |i, j| {
            let t = ((i * 41 + j * 61 + i * j * 7) % 257) as f64 - 128.;
            f64::from(i == j) + t * noise
        });
        for input in [a.as_ref(), a.as_ref().transpose()] {
            let svd = ThinSvd::factor_thin_into(input, Par::Seq, &mut dst, &mut ws).unwrap();
            assert!(orthogonality_defect(svd.u()).unwrap() < 1e-13);
            assert!(orthogonality_defect(svd.v()).unwrap() < 1e-13);
            let error = reconstruction_error(input, svd.u(), svd.singular_values(), svd.v());
            assert!(error.unwrap() < 1e-13);
            let parallel = ThinSvd::factor_thin_with_par(input, Par::Threads(4)).unwrap();
            assert_eq!(svd.singular_values(), parallel.singular_values());
            same_bits(svd.u(), parallel.u());
            same_bits(svd.v(), parallel.v());
        }
    }
}

#[test]
fn wide_spectrum_with_repeated_and_zero_modes() {
    // Pair the diagonal entries in a non-monotone order. Every power of
    // two is representable, even when the largest/smallest ratio overflows.
    let scales: Vec<_> = (0..65)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                2.0_f64.powi(30 * i - 990)
            }
        })
        .collect();
    let a = Mat::from_fn(
        130,
        130,
        |i, j| if i == j { scales[(i * 17) % 65] } else { 0.0 },
    );
    let eig = SymEig::factor(a.as_ref()).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    for i in 0..130 {
        assert_eq!(eig.eigenvalues()[i], scales[i / 2]);
        assert_eq!(svd.singular_values()[129 - i], scales[i / 2]);
    }
    assert!(orthogonality_defect(eig.eigenvectors()).unwrap() < 1e-12);
    assert!(orthogonality_defect(svd.u()).unwrap() < 1e-12);
    assert!(orthogonality_defect(svd.v()).unwrap() < 1e-12);
}

#[test]
fn interleaved_poles_restore_the_original_basis_across_thread_counts() {
    // A uniform chain has a closed-form spectrum. Its two odd/even-sized
    // children interleave at the merge, so sorting the roots alone is insufficient.
    // A dense Householder similarity preserves that spectrum and makes
    // the back-transformation nontrivial. 257 leaves a partial WY block
    // and uneven column slabs just above the parallel dispatch threshold.
    let n = 257;
    let row_sum = |i: usize| if i == 0 || i == n - 1 { 4.0 } else { 5.0 };
    let h = 2.0 / n as f64;
    let chain = Mat::from_fn(n, n, |i, j| {
        let entry = match i.abs_diff(j) {
            0 => 3.0,
            1 => 1.0,
            _ => 0.0,
        };
        entry - h * (row_sum(i) + row_sum(j)) + h * h * (5 * n - 2) as f64
    });
    let eig = SymEig::factor_with_par(chain.as_ref(), Par::Seq).unwrap();
    let other = SymEig::factor_with_par(chain.as_ref(), Par::Threads(4)).unwrap();
    for (i, &x) in eig.eigenvalues().iter().enumerate() {
        let angle = std::f64::consts::PI * (i + 1) as f64 / (n + 1) as f64;
        assert!((x - (3.0 - 2.0 * angle.cos())).abs() < 1e-12);
        assert_eq!(x.to_bits(), other.eigenvalues()[i].to_bits());
    }
    let q = eig.eigenvectors();
    same_bits(q, other.eigenvectors());
    assert!(orthogonality_defect(q).unwrap() < 1e-12);
    assert!(reconstruction_error(chain.as_ref(), q, eig.eigenvalues(), q).unwrap() < 1e-12);

    // The extra rows must participate in the left reflectors. Transposition
    // places the same requirement on the right basis of a wide matrix.
    let tall = Mat::from_fn(n + 21, n, |i, j| {
        ((i * 239 + j * 31 + i * j * 13 + 7) as f64).sin()
    });
    for a in [tall.as_ref(), tall.as_ref().transpose()] {
        let svd = ThinSvd::factor_thin_with_par(a, Par::Seq).unwrap();
        let other = ThinSvd::factor_thin_with_par(a, Par::Threads(4)).unwrap();
        for (&x, &y) in svd.singular_values().iter().zip(other.singular_values()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        same_bits(svd.u(), other.u());
        same_bits(svd.v(), other.v());
        assert!(orthogonality_defect(svd.u()).unwrap() < 1e-12);
        assert!(orthogonality_defect(svd.v()).unwrap() < 1e-12);
        assert!(reconstruction_error(a, svd.u(), svd.singular_values(), svd.v()).unwrap() < 1e-12);
    }
}

#[test]
fn extreme_diagonals_and_rhs_retain_independent_significands() {
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    let eye = ThinSvd::factor_thin(Mat::identity(2, 2).as_ref()).unwrap();
    let mut backing = [f64::NAN; 14];
    let columns = [
        [max, tiny],
        [1e308, 1e-308],
        [tiny, -max],
        [-1e-300, max],
        [0., 0.],
    ];
    for (j, &[a, b]) in columns.iter().enumerate() {
        backing[j * 3] = a;
        backing[j * 3 + 1] = b;
    }
    let rhs = MatRef::from_strided_slice(&backing, 2, columns.len(), 1, 3).unwrap();
    same_bits(eye.solve_ls_mat(rhs, None).unwrap().as_ref(), rhs);
    let mut ws = linearspan_core::Workspace::new();
    let mut output = Mat::from_fn_row_major(2, columns.len() + 2, |_, _| f64::NAN);
    eye.solve_ls_mat_into(
        rhs,
        None,
        output.as_mut().subcols_mut(1, columns.len()).unwrap(),
        Par::Threads(4),
        &mut ws,
    )
    .unwrap();
    same_bits(output.as_ref().subcols(1, columns.len()).unwrap(), rhs);
    assert!(output[(0, 0)].is_nan() && output[(1, columns.len() + 1)].is_nan());

    for lo in [
        tiny,
        f64::from_bits(31),
        1e-308,
        f64::MIN_POSITIVE,
        1.53e-300,
    ] {
        for hi in [1.12e300, 1e308, max] {
            let a = Mat::from_row_major_slice(&[lo, 0., 0., hi], 2, 2).unwrap();
            let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
            let eig = SymEig::factor(a.as_ref()).unwrap();
            assert_eq!(svd.singular_values(), &[hi, lo]);
            assert_eq!(eig.eigenvalues(), &[lo, hi]);
            let b = Col::from_slice(&[lo, -hi]);
            let solution = svd.solve_ls(b.as_ref(), Some(0.)).unwrap();
            assert_eq!(solution.as_slice(), &[1., -1.]);
            assert_eq!(
                svd.solve_ls(b.as_ref(), None).unwrap().as_slice(),
                &[0., -1.]
            );
            if lo.recip().is_finite() {
                let pinv = svd.pinv(Some(0.)).unwrap();
                let x = svd
                    .solve_ls(Col::from_slice(&[1., 1.]).as_ref(), Some(0.))
                    .unwrap();
                for (i, d) in [lo, hi].into_iter().enumerate() {
                    let reference = d.recip().to_bits();
                    assert!(pinv[(i, i)].to_bits().abs_diff(reference) <= 1);
                    assert!(x[i].to_bits().abs_diff(reference) <= 1);
                    assert_eq!(pinv[(i, 1 - i)], 0.);
                }
            } else {
                assert!(matches!(
                    svd.pinv(Some(0.)),
                    Err(Error::NumericalInstability { .. })
                ));
            }
        }
    }
}

#[test]
fn extreme_null_projection_and_unrepresentable_components_are_distinct() {
    let tiny = f64::from_bits(1);
    let svd = ThinSvd::factor_thin(Mat::from_fn(2, 2, |_, _| 4e307).as_ref()).unwrap();
    let zero = svd
        .solve_ls(Col::from_slice(&[1e-100, -1e-100]).as_ref(), None)
        .unwrap();
    assert_eq!(zero.as_slice(), &[0., 0.]);
    assert!(matches!(
        svd.solve_ls(Col::from_slice(&[1e-100, 1e-100]).as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
    // The only active product is tiny. A huge component in Null(Aᵀ)
    // cannot make that contribution a cancellation of opposite signs.
    let single =
        ThinSvd::factor_thin(Mat::from_row_major_slice(&[2., 0.], 2, 1).unwrap().as_ref()).unwrap();
    assert!(matches!(
        single.solve_ls(Col::from_slice(&[tiny, f64::MAX]).as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
    let diag = ThinSvd::factor_thin(
        Mat::from_row_major_slice(&[1., 0., 0., 2.], 2, 2)
            .unwrap()
            .as_ref(),
    )
    .unwrap();
    assert!(matches!(
        diag.solve_ls(Col::from_slice(&[8., tiny]).as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
}

fn refined(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: Option<f64>, par: Par) -> Result<Mat<f64>> {
    let mut out = Mat::from_fn_row_major(a.ncols(), b.ncols(), |_, _| f64::NAN);
    ThinSvd::solve_ls_refined_into(
        a,
        b,
        tol,
        out.as_mut(),
        par,
        &mut ThinSvdBuffer::default(),
        &mut Workspace::new(),
    )?;
    Ok(out)
}

#[test]
fn refined_svd_handles_equilibrated_polynomials_and_separate_rhs_scales() {
    // The first RHS is Wampler1. Change the coefficients, global design
    // scale and each RHS scale independently of the column equilibration.
    let x = Mat::from_fn(21, 6, |i, j| (i as f64).powi(j as i32));
    let qr = ColPivQr::factor_equilibrated(x.as_ref()).unwrap();
    let exps = qr.col_scale_exponents();
    let betas = [[1.0; 6], [0.5, -1.0, -2.0, 3.0, -0.5, 1.0], [0.0; 6]];
    for (a_shift, b_shifts) in [
        (0, [0, -1000, 0]),
        (-970, [-1000, -5, 0]),
        (980, [1000, 5, 0]),
    ] {
        let a = Mat::from_fn_row_major(21, 6, |i, j| {
            scale_by_pow2_exp(x[(i, j)], a_shift - exps[j])
        });
        let b = Mat::from_fn(21, 3, |i, c| {
            let y = (0..6).map(|j| x[(i, j)] * betas[c][j]).sum();
            scale_by_pow2_exp(y, b_shifts[c])
        });
        let fit = refined(a.as_ref(), b.as_ref(), Some(0.0), Par::Seq).unwrap();
        let other = refined(
            a.to_col_major().as_ref(),
            b.to_row_major().as_ref(),
            None,
            Par::Threads(4),
        )
        .unwrap();
        same_bits(fit.as_ref(), other.as_ref());
        for c in 0..b.ncols() {
            for j in 0..6 {
                let value = scale_by_pow2_exp(fit[(j, c)], a_shift - b_shifts[c] - exps[j]);
                assert!(
                    (value - betas[c][j]).abs() < 1e-12,
                    "col {c}, j {j}, got {value}"
                );
            }
        }
    }
}

#[test]
fn refined_svd_corrects_small_singular_modes_with_orthogonal_noise() {
    // Aᵀ[1,-2,1] = 0 exactly, so the least-squares solution is (3,-1).
    // For d=2^-32 the condition number is about 1e10. The last steps can
    // improve coefficients while both squared residuals round to 6.
    let z = [-1.0, 0.0, 1.0];
    for e in [-16, -24, -32] {
        let d = scale_by_pow2_exp(1.0, e);
        let a = Mat::from_fn(3, 2, |i, j| if j == 0 { 1.0 } else { 1.0 + d * z[i] });
        let b = Mat::from_fn(3, 1, |i, _| 2.0 - d * z[i] + [1.0, -2.0, 1.0][i]);
        let fit = refined(a.as_ref(), b.as_ref(), None, Par::Seq).unwrap();
        assert!((fit[(0, 0)] - 3.0).abs() < 1e-11);
        assert!((fit[(1, 0)] + 1.0).abs() < 1e-11);
    }
}

#[test]
fn refined_svd_preserves_wide_truncated_and_range_sensitive_solutions() {
    let check = |a: Mat<f64>, b: Mat<f64>, tol| {
        let factor = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
        let base = factor.solve_ls_mat(b.as_ref(), tol).unwrap();
        let fit = refined(a.as_ref(), b.as_ref(), tol, Par::Seq).unwrap();
        same_bits(base.as_ref(), fit.as_ref());
    };
    let a = Mat::from_row_major_slice(&[1., 2., 3., 1., 3., 5.], 3, 2).unwrap();
    let b = Mat::from_fn(3, 1, |i, _| (i + 1) as f64);
    check(a.clone(), b.clone(), Some(0.5));
    check(
        Mat::from_fn(2, 3, |i, j| a[(j, i)]),
        Mat::identity(2, 2),
        None,
    );
    check(Mat::from_fn(3, 2, |i, _| i as f64), b.clone(), None);
    check(Mat::zeros(3, 2), b, None);
    // A zero tolerance retains this near-null mode. Default rank deficiency
    // still disallows refinement, and the requested tolerance must survive.
    let tiny = scale_by_pow2_exp(1.0, -70);
    check(
        Mat::from_row_major_slice(&[1., 0., 0., tiny], 2, 2).unwrap(),
        Mat::identity(2, 2),
        Some(0.0),
    );
    let mixed = Mat::from_row_major_slice(&[1e300, f64::from_bits(1)], 2, 1).unwrap();
    check(Mat::identity(2, 2), mixed, None);
    check(Mat::identity(2, 2), Mat::zeros(2, 0), None);
}

#[test]
fn refined_svd_propagates_input_and_ordinary_solve_errors() {
    let a = Mat::identity(2, 2);
    let b = Mat::identity(2, 1);
    let bad = Mat::from_fn(2, 1, |_, _| f64::NAN);
    for (design, rhs, tol) in [
        (&a, &bad, None),
        (&bad, &b, None),
        (&a, &b, Some(f64::INFINITY)),
    ] {
        assert!(matches!(
            refined(design.as_ref(), rhs.as_ref(), tol, Par::Seq),
            Err(Error::NonFiniteInput { .. })
        ));
    }
    assert!(matches!(
        refined(a.as_ref(), b.as_ref(), Some(-1.0), Par::Seq),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        refined(a.as_ref(), Mat::zeros(3, 1).as_ref(), None, Par::Seq),
        Err(Error::DimensionMismatch { .. })
    ));
    for (m, n) in [(1, 1), (2, 2)] {
        let mut out = Mat::zeros(m, n);
        assert!(matches!(
            ThinSvd::solve_ls_refined_into(
                a.as_ref(),
                b.as_ref(),
                None,
                out.as_mut(),
                Par::Seq,
                &mut ThinSvdBuffer::default(),
                &mut Workspace::new(),
            ),
            Err(Error::DimensionMismatch { .. })
        ));
    }
    for (v, w) in [(1e300, 1e-300), (1e-300, 1e300)] {
        let a = Mat::from_fn(1, 1, |_, _| v);
        let b = Mat::from_fn(1, 1, |_, _| w);
        assert!(matches!(
            refined(a.as_ref(), b.as_ref(), None, Par::Seq),
            Err(Error::NumericalInstability { .. })
        ));
    }
}

#[test]
fn projections_keep_representable_solutions_after_intermediate_underflow() {
    let p = |e| scale_by_pow2_exp(1., e);
    // With an 830-bit RHS spread, even a normal scaled input may
    // underflow after multiplication by a tiny entry of U.
    let a = Mat::from_col_major_slice(&[p(-215), p(-915), 0.], 3, 1).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    let rhs = Col::from_slice(&[0., p(-415), p(415)]);
    let x = svd.solve_ls(rhs.as_ref(), None).unwrap();
    assert_eq!(x.as_slice(), &[p(-900)]);

    let a = Mat::from_col_major_slice(&[p(-200), p(-800), 0.], 3, 1).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    let rhs = Col::from_slice(&[0., p(-600), p(600)]);
    let x = svd.solve_ls(rhs.as_ref(), None).unwrap();
    assert_eq!(x.as_slice(), &[p(-1000)]);
    let a = Mat::from_row_major_slice(&[p(-200), 0., 0., 0., p(-200), p(-800)], 2, 3).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    let rhs = Col::from_slice(&[p(600), p(-600)]);
    let x = svd.solve_ls(rhs.as_ref(), None).unwrap();
    assert_eq!(x.as_slice(), &[p(800), p(-400), p(-1000)]);
}

#[test]
fn small_panel_terms_may_round_to_zero_before_the_diagonal_update() {
    let t = scale_by_pow2_exp(1., -600);
    let a = Mat::from_fn(65, 2, |i, j| match (i, j) {
        (0, _) | (1, 1) => 1.,
        (2, _) => t,
        _ => 0.,
    });
    assert_eq!(ColPivQr::factor(a.as_ref()).unwrap().rank(), 2);
    let a = Mat::from_fn(65, 2, |i, j| {
        if i == j {
            1.
        } else if i == 2 {
            scale_by_pow2_exp(1., -800)
        } else {
            0.
        }
    });
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    assert_eq!(svd.singular_values(), &[1., 1.]);
    let mut a = Mat::from_fn(4, 3, |i, j| {
        if i == j {
            1.
        } else if i == 2 && j == 0 {
            t
        } else {
            0.
        }
    });
    let view = a.as_mut().submatrix_mut(0, 0, 3, 3).unwrap();
    linearspan_dense::Cholesky::factor_in_place(view, Par::Seq, &mut Workspace::new()).unwrap();
    assert_eq!(a[(2, 2)], 1.);
    assert_eq!(a[(2, 0)], t);
}

#[test]
fn projection_preserves_small_terms_on_both_sides_of_cancellation() {
    let a = Mat::from_col_major_slice(&[1., 1., 1., 0., 1.], 5, 1).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    for exp in [60, 600, 1000] {
        let large = scale_by_pow2_exp(1., exp);
        let rhs = Mat::from_fn(5, 2, |i, j| [large, 1., -large, 0., j as f64][i]);
        let x = svd.solve_ls_mat(rhs.as_ref(), None).unwrap();
        assert_eq!(x.as_ref().as_storage_slice(), &[0.25, 0.5]);
    }
}

#[test]
fn exact_cancellation_does_not_hide_a_surviving_tiny_projection() {
    let svd = ThinSvd::factor_thin(Mat::from_fn(4, 1, |_, _| 2.).as_ref()).unwrap();
    let rhs = Col::from_slice(&[1., -1., f64::from_bits(1), 0.]);
    assert!(matches!(
        svd.solve_ls(rhs.as_ref(), None),
        Err(Error::NumericalInstability { .. })
    ));
}

#[test]
fn symeig_1t_vs_4t_auto_and_row_major_preserve_zero_ulp_parity_and_canonical_nan_offsets() {
    // Cover even, odd, prime-adjacent, and threshold-crossing orders across D&C 4-way fork
    // and parallel SYMV boundaries (`N = 256, 383, 512` plus `255, 257`).
    for &n in &[255_usize, 256, 257, 383, 512] {
        let mut a_cm = Mat::from_fn(n, n, |i, j| {
            // Deliberately asymmetric input so `(A + A^T) / 2` averaging is exercised in both layouts.
            let base = (((i * 131 + j * 59 + i * j * 17 + 7) % 1009) as f64 - 504.0) / 256.0;
            if i == j {
                base + ((i % 11) as f64 - 5.0) * 0.375
            } else {
                base
            }
        });
        // Include asymmetric signed zeros (`a[(8, 6)] = -0.0`, `a[(6, 8)] = +0.0`) to verify
        // `symmetric_avg(a[(i, j)], a[(j, i)])` preserves identical sign bits across layouts.
        a_cm[(8, 6)] = -0.0;
        a_cm[(6, 8)] = 0.0;

        let a_rm = a_cm.to_row_major();
        let seq_cm = SymEig::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();

        let a_sym = Mat::from_fn(n, n, |i, j| 0.5 * (a_cm[(i, j)] + a_cm[(j, i)]));
        assert!(orthogonality_defect(seq_cm.eigenvectors()).unwrap() < 1e-12);
        assert!(
            reconstruction_error(
                a_sym.as_ref(),
                seq_cm.eigenvectors(),
                seq_cm.eigenvalues(),
                seq_cm.eigenvectors(),
            )
            .unwrap()
                < 1e-12
        );

        let mut buf = SymEigBuffer::new();
        let mut ws = Workspace::new();
        SymEig::factor_into(
            Mat::zeros(n, n).as_ref(),
            Par::Threads(4),
            &mut buf,
            &mut ws,
        )
        .unwrap();
        let warmed_cap_4t = ws.capacity_bytes();

        let mut buf_auto = SymEigBuffer::new();
        let mut ws_auto = Workspace::new();
        SymEig::factor_into(
            Mat::zeros(n, n).as_ref(),
            Par::Auto,
            &mut buf_auto,
            &mut ws_auto,
        )
        .unwrap();
        let warmed_cap_auto = ws_auto.capacity_bytes();

        for (layout_label, view) in [("col-major", a_cm.as_ref()), ("row-major", a_rm.as_ref())] {
            let auto_owned = SymEig::factor(view).unwrap();
            for (k, (&got, &want)) in auto_owned
                .eigenvalues()
                .iter()
                .zip(seq_cm.eigenvalues())
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "n={n} {layout_label} factor(Auto) eigenvalue[{k}] mismatch"
                );
            }
            same_bits(auto_owned.eigenvectors(), seq_cm.eigenvectors());

            ws_auto.reset();
            let reused_auto =
                SymEig::factor_into(view, Par::Auto, &mut buf_auto, &mut ws_auto).unwrap();
            assert_eq!(
                ws_auto.capacity_bytes(),
                warmed_cap_auto,
                "n={n} {layout_label} Auto grew warmed Workspace"
            );
            for (&got, &want) in reused_auto.eigenvalues().iter().zip(seq_cm.eigenvalues()) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
            same_bits(reused_auto.eigenvectors(), seq_cm.eigenvectors());

            for par in [Par::Seq, Par::Threads(2), Par::Threads(3), Par::Threads(4)] {
                let par_owned = SymEig::factor_with_par(view, par).unwrap();
                for (k, (&got, &want)) in par_owned
                    .eigenvalues()
                    .iter()
                    .zip(seq_cm.eigenvalues())
                    .enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "n={n} {layout_label} {par:?} eigenvalue[{k}] mismatch"
                    );
                }
                same_bits(par_owned.eigenvectors(), seq_cm.eigenvectors());

                ws.reset();
                let reused = SymEig::factor_into(view, par, &mut buf, &mut ws).unwrap();
                assert_eq!(
                    ws.capacity_bytes(),
                    warmed_cap_4t,
                    "n={n} {layout_label} {par:?} grew warmed Workspace"
                );
                for (&got, &want) in reused.eigenvalues().iter().zip(seq_cm.eigenvalues()) {
                    assert_eq!(got.to_bits(), want.to_bits());
                }
                same_bits(reused.eigenvectors(), seq_cm.eigenvectors());
            }
        }
    }

    // Strided RowMajor and ColMajor subviews surrounded by NaN padding + canonical error offsets.
    let n = 263_usize;
    let pad = 5_usize;
    let mut padded_rm = Mat::from_fn_row_major(n + pad, n + pad, |_, _| f64::NAN);
    let mut padded_cm = Mat::from_fn(n + pad, n + pad, |_, _| f64::NAN);
    for i in 0..n {
        for j in 0..n {
            let v = (((i * 73 + j * 41 + 11) % 509) as f64 - 254.0) / 128.0;
            padded_rm[(i + 2, j + 3)] = v;
            padded_cm[(i + 2, j + 3)] = v;
        }
    }
    let sub_rm = padded_rm.as_ref().submatrix(2, 3, n, n).unwrap();
    let sub_cm = padded_cm.as_ref().submatrix(2, 3, n, n).unwrap();
    let eig_sub_cm = SymEig::factor_with_par(sub_cm, Par::Seq).unwrap();
    let eig_sub_rm = SymEig::factor_with_par(sub_rm, Par::Threads(4)).unwrap();
    for (&got, &want) in eig_sub_rm
        .eigenvalues()
        .iter()
        .zip(eig_sub_cm.eigenvalues())
    {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    same_bits(eig_sub_rm.eigenvectors(), eig_sub_cm.eigenvectors());

    // Place two non-finite values in different row strips: `(row = 240, col = 10)` comes BEFORE
    // `(row = 5, col = 200)` in canonical column-major order (`10 * n + 240 < 200 * n + 5`),
    // even though `row = 5` is scanned by worker 0 in row-strip order!
    padded_rm[(2 + 5, 3 + 200)] = f64::NAN;
    padded_rm[(2 + 240, 3 + 10)] = f64::NEG_INFINITY;
    let bad_rm = padded_rm.as_ref().submatrix(2, 3, n, n).unwrap();
    for par in [Par::Seq, Par::Auto, Par::Threads(4)] {
        assert_eq!(
            SymEig::factor_with_par(bad_rm, par).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 10 * n + 240,
            }
        );
    }
}

#[test]
fn indefinite_dc_tiny_split_diagonal_and_nearest_psd_256_preserve_accuracy_symmetry_and_workspace()
{
    // 1. Indefinite tridiagonal matrix with tiny split diagonal `d[n1 - 1] = 1e-40` alongside
    //    `O(1)` coupling `e[n1 - 1] = 1.0`: regression guard against Dongarra-Sorensen `theta`
    //    blowing up `|beta| / theta = 1e20` and destroying 53-bit eigenvalue accuracy.
    for &n in &[128_usize, 256] {
        let n1 = n / 2;
        let a_trid = Mat::from_fn(n, n, |i, j| match i.abs_diff(j) {
            0 if i == n1 - 1 => 1.0e-40,
            0 => (((i * 29 + 7) % 19) as f64 - 9.0) * 0.25,
            1 => 1.0,
            _ => 0.0,
        });
        for par in [Par::Seq, Par::Threads(4)] {
            let eig = SymEig::factor_with_par(a_trid.as_ref(), par).unwrap();
            assert!(orthogonality_defect(eig.eigenvectors()).unwrap() < 1e-12);
            assert!(
                reconstruction_error(
                    a_trid.as_ref(),
                    eig.eigenvectors(),
                    eig.eigenvalues(),
                    eig.eigenvectors(),
                )
                .unwrap()
                    < 1e-12,
                "n={n} {par:?} indefinite tiny-split-diagonal lost reconstruction accuracy"
            );
        }
    }

    // 2. Indefinite `nearest_psd` & `nearest_psd_in_place` at D&C sizes (`N = 128, 255, 256, 257`),
    //    verifying parity with `SymEig::factor` + `project_psd`, bitwise symmetry, RowMajor parity,
    //    and constant warmed Workspace capacity across SPD-fast-path -> indefinite-D&C transitions.
    for &n in &[128_usize, 255, 256, 257] {
        let indef_cm = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            (((lo * 97 + hi * 53 + lo * hi * 13 + 3) % 1021) as f64 - 510.0) / 512.0
        });
        let indef_rm = indef_cm.to_row_major();
        let expected = SymEig::factor_with_par(indef_cm.as_ref(), Par::Seq)
            .unwrap()
            .project_psd(0.0)
            .unwrap();
        let exp_norm = frobenius_norm(expected.as_ref()).unwrap();

        let got_cm = SymEig::nearest_psd(indef_cm.as_ref(), 0.0).unwrap();
        let got_rm = SymEig::nearest_psd(indef_rm.as_ref(), 0.0).unwrap();
        same_bits(got_cm.as_ref(), got_cm.as_ref().transpose());
        same_bits(got_cm.as_ref(), got_rm.as_ref());

        let diff = Mat::from_fn(n, n, |i, j| got_cm[(i, j)] - expected[(i, j)]);
        let rel_err = frobenius_norm(diff.as_ref()).unwrap() / exp_norm;
        assert!(
            rel_err < 1e-12,
            "n={n}: nearest_psd vs project_psd rel_err = {rel_err:e}"
        );

        // Warm Workspace on a strictly diagonally dominant SPD matrix (Gershgorin/Cholesky shortcut),
        // poison Workspace with NaNs, then run indefinite D&C EVD clipping without growing capacity.
        let spd = Mat::from_fn(n, n, |i, j| if i == j { (n as f64) + 4.0 } else { 0.125 });
        let mut ws = Workspace::new();
        let mut work = spd.clone();
        SymEig::nearest_psd_in_place(work.as_mut(), 0.0, &mut ws).unwrap();
        let warmed_cap = ws.capacity_bytes();
        ws.try_alloc::<f64>(warmed_cap / 8)
            .unwrap()
            .0
            .fill(f64::NAN);
        ws.reset();

        work.as_mut().copy_from(indef_cm.as_ref()).unwrap();
        SymEig::nearest_psd_in_place(work.as_mut(), 0.0, &mut ws).unwrap();
        assert_eq!(
            ws.capacity_bytes(),
            warmed_cap,
            "n={n}: nearest_psd_in_place grew Workspace on SPD -> indefinite D&C transition"
        );
        same_bits(work.as_ref(), got_cm.as_ref());

        ws.reset();
        let mut work_rm = indef_rm.clone();
        SymEig::nearest_psd_in_place(work_rm.as_mut(), 0.0, &mut ws).unwrap();
        assert_eq!(ws.capacity_bytes(), warmed_cap);
        same_bits(work_rm.as_ref(), got_cm.as_ref());

        ws.reset();
        let mut work_rel = indef_cm.clone();
        SymEig::nearest_psd_with_rel_floor_in_place(work_rel.as_mut(), 1e-6, 1e-2, &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), warmed_cap);
        same_bits(work_rel.as_ref(), work_rel.as_ref().transpose());
    }

    // 3. >610-decade indefinite spectrum `diag(-1.0, 1e308, f64::from_bits(1))`: verifies the
    //    subnormal positive mode `2^-1074` survives without underflowing in `syrk_lower`.
    let min_sub = f64::from_bits(1);
    let ultra_wide = Mat::from_row_major_slice(
        &[-1.0, 0.0, 0.0, 0.0, 1.0e308, 0.0, 0.0, 0.0, min_sub],
        3,
        3,
    )
    .unwrap();
    let psd_ultra = SymEig::nearest_psd(ultra_wide.as_ref(), 0.0).unwrap();
    same_bits(psd_ultra.as_ref(), psd_ultra.as_ref().transpose());
    assert_eq!(psd_ultra[(0, 0)].to_bits(), 0.0_f64.to_bits());
    assert!(((psd_ultra[(1, 1)] - 1.0e308) / 1.0e308).abs() <= 1e-13);
    assert_eq!(psd_ultra[(2, 2)].to_bits(), min_sub.to_bits());

    let proj_ultra = SymEig::factor(ultra_wide.as_ref())
        .unwrap()
        .project_psd(0.0)
        .unwrap();
    same_bits(proj_ultra.as_ref(), psd_ultra.as_ref());
}

#[test]
fn adversarial_spectra_1t_to_8t_bitwise_parity_and_counting_allocator_zero_alloc_reuse() {
    let n = 131_usize;

    // Build dense orthogonal Householder reflections `H_L`, `H_R` for dense similarity/SVD fixtures.
    let u_vec: Vec<f64> = (0..n).map(|i| ((i * 37 + 5) as f64).sin()).collect();
    let v_vec: Vec<f64> = (0..n).map(|i| ((i * 53 + 11) as f64).cos()).collect();
    let u_nsq: f64 = u_vec.iter().map(|x| x * x).sum();
    let v_nsq: f64 = v_vec.iter().map(|x| x * x).sum();
    let h_l = Mat::from_fn(n, n, |i, j| {
        f64::from(i == j) - 2.0 * u_vec[i] * u_vec[j] / u_nsq
    });
    let h_r = Mat::from_fn(n, n, |i, j| {
        f64::from(i == j) - 2.0 * v_vec[i] * v_vec[j] / v_nsq
    });

    // 1. Clustered `1e-11` symmetric & general matrices.
    let lam_clust: Vec<f64> = (0..n)
        .map(|i| 1.0 + (i / 4) as f64 * 0.25 + (i % 4) as f64 * 1.0e-11)
        .collect();
    let hl_sym = Mat::from_fn(n, n, |i, j| h_l[(i, j)] * lam_clust[j]);
    let sym_clustered = gemm(hl_sym.as_ref(), h_l.as_ref().transpose(), Par::Seq).unwrap();

    let sv_clust: Vec<f64> = (0..n)
        .map(|i| 2.0 - (i / 4) as f64 * 0.01 - (i % 4) as f64 * 1.0e-11)
        .collect();
    let hl_svd = Mat::from_fn(n, n, |i, j| h_l[(i, j)] * sv_clust[j]);
    let svd_clustered = gemm(hl_svd.as_ref(), h_r.as_ref().transpose(), Par::Seq).unwrap();

    // 2. Dense-conjugated Wilkinson matrix.
    let half = (n - 1) as f64 * 0.5;
    let wilk_trid = Mat::from_fn(n, n, |i, j| match i.abs_diff(j) {
        0 => (i as f64 - half).abs(),
        1 => 1.0,
        _ => 0.0,
    });
    let hw = gemm(h_l.as_ref(), wilk_trid.as_ref(), Par::Seq).unwrap();
    let wilkinson = gemm(hw.as_ref(), h_l.as_ref().transpose(), Par::Seq).unwrap();

    // 3. Nonsymmetric Grcar, KMS Toeplitz, Hilbert, rank-16 Walsh, and 600-decade scaled matrices.
    let grcar = Mat::from_fn(n, n, |i, j| {
        if i == j + 1 {
            -1.0
        } else if j >= i && j <= i + 3 {
            1.0
        } else {
            0.0
        }
    });
    let kms = Mat::from_fn(n, n, |i, j| 0.75_f64.powi(i.abs_diff(j) as i32));
    let hilbert = Mat::from_fn(n, n, |i, j| 1.0 / ((i + j + 1) as f64));
    let walsh = Mat::from_fn(n, n, |i, j| {
        if ((i % 16) & (j % 16)).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    });
    let kms_sub = Mat::from_fn(n, n, |i, j| kms[(i, j)] * 1.0e-295);
    let kms_hi = Mat::from_fn(n, n, |i, j| kms[(i, j)] * 1.0e295);

    // Warm `SymEigBuffer` + `Workspace` on `Mat::zeros(n, n)`, then assert strictly `0` heap
    // allocations across all adversarial fixtures AND `1T == 2T == 4T == 8T` bitwise parity.
    let mut eig_buf = SymEigBuffer::new();
    let mut eig_ws = Workspace::new();
    let zero_n = Mat::zeros(n, n);
    SymEig::factor_into(zero_n.as_ref(), Par::Seq, &mut eig_buf, &mut eig_ws).unwrap();

    for (label, mat) in [
        ("clustered-1e-11", &sym_clustered),
        ("wilkinson", &wilkinson),
        ("kms", &kms),
        ("hilbert", &hilbert),
        ("walsh", &walsh),
        ("kms-1e-295", &kms_sub),
        ("kms-1e295", &kms_hi),
    ] {
        eig_ws.reset();
        let (evals_seq, q_seq) = assert_zero_heap_allocs(label, || {
            let f = SymEig::factor_into(mat.as_ref(), Par::Seq, &mut eig_buf, &mut eig_ws).unwrap();
            (f.eigenvalues(), f.eigenvectors())
        });
        // Copy out outside `assert_zero_heap_allocs` for residual and 1T..8T comparisons.
        let evals_ref = evals_seq.to_vec();
        let q_ref = Mat::from_fn(n, n, |i, j| q_seq[(i, j)]);
        let sym_a = Mat::from_fn(n, n, |i, j| 0.5 * (mat[(i, j)] + mat[(j, i)]));
        assert!(
            orthogonality_defect(q_ref.as_ref()).unwrap() < 1.0e-12,
            "SymEig {label} orthogonality defect"
        );
        assert!(
            reconstruction_error(sym_a.as_ref(), q_ref.as_ref(), &evals_ref, q_ref.as_ref())
                .unwrap()
                < 1.0e-12,
            "SymEig {label} reconstruction error"
        );

        for threads in [2, 4, 8] {
            let par_f = SymEig::factor_with_par(mat.as_ref(), Par::Threads(threads)).unwrap();
            for (k, (&got, &want)) in par_f.eigenvalues().iter().zip(&evals_ref).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "SymEig {label} 1T vs {threads}T eval[{k}]"
                );
            }
            same_bits(par_f.eigenvectors(), q_ref.as_ref());
        }
    }

    // Warm `ThinSvdBuffer` + `Workspace` on `Mat::zeros(n, n)`, then assert strictly `0` heap
    // allocations across all adversarial fixtures AND `1T == 2T == 4T == 8T` bitwise parity.
    let mut svd_buf = ThinSvdBuffer::new();
    let mut svd_ws = Workspace::new();
    ThinSvd::factor_thin_into(zero_n.as_ref(), Par::Seq, &mut svd_buf, &mut svd_ws).unwrap();

    for (label, mat) in [
        ("svd-clustered-1e-11", &svd_clustered),
        ("svd-grcar", &grcar),
        ("svd-kms", &kms),
        ("svd-hilbert", &hilbert),
        ("svd-walsh", &walsh),
        ("svd-kms-1e-295", &kms_sub),
        ("svd-kms-1e295", &kms_hi),
    ] {
        svd_ws.reset();
        let (s_seq, u_seq, v_seq) = assert_zero_heap_allocs(label, || {
            let f = ThinSvd::factor_thin_into(mat.as_ref(), Par::Seq, &mut svd_buf, &mut svd_ws)
                .unwrap();
            (f.singular_values(), f.u(), f.v())
        });
        let s_ref = s_seq.to_vec();
        let u_ref = Mat::from_fn(n, n, |i, j| u_seq[(i, j)]);
        let v_ref = Mat::from_fn(n, n, |i, j| v_seq[(i, j)]);
        assert!(
            orthogonality_defect(u_ref.as_ref()).unwrap() < 1.0e-12,
            "{label} U orthogonality"
        );
        assert!(
            orthogonality_defect(v_ref.as_ref()).unwrap() < 1.0e-12,
            "{label} V orthogonality"
        );
        assert!(
            reconstruction_error(mat.as_ref(), u_ref.as_ref(), &s_ref, v_ref.as_ref()).unwrap()
                < 1.0e-12,
            "{label} reconstruction error"
        );

        for threads in [2, 4, 8] {
            let par_f = ThinSvd::factor_thin_with_par(mat.as_ref(), Par::Threads(threads)).unwrap();
            for (k, (&got, &want)) in par_f.singular_values().iter().zip(&s_ref).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{label} 1T vs {threads}T sv[{k}]"
                );
            }
            same_bits(par_f.u(), u_ref.as_ref());
            same_bits(par_f.v(), v_ref.as_ref());
        }
    }

    // Rectangular tall (`263 x 131`, QR-prereduced) and wide (`131 x 263`) zero-alloc + 1T..8T parity.
    for (m_rect, n_rect) in [(263_usize, 131_usize), (131, 263)] {
        let zero_r = Mat::zeros(m_rect, n_rect);
        let rect = Mat::from_fn(m_rect, n_rect, |i, j| {
            let v = (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.0;
            if i == j { v + 2.0 } else { v }
        });
        let mut r_buf = ThinSvdBuffer::new();
        let mut r_ws = Workspace::new();
        ThinSvd::factor_thin_into(zero_r.as_ref(), Par::Seq, &mut r_buf, &mut r_ws).unwrap();
        r_ws.reset();
        let (s_seq, u_seq, v_seq) = assert_zero_heap_allocs("svd-rect", || {
            let f =
                ThinSvd::factor_thin_into(rect.as_ref(), Par::Seq, &mut r_buf, &mut r_ws).unwrap();
            (f.singular_values(), f.u(), f.v())
        });
        let k_rect = m_rect.min(n_rect);
        let s_ref = s_seq.to_vec();
        let u_ref = Mat::from_fn(m_rect, k_rect, |i, j| u_seq[(i, j)]);
        let v_ref = Mat::from_fn(n_rect, k_rect, |i, j| v_seq[(i, j)]);
        assert!(
            reconstruction_error(rect.as_ref(), u_ref.as_ref(), &s_ref, v_ref.as_ref()).unwrap()
                < 1.0e-12
        );
        for threads in [2, 4, 8] {
            let par_f =
                ThinSvd::factor_thin_with_par(rect.as_ref(), Par::Threads(threads)).unwrap();
            for (&got, &want) in par_f.singular_values().iter().zip(&s_ref) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
            same_bits(par_f.u(), u_ref.as_ref());
            same_bits(par_f.v(), v_ref.as_ref());
        }
    }
}

#[test]
fn gensymeig_blocked_dsygst_1t_to_8t_zero_ulp_layouts_and_multiscale_equilibrated_pencils() {
    // 1. Ordinary-range asymmetric inputs across unblocked, panel-boundary, QR->D&C crossover,
    //    and multi-block D&C sizes (`N = 47, 48, 49, 64, 127, 128, 129, 255, 256, 257`),
    //    verifying B-orthonormality, pencil residual, ColMajor == RowMajor, and 0-ULP 1T..8T.
    for &n in &[47_usize, 48, 49, 64, 127, 128, 129, 255, 256, 257] {
        let mut a_cm = Mat::from_fn(n, n, |i, j| {
            let v = (((i * 131 + j * 59 + i * j * 17 + 7) % 1009) as f64 - 504.0) / 256.0;
            if i == j {
                v + ((i % 9) as f64 - 4.0) * 0.25
            } else {
                v
            }
        });
        let mut b_cm = Mat::from_fn(n, n, |i, j| {
            if i == j {
                2.25 + ((i % 7) as f64) * 0.125
            } else {
                (((i * 37 + j * 71 + 11) % 257) as f64 - 128.0) / (128.0 * n as f64)
            }
        });
        if n > 8 {
            a_cm[(8, 3)] = -0.0;
            a_cm[(3, 8)] = 0.0;
            b_cm[(7, 2)] = -0.0;
            b_cm[(2, 7)] = 0.0;
        }
        let a_rm = a_cm.to_row_major();
        let b_rm = b_cm.to_row_major();

        let seq = GenSymEig::factor_with_par(a_cm.as_ref(), b_cm.as_ref(), Par::Seq).unwrap();
        let a_sym = Mat::from_fn(n, n, |i, j| 0.5 * (a_cm[(i, j)] + a_cm[(j, i)]));
        let b_sym = Mat::from_fn(n, n, |i, j| 0.5 * (b_cm[(i, j)] + b_cm[(j, i)]));
        let v = seq.eigenvectors();
        let bv = gemm(b_sym.as_ref(), v, Par::Seq).unwrap();
        let vtbv = gemm(v.transpose(), bv.as_ref(), Par::Seq).unwrap();
        let ortho_err =
            frobenius_norm(Mat::from_fn(n, n, |i, j| vtbv[(i, j)] - f64::from(i == j)).as_ref())
                .unwrap();
        assert!(ortho_err < 1.0e-12, "n={n} B-orthogonality={ortho_err:e}");

        let av = gemm(a_sym.as_ref(), v, Par::Seq).unwrap();
        let resid = Mat::from_fn(n, n, |i, j| av[(i, j)] - bv[(i, j)] * seq.eigenvalues()[j]);
        let rel_res =
            frobenius_norm(resid.as_ref()).unwrap() / frobenius_norm(a_sym.as_ref()).unwrap();
        assert!(rel_res < 1.0e-12, "n={n} pencil residual={rel_res:e}");

        for (a_view, b_view) in [
            (a_cm.as_ref(), b_cm.as_ref()),
            (a_rm.as_ref(), b_rm.as_ref()),
            (a_cm.as_ref(), b_rm.as_ref()),
        ] {
            for par in [Par::Auto, Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
                let got = GenSymEig::factor_with_par(a_view, b_view, par).unwrap();
                for (k, (&x, &y)) in got.eigenvalues().iter().zip(seq.eigenvalues()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "n={n} {par:?} eval[{k}]");
                }
                same_bits(got.eigenvectors(), v);
            }
        }
    }

    // 2. Padded strided subviews with NaN borders and canonical NonFiniteInput precedence ("a" then "b").
    let n_sub = 53_usize;
    let mut pad_a = Mat::from_fn_row_major(n_sub + 4, n_sub + 4, |_, _| f64::NAN);
    let mut pad_b = Mat::from_fn(n_sub + 4, n_sub + 4, |_, _| f64::NAN);
    for i in 0..n_sub {
        for j in 0..n_sub {
            pad_a[(i + 1, j + 2)] = (((i * 29 + j * 43 + 5) % 199) as f64 - 99.0) / 64.0;
            pad_b[(i + 1, j + 2)] = if i == j {
                3.0
            } else {
                (((i + j) % 17) as f64 - 8.0) / (8.0 * n_sub as f64)
            };
        }
    }
    let sub_a = pad_a.as_ref().submatrix(1, 2, n_sub, n_sub).unwrap();
    let sub_b = pad_b.as_ref().submatrix(1, 2, n_sub, n_sub).unwrap();
    let sub_seq = GenSymEig::factor_with_par(sub_a, sub_b, Par::Seq).unwrap();
    let sub_4t = GenSymEig::factor_with_par(sub_a, sub_b, Par::Threads(4)).unwrap();
    for (&x, &y) in sub_seq.eigenvalues().iter().zip(sub_4t.eigenvalues()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    same_bits(sub_seq.eigenvectors(), sub_4t.eigenvectors());

    pad_a[(1 + 7, 2 + 3)] = f64::NEG_INFINITY;
    pad_b[(1, 2)] = f64::NAN;
    let bad_a = pad_a.as_ref().submatrix(1, 2, n_sub, n_sub).unwrap();
    let bad_b = pad_b.as_ref().submatrix(1, 2, n_sub, n_sub).unwrap();
    assert_eq!(
        GenSymEig::factor(bad_a, bad_b).unwrap_err(),
        Error::NonFiniteInput {
            name: "a".to_owned(),
            index: 3 * n_sub + 7,
        }
    );
    pad_a[(1 + 7, 2 + 3)] = 0.5;
    let ok_a = pad_a.as_ref().submatrix(1, 2, n_sub, n_sub).unwrap();
    assert_eq!(
        GenSymEig::factor(ok_a, bad_b).unwrap_err(),
        Error::NonFiniteInput {
            name: "b".to_owned(),
            index: 0,
        }
    );

    // 3. Multi-panel 300-decade diagonally graded pencil (`N = 65 > DSYGST_NB = 48`):
    //    `A = D^{-1} A_0 D^{-1}`, `B = D^{-1} B_0 D^{-1}` with `D_ii = 2^{e_i}`, `e_i in [-250, 250]`,
    //    exercising blocked `dsygst` inside `reduce_equilibrated` and recovering the exact spectrum
    //    of `(A_0, B_0)`!
    let n_eq = 65_usize;
    let a0 = Mat::from_fn(n_eq, n_eq, |i, j| {
        let lo = i.min(j);
        let hi = i.max(j);
        (((lo * 23 + hi * 41 + 9) % 251) as f64 - 125.0) / 64.0
    });
    let b0 = Mat::from_fn(n_eq, n_eq, |i, j| {
        let lo = i.min(j);
        let hi = i.max(j);
        if i == j {
            2.5
        } else {
            (((lo * 13 + hi * 17 + 1) % 31) as f64 - 15.0) / (16.0 * n_eq as f64)
        }
    });
    let ref_eq = GenSymEig::factor_with_par(a0.as_ref(), b0.as_ref(), Par::Seq).unwrap();
    let exps: Vec<i32> = (0..n_eq)
        .map(|i| -250 + ((i * 500) / (n_eq - 1)) as i32)
        .collect();
    let a_graded = Mat::from_fn(n_eq, n_eq, |i, j| {
        scale_by_pow2_exp(a0[(i, j)], -exps[i] - exps[j])
    });
    let b_graded = Mat::from_fn(n_eq, n_eq, |i, j| {
        scale_by_pow2_exp(b0[(i, j)], -exps[i] - exps[j])
    });
    let got_eq =
        GenSymEig::factor_with_par(a_graded.as_ref(), b_graded.as_ref(), Par::Threads(4)).unwrap();
    for (k, (&got, &want)) in got_eq
        .eigenvalues()
        .iter()
        .zip(ref_eq.eigenvalues())
        .enumerate()
    {
        assert!(
            (got - want).abs() <= 1.0e-12 * (1.0 + want.abs()),
            "graded n={n_eq} eval[{k}]: got {got}, want {want}"
        );
    }
    let v_scaled = Mat::from_fn(n_eq, n_eq, |i, j| {
        scale_by_pow2_exp(got_eq.eigenvectors()[(i, j)], -exps[i])
    });
    let b0_v = gemm(b0.as_ref(), v_scaled.as_ref(), Par::Seq).unwrap();
    let vt_b0_v = gemm(v_scaled.as_ref().transpose(), b0_v.as_ref(), Par::Seq).unwrap();
    let graded_ortho = frobenius_norm(
        Mat::from_fn(n_eq, n_eq, |i, j| vt_b0_v[(i, j)] - f64::from(i == j)).as_ref(),
    )
    .unwrap();
    assert!(graded_ortho < 1.0e-12, "graded B-ortho={graded_ortho:e}");
}

#[test]
fn wave4b_symeig_and_values_only_1t_to_8t_zero_ulp_layouts_and_zero_alloc() {
    let orders: &[usize] = if cfg!(debug_assertions) {
        &[127, 128, 129, 255, 256, 257, 384, 511, 512, 513]
    } else {
        &[127, 128, 129, 255, 256, 257, 384, 511, 512, 513, 1024]
    };

    for &n in orders {
        let scale = 1.0 / (n as f64).sqrt();
        let mut a_cm = Mat::from_fn(n, n, |i, j| {
            let v = (((i + 1) * 131 + (j + 1) * 59 + (i + 1) * (j + 1) * 17) as f64
                * 0.618_033_988_75)
                .sin()
                * scale;
            if i == j {
                v + ((i % 7) as f64 - 3.0) * 0.125
            } else {
                v
            }
        });
        a_cm[(5, 2)] = -0.0;
        a_cm[(2, 5)] = 0.0;
        let a_rm = a_cm.to_row_major();
        let a_sym = Mat::from_fn(n, n, |i, j| 0.5 * (a_cm[(i, j)] + a_cm[(j, i)]));
        let sym_norm = frobenius_norm(a_sym.as_ref()).unwrap().max(1.0);

        // 1. Full `SymEig` accuracy + `0`-ULP `1T == Auto == 2T == 4T == 8T` & `ColMajor == RowMajor`.
        let eig_seq = SymEig::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();
        assert!(
            orthogonality_defect(eig_seq.eigenvectors()).unwrap() < 1.0e-12,
            "n={n} orthogonality"
        );
        assert!(
            reconstruction_error(
                a_sym.as_ref(),
                eig_seq.eigenvectors(),
                eig_seq.eigenvalues(),
                eig_seq.eigenvectors()
            )
            .unwrap()
                < 1.0e-12,
            "n={n} reconstruction"
        );

        for view in [a_cm.as_ref(), a_rm.as_ref()] {
            for par in [Par::Auto, Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
                let got = SymEig::factor_with_par(view, par).unwrap();
                for (k, (&x, &y)) in got
                    .eigenvalues()
                    .iter()
                    .zip(eig_seq.eigenvalues())
                    .enumerate()
                {
                    assert_eq!(x.to_bits(), y.to_bits(), "SymEig n={n} {par:?} eval[{k}]");
                }
                same_bits(got.eigenvectors(), eig_seq.eigenvectors());
            }
        }

        // 2. `SymEig::eigenvalues_only` accuracy + `0`-ULP `1T == Auto == 2T == 4T == 8T` & layouts.
        let vals_seq = SymEig::eigenvalues_only_with_par(a_cm.as_ref(), Par::Seq).unwrap();
        for (k, (&v_only, &v_full)) in vals_seq.iter().zip(eig_seq.eigenvalues()).enumerate() {
            assert!(
                (v_only - v_full).abs() <= 1.0e-12 * sym_norm,
                "n={n} values_only[{k}]={v_only} vs full={v_full}"
            );
        }
        for view in [a_cm.as_ref(), a_rm.as_ref()] {
            for par in [Par::Auto, Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
                let got_vals = SymEig::eigenvalues_only_with_par(view, par).unwrap();
                for (k, (&x, &y)) in got_vals.iter().zip(&vals_seq).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "eigenvalues_only n={n} {par:?} eval[{k}]"
                    );
                }
            }
        }
    }

    // Also verify `N = 1024` 2-stage SBR (`b = 32`, padded stride + dynamic row strips + 2-row D&C)
    // `0`-ULP `1T == 2T == 4T == 8T` bitwise parity even in debug builds!
    {
        let n_large = 1024_usize;
        let a_large = Mat::from_fn(n_large, n_large, |i, j| {
            let lo = i.min(j) + 1;
            let hi = i.max(j) + 1;
            (((lo * 97 + hi * 43 + lo * hi * 11) as f64) * 0.618_033_988_75).sin() / 32.0
        });
        let v_seq = SymEig::eigenvalues_only_with_par(a_large.as_ref(), Par::Seq).unwrap();
        for par in [Par::Threads(2), Par::Threads(4), Par::Threads(8)] {
            let v_par = SymEig::eigenvalues_only_with_par(a_large.as_ref(), par).unwrap();
            for (k, (&x, &y)) in v_par.iter().zip(&v_seq).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "values_only 1024 {par:?}[{k}]");
            }
        }
    }

    // 3. Zero-allocation hot loops (`SymEig::factor_into` and `eigenvalues_only_into_with_par`)
    //    plus `GenSymEig` strict-upper-triangle (`i < j`) stashed-U_B isolation across
    //    neighboring / boundary orders (`128, 256, 291, 511, 512, 513`).
    for &n in &[128_usize, 256, 291, 511, 512, 513] {
        let zero = Mat::zeros(n, n);
        let a = Mat::from_fn(n, n, |i, j| {
            (((i * 73 + j * 31 + i * j * 7 + 3) % 1009) as f64 - 504.0) / 256.0
        });
        let mut eig_buf = SymEigBuffer::new();
        let mut eig_ws = Workspace::new();
        let mut vals_ws = Workspace::new();
        let mut vals_out = vec![0.0_f64; n];

        SymEig::factor_into(zero.as_ref(), Par::Seq, &mut eig_buf, &mut eig_ws).unwrap();
        SymEig::eigenvalues_only_into_with_par(
            zero.as_ref(),
            &mut vals_out,
            Par::Seq,
            &mut vals_ws,
        )
        .unwrap();
        assert_zero_heap_allocs("wave4b factor_into + values_only_into Seq", || {
            SymEig::factor_into(a.as_ref(), Par::Seq, &mut eig_buf, &mut eig_ws).unwrap();
            SymEig::eigenvalues_only_into_with_par(
                a.as_ref(),
                &mut vals_out,
                Par::Seq,
                &mut vals_ws,
            )
            .unwrap();
        });

        Par::Threads(4)
            .with_batch(|batch| -> Result<()> {
                SymEig::factor_into(zero.as_ref(), batch, &mut eig_buf, &mut eig_ws)?;
                SymEig::eigenvalues_only_into_with_par(
                    zero.as_ref(),
                    &mut vals_out,
                    batch,
                    &mut vals_ws,
                )?;
                let (cap_eig, cap_vals) = (eig_ws.capacity_bytes(), vals_ws.capacity_bytes());
                SymEig::factor_into(a.as_ref(), batch, &mut eig_buf, &mut eig_ws)?;
                SymEig::eigenvalues_only_into_with_par(
                    a.as_ref(),
                    &mut vals_out,
                    batch,
                    &mut vals_ws,
                )?;
                assert_eq!(
                    (eig_ws.capacity_bytes(), vals_ws.capacity_bytes()),
                    (cap_eig, cap_vals)
                );
                Ok(())
            })
            .unwrap();

        let b_spd = Mat::from_fn(n, n, |i, j| {
            if i == j {
                3.0 + (i % 5) as f64 * 0.25
            } else {
                (((i * 19 + j * 41 + 5) % 127) as f64 - 63.0) / (64.0 * n as f64)
            }
        });
        let g_seq = GenSymEig::factor_with_par(a.as_ref(), b_spd.as_ref(), Par::Seq).unwrap();
        for threads in [2, 4, 8] {
            let g_par =
                GenSymEig::factor_with_par(a.as_ref(), b_spd.as_ref(), Par::Threads(threads))
                    .unwrap();
            for (k, (&x, &y)) in g_par
                .eigenvalues()
                .iter()
                .zip(g_seq.eigenvalues())
                .enumerate()
            {
                assert_eq!(x.to_bits(), y.to_bits(), "GenSymEig n={n} {threads}T[{k}]");
            }
            same_bits(g_par.eigenvectors(), g_seq.eigenvectors());
        }
    }

    // Regression for odd `N = 129, 257, 513` where 1 pole deflates to `k = N - 1` (`128, 256, 512`,
    // a multiple of 64 where `S` adds an 8-row cache-line stride pad): `dc_merge_bytes` must remain
    // monotone non-decreasing across all deflated `k <= m` and thread counts.
    for &n_odd in &[129_usize, 257, 513] {
        let mut t_def = Mat::zeros(n_odd, n_odd);
        t_def[(0, 0)] = 5.0;
        for i in 1..n_odd {
            t_def[(i, i)] = 2.0 + (i % 5) as f64 * 0.05;
            if i + 1 < n_odd {
                t_def[(i + 1, i)] = 1.0;
                t_def[(i, i + 1)] = 1.0;
            }
        }
        let ref_odd = SymEig::factor_with_par(t_def.as_ref(), Par::Seq).unwrap();
        for threads in [2, 4, 8] {
            let par_odd = SymEig::factor_with_par(t_def.as_ref(), Par::Threads(threads)).unwrap();
            assert_eq!(par_odd.eigenvalues(), ref_odd.eigenvalues());
            same_bits(par_odd.eigenvectors(), ref_odd.eigenvectors());
        }
    }

    // 4. Wave 5b regression: owned thread-local scratch reuse across mixed descending/ascending
    //    orders (`513 -> 128 -> 512 -> 384 -> 127`), post-error `NonFiniteInput` recovery with
    //    exact canonical column-major `index` at `n > PARALLEL_COPY_MIN` (`n = 384, 512`, `4T`)
    //    across both `ColMajor` and `RowMajor` views, and 0-ULP parity against fresh `factor_into`.
    for &n_chk in &[513_usize, 128, 512, 384, 127] {
        let a_cm = Mat::from_fn(n_chk, n_chk, |i, j| {
            (((i * 113 + j * 47 + i * j * 13 + 11) % 997) as f64 - 498.0) / 128.0
        });
        let a_rm = a_cm.to_row_major();
        if n_chk >= 384 {
            let (bad_i, bad_j) = (17_usize, n_chk - 19);
            let want_idx = bad_j * n_chk + bad_i;
            let mut bad_cm = a_cm.clone();
            bad_cm[(bad_i, bad_j)] = f64::NAN;
            let mut bad_rm = a_rm.clone();
            bad_rm[(bad_i, bad_j)] = f64::NEG_INFINITY;
            for bad_view in [bad_cm.as_ref(), bad_rm.as_ref()] {
                assert_eq!(
                    SymEig::factor_with_par(bad_view, Par::Threads(4)).unwrap_err(),
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: want_idx,
                    }
                );
            }
        }
        let mut fresh_buf = SymEigBuffer::new();
        let mut fresh_ws = Workspace::new();
        let fresh_ref =
            SymEig::factor_into(a_cm.as_ref(), Par::Seq, &mut fresh_buf, &mut fresh_ws).unwrap();
        for view in [a_cm.as_ref(), a_rm.as_ref()] {
            for par in [
                Par::Seq,
                Par::Auto,
                Par::Threads(2),
                Par::Threads(4),
                Par::Threads(8),
            ] {
                let owned = SymEig::factor_with_par(view, par).unwrap();
                for (k, (&got, &want)) in owned
                    .eigenvalues()
                    .iter()
                    .zip(fresh_ref.eigenvalues())
                    .enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "wave5b owned n={n_chk} {par:?}[{k}]"
                    );
                }
                same_bits(owned.eigenvectors(), fresh_ref.eigenvectors());
            }
        }
    }
}
