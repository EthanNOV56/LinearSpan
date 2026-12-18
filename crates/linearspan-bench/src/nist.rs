//! Official NIST Statistical Reference Datasets (StRD) Linear Least Squares verification.
//!
//! Datasets and 15-digit certified regression statistics are transcribed verbatim from the
//! official NIST/ITL StRD archive (`Longley.dat`, `Filip.dat`, `Wampler1.dat`, `Wampler2.dat`,
//! `Norris.dat`, `Pontius.dat`).

#![allow(
    clippy::print_stdout,
    reason = "CLI oracle harness prints human-readable NIST StRD diagnostics to stdout"
)]

use faer::linalg::solvers::SolveLstsq;
use linearspan::{Col, ColPivQr, Mat, Par, ThinSvd, ThinSvdBuffer, Workspace, blas, l2_norm};

use crate::data::{col_to_faer_mat, ls_to_faer};

pub(crate) struct NistReport {
    pub(crate) name: &'static str,
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) cond_raw: f64,
    pub(crate) cond_eq: f64,
    pub(crate) qr_rank: usize,
    pub(crate) qr_min_beta_lre: f64,
    pub(crate) qr_rstd_lre: f64,
    pub(crate) qr_rstd: f64,
    pub(crate) svd_min_beta_lre: f64,
    pub(crate) svd_rstd_lre: f64,
    pub(crate) svd_rstd: f64,
    pub(crate) refined_min_beta_lre: f64,
    pub(crate) refined_rstd_lre: f64,
    pub(crate) refined_rstd: f64,
    pub(crate) faer_cpqr_beta_lre: f64,
    pub(crate) cert_rstd: f64,
    pub(crate) passed: bool,
    pub(crate) note: &'static str,
}

struct NistDataset {
    name: &'static str,
    x: Mat<f64>,
    y: Col<f64>,
    cert_beta: &'static [f64],
    cert_rstd: f64,
    min_required_qr_beta_lre: f64,
    min_required_svd_beta_lre: f64,
    min_required_rstd_lre: f64,
    zero_residual_tol: f64,
    note: &'static str,
}

/// NIST Log Relative Error (LRE) in base-10 digits, clamped to `[0.0, 15.0]`.
fn lre_digits(est: f64, cert: f64) -> f64 {
    if !est.is_finite() {
        return 0.0;
    }
    if cert == 0.0 {
        return if est == 0.0 { 15.0 } else { 0.0 };
    }
    let rel = (est - cert).abs() / cert.abs();
    if rel == 0.0 {
        15.0
    } else if rel >= 1.0 {
        0.0
    } else {
        (-rel.log10()).clamp(0.0, 15.0)
    }
}

fn residual_std(x: &Mat<f64>, y: &Col<f64>, beta: &Col<f64>) -> Result<f64, String> {
    let fitted =
        blas::gemv(x.as_ref(), beta.as_slice()).map_err(|e| format!("gemv failed: {e}"))?;
    let mut resid = vec![0.0_f64; y.len()];
    for i in 0..y.len() {
        resid[i] = y[i] - fitted[i];
    }
    let rss_norm = l2_norm(&resid);
    let dof = (x.nrows() - x.ncols()) as f64;
    Ok(rss_norm / dof.sqrt())
}

fn poly_design(xs: &[f64], degree: usize) -> Mat<f64> {
    let m = xs.len();
    let p = degree + 1;
    Mat::from_fn(m, p, |i, j| if j == 0 { 1.0 } else { xs[i].powi(j as i32) })
}

fn longley_dataset() -> NistDataset {
    #[rustfmt::skip]
    const ROWS: [[f64; 7]; 16] = [
        [60323.0,  83.0, 234289.0, 2356.0, 1590.0, 107608.0, 1947.0],
        [61122.0,  88.5, 259426.0, 2325.0, 1456.0, 108632.0, 1948.0],
        [60171.0,  88.2, 258054.0, 3682.0, 1616.0, 109773.0, 1949.0],
        [61187.0,  89.5, 284599.0, 3351.0, 1650.0, 110929.0, 1950.0],
        [63221.0,  96.2, 328975.0, 2099.0, 3099.0, 112075.0, 1951.0],
        [63639.0,  98.1, 346999.0, 1932.0, 3594.0, 113270.0, 1952.0],
        [64989.0,  99.0, 365385.0, 1870.0, 3547.0, 115094.0, 1953.0],
        [63761.0, 100.0, 363112.0, 3578.0, 3350.0, 116219.0, 1954.0],
        [66019.0, 101.2, 397469.0, 2904.0, 3048.0, 117388.0, 1955.0],
        [67857.0, 104.6, 419180.0, 2822.0, 2857.0, 118734.0, 1956.0],
        [68169.0, 108.4, 442769.0, 2936.0, 2798.0, 120445.0, 1957.0],
        [66513.0, 110.8, 444546.0, 4681.0, 2637.0, 121950.0, 1958.0],
        [68655.0, 112.6, 482704.0, 3813.0, 2552.0, 123366.0, 1959.0],
        [69564.0, 114.2, 502601.0, 3931.0, 2514.0, 125368.0, 1960.0],
        [69331.0, 115.7, 518173.0, 4806.0, 2572.0, 127852.0, 1961.0],
        [70551.0, 116.9, 554894.0, 4007.0, 2827.0, 130081.0, 1962.0],
    ];
    const CERT_BETA: [f64; 7] = [
        -3_482_258.634_595_82,
        15.061_872_271_373_3,
        -0.358_191_792_925_910e-1,
        -2.020_229_803_816_83,
        -1.033_226_867_173_59,
        -0.511_041_056_535_807e-1,
        1_829.151_464_613_55,
    ];
    let x = Mat::from_fn(ROWS.len(), 7, |i, j| if j == 0 { 1.0 } else { ROWS[i][j] });
    let y = Col::from_fn(ROWS.len(), |i| ROWS[i][0]);
    NistDataset {
        name: "Longley",
        x,
        y,
        cert_beta: &CERT_BETA,
        cert_rstd: 304.854_073_561_965,
        min_required_qr_beta_lre: 10.0,
        min_required_svd_beta_lre: 10.0,
        min_required_rstd_lre: 11.0,
        zero_residual_tol: 0.0,
        note: "Higher difficulty macroeconomic multicollinearity",
    }
}

fn filip_dataset() -> NistDataset {
    #[rustfmt::skip]
    const PAIRS: [(f64, f64); 82] = [
        (0.8116, -6.860_120_914), (0.9072, -4.324_130_045), (0.9052, -4.358_625_055),
        (0.9039, -4.358_426_747), (0.8053, -6.955_852_379), (0.8377, -6.661_145_254),
        (0.8667, -6.355_462_942), (0.8809, -6.118_102_026), (0.7975, -7.115_148_017),
        (0.8162, -6.815_308_569), (0.8515, -6.519_993_057), (0.8766, -6.204_119_983),
        (0.8885, -5.853_871_964), (0.8859, -6.109_523_091), (0.8959, -5.798_329_82),
        (0.8913, -5.482_672_118), (0.8959, -5.171_791_386), (0.8971, -4.851_705_903),
        (0.9021, -4.517_126_416), (0.909,  -4.143_573_228), (0.9139, -3.709_075_441),
        (0.9199, -3.499_489_089), (0.8692, -6.300_769_497), (0.8872, -5.953_504_836),
        (0.89,   -5.642_065_153), (0.891,  -5.031_376_979), (0.8977, -4.680_685_696),
        (0.9035, -4.329_846_955), (0.9078, -3.928_486_195), (0.7675, -8.567_351_34),
        (0.7705, -8.363_211_311), (0.7713, -8.107_682_739), (0.7736, -7.823_908_741),
        (0.7775, -7.522_878_745), (0.7841, -7.218_819_279), (0.7971, -6.920_818_754),
        (0.8329, -6.628_932_138), (0.8641, -6.323_946_875), (0.8804, -5.991_399_828),
        (0.7668, -8.781_464_495), (0.7633, -8.663_140_179), (0.7678, -8.473_531_488),
        (0.7697, -8.247_337_057), (0.77,   -7.971_428_747), (0.7749, -7.676_129_393),
        (0.7796, -7.352_812_702), (0.7897, -7.072_065_318), (0.8131, -6.774_174_009),
        (0.8498, -6.478_861_916), (0.8741, -6.159_517_513), (0.8061, -6.835_647_144),
        (0.846,  -6.531_652_67),  (0.8751, -6.224_098_421), (0.8856, -5.910_094_889),
        (0.8919, -5.598_599_459), (0.8934, -5.290_645_224), (0.894,  -4.974_284_616),
        (0.8957, -4.644_548_48),  (0.9047, -4.290_560_426), (0.9129, -3.885_055_584),
        (0.9209, -3.408_378_962), (0.9219, -3.132_002_49),  (0.7739, -8.726_767_166),
        (0.7681, -8.666_955_97),  (0.7665, -8.511_026_475), (0.7703, -8.165_388_579),
        (0.7702, -7.886_056_648), (0.7761, -7.588_043_762), (0.7809, -7.283_412_422),
        (0.7961, -6.995_678_626), (0.8253, -6.691_862_621), (0.8602, -6.392_544_977),
        (0.8809, -6.067_374_056), (0.8301, -6.684_029_655), (0.8664, -6.378_719_832),
        (0.8834, -6.065_855_188), (0.8898, -5.752_272_167), (0.8964, -5.132_414_673),
        (0.8963, -4.811_352_704), (0.9074, -4.098_269_308), (0.9119, -3.661_742_77),
        (0.9228, -3.264_401_1),
    ];
    const CERT_BETA: [f64; 11] = [
        -1_467.489_614_229_80,
        -2_772.179_591_933_42,
        -2_316.371_081_608_93,
        -1_127.973_940_983_72,
        -354.478_233_703_349,
        -75.124_201_739_375_7,
        -10.875_318_035_534_3,
        -1.062_214_985_889_47,
        -0.670_191_154_593_408e-1,
        -0.246_781_078_275_479e-2,
        -0.402_962_525_080_404e-4,
    ];
    let xs: Vec<f64> = PAIRS.iter().map(|&(_, x)| x).collect();
    let x = poly_design(&xs, 10);
    let y = Col::from_fn(PAIRS.len(), |i| PAIRS[i].0);
    NistDataset {
        name: "Filip",
        x,
        y,
        cert_beta: &CERT_BETA,
        cert_rstd: 0.334_801_051_324_544e-2,
        // Degree-10 raw monomial Vandermonde on [-8.78, -3.13] has raw kappa(X) ~ 1.77e15;
        // exact power-of-two column equilibration lowers kappa(X_eq) dramatically while
        // certified residual std error stays accurate to ~8-10+ digits.
        min_required_qr_beta_lre: 7.0,
        min_required_svd_beta_lre: 7.0,
        min_required_rstd_lre: 8.0,
        zero_residual_tol: 0.0,
        note: "Higher difficulty degree-10 monomial Vandermonde",
    }
}

fn wampler1_dataset() -> NistDataset {
    const YS: [f64; 21] = [
        1.0,
        6.0,
        63.0,
        364.0,
        1_365.0,
        3_906.0,
        9_331.0,
        19_608.0,
        37_449.0,
        66_430.0,
        111_111.0,
        177_156.0,
        271_453.0,
        402_234.0,
        579_195.0,
        813_616.0,
        1_118_481.0,
        1_508_598.0,
        2_000_719.0,
        2_613_660.0,
        3_368_421.0,
    ];
    const CERT_BETA: [f64; 6] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let xs: Vec<f64> = (0..21).map(|i| i as f64).collect();
    let x = poly_design(&xs, 5);
    let y = Col::from_slice(&YS);
    NistDataset {
        name: "Wampler1",
        x,
        y,
        cert_beta: &CERT_BETA,
        cert_rstd: 0.0,
        // ||y||_2 ≈ 5.1952e6 and beta_0 = 1, so cancellation matters for the intercept.
        min_required_qr_beta_lre: 10.0,
        min_required_svd_beta_lre: 9.0,
        min_required_rstd_lre: 0.0,
        zero_residual_tol: 1.0e-7,
        note: "Higher difficulty degree-5 exact polynomial (zero true residual)",
    }
}

fn wampler2_dataset() -> NistDataset {
    const YS: [f64; 21] = [
        1.00000, 1.11111, 1.24992, 1.42753, 1.65984, 1.96875, 2.38336, 2.94117, 3.68928, 4.68559,
        6.00000, 7.71561, 9.92992, 12.75603, 16.32384, 20.78125, 26.29536, 33.05367, 41.26528,
        51.16209, 63.00000,
    ];
    const CERT_BETA: [f64; 6] = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001];
    let xs: Vec<f64> = (0..21).map(|i| i as f64).collect();
    let x = poly_design(&xs, 5);
    let y = Col::from_slice(&YS);
    NistDataset {
        name: "Wampler2",
        x,
        y,
        cert_beta: &CERT_BETA,
        cert_rstd: 0.0,
        min_required_qr_beta_lre: 12.0,
        min_required_svd_beta_lre: 12.0,
        min_required_rstd_lre: 0.0,
        zero_residual_tol: 1.0e-11,
        note: "Higher difficulty degree-5 scaled exact polynomial (zero true residual)",
    }
}

fn norris_dataset() -> NistDataset {
    #[rustfmt::skip]
    const PAIRS: [(f64, f64); 36] = [
        (0.1,   0.2),   (338.8, 337.4), (118.1, 118.2), (888.0, 884.6),
        (9.2,   10.1),  (228.1, 226.5), (668.5, 666.3), (998.5, 996.3),
        (449.1, 448.6), (778.9, 777.0), (559.2, 558.2), (0.3,   0.4),
        (0.1,   0.6),   (778.1, 775.5), (668.8, 666.9), (339.3, 338.0),
        (448.9, 447.5), (10.8,  11.6),  (557.7, 556.0), (228.3, 228.1),
        (998.0, 995.8), (888.8, 887.6), (119.6, 120.2), (0.3,   0.3),
        (0.6,   0.3),   (557.6, 556.8), (339.3, 339.1), (888.0, 887.2),
        (998.5, 999.0), (778.9, 779.0), (10.2,  11.1),  (117.6, 118.3),
        (228.9, 229.2), (668.4, 669.1), (449.2, 448.9), (0.2,   0.5),
    ];
    const CERT_BETA: [f64; 2] = [-0.262_323_073_774_029, 1.002_116_818_020_45];
    let xs: Vec<f64> = PAIRS.iter().map(|&(_, x)| x).collect();
    let x = poly_design(&xs, 1);
    let y = Col::from_fn(PAIRS.len(), |i| PAIRS[i].0);
    NistDataset {
        name: "Norris",
        x,
        y,
        cert_beta: &CERT_BETA,
        cert_rstd: 0.884_796_396_144_373,
        min_required_qr_beta_lre: 12.0,
        min_required_svd_beta_lre: 12.0,
        min_required_rstd_lre: 12.0,
        zero_residual_tol: 0.0,
        note: "Lower difficulty linear calibration",
    }
}

fn pontius_dataset() -> NistDataset {
    #[rustfmt::skip]
    const PAIRS: [(f64, f64); 40] = [
        (0.11019,  150_000.0), (0.21956,  300_000.0), (0.32949,  450_000.0),
        (0.43899,  600_000.0), (0.54803,  750_000.0), (0.65694,  900_000.0),
        (0.76562, 1_050_000.0), (0.87487, 1_200_000.0), (0.98292, 1_350_000.0),
        (1.09146, 1_500_000.0), (1.20001, 1_650_000.0), (1.30822, 1_800_000.0),
        (1.41599, 1_950_000.0), (1.52399, 2_100_000.0), (1.63194, 2_250_000.0),
        (1.73947, 2_400_000.0), (1.84646, 2_550_000.0), (1.95392, 2_700_000.0),
        (2.06128, 2_850_000.0), (2.16844, 3_000_000.0), (0.11052,  150_000.0),
        (0.22018,  300_000.0), (0.32939,  450_000.0), (0.43886,  600_000.0),
        (0.54798,  750_000.0), (0.65739,  900_000.0), (0.76596, 1_050_000.0),
        (0.87474, 1_200_000.0), (0.98300, 1_350_000.0), (1.09150, 1_500_000.0),
        (1.20004, 1_650_000.0), (1.30818, 1_800_000.0), (1.41613, 1_950_000.0),
        (1.52408, 2_100_000.0), (1.63159, 2_250_000.0), (1.73965, 2_400_000.0),
        (1.84696, 2_550_000.0), (1.95445, 2_700_000.0), (2.06177, 2_850_000.0),
        (2.16829, 3_000_000.0),
    ];
    const CERT_BETA: [f64; 3] = [
        0.673_565_789_473_684e-3,
        0.732_059_160_401_003e-6,
        -0.316_081_871_345_029e-14,
    ];
    let xs: Vec<f64> = PAIRS.iter().map(|&(_, x)| x).collect();
    let x = poly_design(&xs, 2);
    let y = Col::from_fn(PAIRS.len(), |i| PAIRS[i].0);
    NistDataset {
        name: "Pontius",
        x,
        y,
        cert_beta: &CERT_BETA,
        cert_rstd: 0.205_177_424_076_185e-3,
        min_required_qr_beta_lre: 11.0,
        min_required_svd_beta_lre: 11.0,
        min_required_rstd_lre: 12.0,
        zero_residual_tol: 0.0,
        note: "Lower difficulty quadratic load-cell calibration (1e12 column scale span)",
    }
}

struct Evaluation {
    report: NistReport,
    qr_beta: Col<f64>,
    svd_beta: Col<f64>,
    refined_beta: Col<f64>,
    faer_beta: faer::Mat<f64>,
}

fn evaluate_dataset(ds: &NistDataset) -> Result<Evaluation, String> {
    let qr = ColPivQr::factor_equilibrated(ds.x.as_ref())
        .map_err(|e| format!("{}: ColPivQr failed: {e}", ds.name))?;
    let qr_beta = qr
        .solve_ls(ds.y.as_ref())
        .map_err(|e| format!("{}: ColPivQr solve_ls failed: {e}", ds.name))?;
    let qr_rstd = residual_std(&ds.x, &ds.y, &qr_beta)?;

    // Also evaluate column-equilibrated ThinSvd::solve_ls (explicit zero truncation threshold so
    // ill-conditioned full-rank designs like Filip keep all polynomial terms without rank drop).
    let svd_raw = ThinSvd::factor_thin(ds.x.as_ref())
        .map_err(|e| format!("{}: ThinSvd raw failed: {e}", ds.name))?;
    let cond_raw = svd_raw.condition_number();

    // Column-equilibrate X using exact power-of-two column norms from `ColPivQr`, then solve via
    // `ThinSvd::solve_ls(..., Some(0.0))` and unscale `beta` by exact powers of two.
    let exps = qr.col_scale_exponents();
    let x_eq = Mat::from_fn(ds.x.nrows(), ds.x.ncols(), |i, j| {
        ds.x[(i, j)] * 2.0_f64.powi(-exps[j])
    });
    let svd_eq = ThinSvd::factor_thin(x_eq.as_ref())
        .map_err(|e| format!("{}: ThinSvd eq failed: {e}", ds.name))?;
    let cond_eq = svd_eq.condition_number();
    let svd_beta_eq = svd_eq
        .solve_ls(ds.y.as_ref(), Some(0.0))
        .map_err(|e| format!("{}: ThinSvd solve_ls failed: {e}", ds.name))?;
    let svd_beta = Col::from_fn(ds.x.ncols(), |j| svd_beta_eq[j] * 2.0_f64.powi(-exps[j]));
    let svd_rstd = residual_std(&ds.x, &ds.y, &svd_beta)?;

    // Compare both SVD paths in the same coordinates. This run includes a fresh
    // factorization so that the refinement always sees the original design.
    let mut refined_beta = Col::zeros(ds.x.ncols());
    ThinSvd::solve_ls_refined_into(
        x_eq.as_ref(),
        ds.y.as_mat(),
        Some(0.0),
        refined_beta.as_mat_mut(),
        Par::Seq,
        &mut ThinSvdBuffer::default(),
        &mut Workspace::new(),
    )
    .map_err(|e| format!("{}: refined least squares failed: {e}", ds.name))?;
    for (value, &exponent) in refined_beta.as_mut_slice().iter_mut().zip(exps) {
        *value *= 2.0_f64.powi(-exponent);
    }
    let refined_rstd = residual_std(&ds.x, &ds.y, &refined_beta)?;

    // Side-by-side reference: un-equilibrated faer 0.23 `col_piv_qr` on raw X.
    faer::set_global_parallelism(faer::Par::Seq);
    let x_f = ls_to_faer(ds.x.as_ref());
    let y_f = col_to_faer_mat(ds.y.as_slice());
    let beta_f = x_f.col_piv_qr().solve_lstsq(&y_f);

    let mut qr_min_beta_lre = 15.0_f64;
    let mut svd_min_beta_lre = 15.0_f64;
    let mut refined_min_beta_lre = 15.0_f64;
    let mut faer_cpqr_beta_lre = 15.0_f64;
    for j in 0..ds.cert_beta.len() {
        qr_min_beta_lre = qr_min_beta_lre.min(lre_digits(qr_beta[j], ds.cert_beta[j]));
        svd_min_beta_lre = svd_min_beta_lre.min(lre_digits(svd_beta[j], ds.cert_beta[j]));
        refined_min_beta_lre =
            refined_min_beta_lre.min(lre_digits(refined_beta[j], ds.cert_beta[j]));
        faer_cpqr_beta_lre = faer_cpqr_beta_lre.min(lre_digits(beta_f[(j, 0)], ds.cert_beta[j]));
    }

    let rstd_lre = |value: f64| lre_digits(value, ds.cert_rstd);
    let rstd_ok = [qr_rstd, svd_rstd, refined_rstd].into_iter().all(|value| {
        if ds.cert_rstd == 0.0 {
            value <= ds.zero_residual_tol
        } else {
            rstd_lre(value) >= ds.min_required_rstd_lre
        }
    });
    let qr_rstd_lre = rstd_lre(qr_rstd);
    let svd_rstd_lre = rstd_lre(svd_rstd);
    let refined_rstd_lre = rstd_lre(refined_rstd);
    // The rounded monomial design limits agreement with the decimal Filip
    // certificate. The Fraction check independently enforces 12 digits on
    // the actual binary64 least-squares problem for every fixture.
    let goal = if ds.name == "Filip" { 7.5 } else { 12.0 };
    let beta_ok = qr_min_beta_lre >= ds.min_required_qr_beta_lre
        && svd_min_beta_lre >= ds.min_required_svd_beta_lre
        && refined_min_beta_lre >= goal;

    let report = NistReport {
        name: ds.name,
        nrows: ds.x.nrows(),
        ncols: ds.x.ncols(),
        cond_raw,
        cond_eq,
        qr_rank: qr.rank(),
        qr_min_beta_lre,
        qr_rstd_lre,
        qr_rstd,
        svd_min_beta_lre,
        svd_rstd_lre,
        svd_rstd,
        refined_min_beta_lre,
        refined_rstd_lre,
        refined_rstd,
        faer_cpqr_beta_lre,
        cert_rstd: ds.cert_rstd,
        passed: beta_ok && rstd_ok,
        note: ds.note,
    };
    Ok(Evaluation {
        report,
        qr_beta,
        svd_beta,
        refined_beta,
        faer_beta: beta_f,
    })
}

struct CenteredFit {
    mean: f64,
    sd: f64,
    beta: Col<f64>,
    original_beta: Vec<f64>,
    original_min_lre: f64,
    cond_z: f64,
    rstd_z: f64,
    rstd_z_lre: f64,
}

/// Substitute z = (x - mean) / sd in the small Filip polynomial by Horner's
/// rule. Descending updates retain both old coefficients for each new power.
fn original_coefficients(beta: &[f64], mean: f64, sd: f64) -> Result<Vec<f64>, String> {
    if beta.is_empty() || !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
        return Err("invalid centered polynomial or scale".into());
    }
    let mut q = vec![0.0; beta.len()];
    for (degree, &b) in beta.iter().rev().enumerate() {
        for k in (1..=degree).rev() {
            q[k] = (-mean).mul_add(q[k], q[k - 1]) / sd;
        }
        q[0] = (-mean / sd).mul_add(q[0], b);
    }
    if q.iter().any(|v| !v.is_finite()) {
        return Err("non-finite original polynomial coefficient".into());
    }
    Ok(q)
}

/// Centering changes the rounded design. Agreement with the certificate alone
/// does not measure solver error on the raw monomial matrix.
fn fit_filip_centered(ds: &NistDataset) -> Result<CenteredFit, String> {
    let m = ds.x.nrows();
    let xs: Vec<f64> = (0..m).map(|i| ds.x[(i, 1)]).collect();
    let mean = xs.iter().sum::<f64>() / (m as f64);
    let var = xs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (m as f64);
    let sd = var.sqrt();
    let zs: Vec<f64> = xs.iter().map(|&v| (v - mean) / sd).collect();
    let z_mat = poly_design(&zs, 10);

    let svd_z = ThinSvd::factor_thin(z_mat.as_ref())
        .map_err(|e| format!("Filip centered SVD failed: {e}"))?;
    let cond_z = svd_z.condition_number();
    let qr_z = ColPivQr::factor_equilibrated(z_mat.as_ref())
        .map_err(|e| format!("Filip centered QR failed: {e}"))?;
    let beta_z = qr_z
        .solve_ls(ds.y.as_ref())
        .map_err(|e| format!("Filip centered solve failed: {e}"))?;
    let rstd_z = residual_std(&z_mat, &ds.y, &beta_z)?;
    let rstd_lre = lre_digits(rstd_z, ds.cert_rstd);
    let original_beta = original_coefficients(beta_z.as_slice(), mean, sd)?;
    let original_min_lre = original_beta
        .iter()
        .zip(ds.cert_beta)
        .map(|(&value, &cert)| lre_digits(value, cert))
        .fold(15.0, f64::min);
    Ok(CenteredFit {
        mean,
        sd,
        beta: beta_z,
        original_beta,
        original_min_lre,
        cond_z,
        rstd_z,
        rstd_z_lre: rstd_lre,
    })
}

/// Append the exact inputs and outputs used by the NIST harness to --scipy.
pub(crate) fn append_nist(fixtures: &mut crate::scipy::Fixtures) -> Result<(), String> {
    for ds in datasets() {
        let fit = evaluate_dataset(&ds)?;
        fixtures.matrix(ds.x.as_ref());
        fixtures.vector(ds.y.as_slice());
        fixtures.vector(ds.cert_beta);
        fixtures.vector(fit.qr_beta.as_slice());
        fixtures.vector(fit.svd_beta.as_slice());
        fixtures.vector(fit.refined_beta.as_slice());
        fixtures.vector(fit.faer_beta.col_as_slice(0));
    }
    let centered = fit_filip_centered(&filip_dataset())?;
    fixtures.vector(&[centered.mean, centered.sd]);
    fixtures.vector(centered.beta.as_slice());
    fixtures.vector(&centered.original_beta);
    Ok(())
}

pub(crate) fn run_nist_smoke() -> Result<bool, String> {
    let datasets = [longley_dataset(), wampler1_dataset()];
    let mut all_ok = true;
    for ds in &datasets {
        let rep = evaluate_dataset(ds)?.report;
        println!(
            "  [{}] NIST {:<8} ({}x{}, kappa_raw={:.2e}, kappa_eq={:.2e}) QR beta={:.1}d SVD beta={:.1}d refined={:.1}d faer={:.1}d",
            if rep.passed { "PASS" } else { "FAIL" },
            rep.name,
            rep.nrows,
            rep.ncols,
            rep.cond_raw,
            rep.cond_eq,
            rep.qr_min_beta_lre,
            rep.svd_min_beta_lre,
            rep.refined_min_beta_lre,
            rep.faer_cpqr_beta_lre
        );
        all_ok &= rep.passed;
    }
    Ok(all_ok)
}

fn datasets() -> [NistDataset; 6] {
    [
        norris_dataset(),
        pontius_dataset(),
        longley_dataset(),
        wampler1_dataset(),
        wampler2_dataset(),
        filip_dataset(),
    ]
}

pub(crate) fn run_nist_suite() -> Result<Vec<NistReport>, String> {
    let datasets = datasets();
    println!("=== NIST StRD Linear Least Squares Oracles ===");
    println!(
        "{:<10} {:>6} {:>10} {:>10} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6}",
        "Dataset",
        "Shape",
        "kappa_raw",
        "kappa_eq",
        "Rank",
        "QR beta",
        "QR rstd",
        "SVD beta",
        "SVD rstd",
        "Ref beta",
        "Ref rstd",
        "faer QR",
        "State"
    );
    let mut reports = Vec::with_capacity(datasets.len());
    for ds in &datasets {
        let rep = evaluate_dataset(ds)?.report;
        let rstd = |value: f64, digits: f64| {
            if rep.cert_rstd == 0.0 {
                format!("{value:.1e}")
            } else {
                format!("{digits:.2} d")
            }
        };
        println!(
            "{:<10} {:>3}x{:<2} {:>10.2e} {:>10.2e} {:>2}/{:<2} {:>7.2} d {:>9} {:>7.2} d {:>9} {:>7.2} d {:>9} {:>7.2} d {:>6}  ({})",
            rep.name,
            rep.nrows,
            rep.ncols,
            rep.cond_raw,
            rep.cond_eq,
            rep.qr_rank,
            rep.ncols,
            rep.qr_min_beta_lre,
            rstd(rep.qr_rstd, rep.qr_rstd_lre),
            rep.svd_min_beta_lre,
            rstd(rep.svd_rstd, rep.svd_rstd_lre),
            rep.refined_min_beta_lre,
            rstd(rep.refined_rstd, rep.refined_rstd_lre),
            rep.faer_cpqr_beta_lre,
            if rep.passed { "PASS" } else { "FAIL" },
            rep.note
        );
        reports.push(rep);
    }
    let CenteredFit {
        cond_z,
        rstd_z,
        rstd_z_lre,
        original_min_lre,
        ..
    } = fit_filip_centered(&filip_dataset())?;
    println!(
        "  Filip centered QR z=(x-mean)/sd, kappa(Z)={cond_z:.2e}, original beta={original_min_lre:.2} d, centered rstd={rstd_z:.15e} ({rstd_z_lre:.2} d)"
    );
    if original_min_lre < 12.0 || rstd_z_lre < 12.0 {
        return Err("centered Filip fit below 12 certified digits".into());
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_coordinates_preserve_every_power() {
        // z = (x - 2) / 4, p(z) = 1 + 8z + 64z^3
        let q = [1.0, 8.0, 0.0, 64.0];
        assert_eq!(
            original_coefficients(&q, 2.0, 4.0),
            Ok(vec![-11.0, 14.0, -6.0, 1.0])
        );
        assert_eq!(original_coefficients(&[3.0], -1.0, 2.0), Ok(vec![3.0]));
        for sd in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(original_coefficients(&q, -1.0, sd).is_err());
        }
        assert!(original_coefficients(&[], 0.0, 1.0).is_err());
        assert!(original_coefficients(&[0.0, f64::MAX], 0.0, 0.5).is_err());
        assert!(original_coefficients(&[f64::NAN], 0.0, 1.0).is_err());
    }

    #[test]
    fn centered_filip_returns_all_eleven_certified_coefficients() {
        assert!(
            fit_filip_centered(&filip_dataset()).is_ok_and(|fit| fit.original_beta.len() == 11
                && fit.original_min_lre >= 12.0
                && fit.rstd_z_lre >= 12.0)
        );
    }
}
