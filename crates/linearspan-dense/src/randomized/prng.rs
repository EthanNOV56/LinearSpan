//! Stateless counter-based `Philox4x32-10` standard normal matrix generator.
//!
//! Produces `0`-ULP bit-for-bit identical $N(0, 1)$ test matrices across sequential and parallel
//! execution, operating systems, and SIMD instruction sets without external dependencies or
//! platform `libm` transcendental calls.
//!
//! - Counter PRNG: D. E. Shaw Research `Philox4x32-10` (Salmon et al., SC 2011).
//! - Inverse-CDF transform: exact 54-bit antithetic midpoint bijection into $[2^{-54}, 1 - 2^{-54}]$,
//!   pure IEEE-754 double-double artanh $\sqrt{-\ln p}$ (`fdlibm` constants), and Wichura (1988)
//!   Algorithm AS 241 rational approximations evaluated strictly with unfused `+ - * / sqrt`.

use std::sync::Mutex;

use linearspan_core::{MatMut, Par, execute_chunks};

const PHILOX_M0: u64 = 0xD251_1F53;
const PHILOX_M1: u64 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

const POW2_NEG54: f64 = f64::from_bits(0x3C90_0000_0000_0000); // 2^-54
const CENTRAL_ODD53_MIN: u64 = 1_351_079_888_211_149; // ceil(0.075 * 2^54)
const SQRT2_HALF_FRAC: u64 = 0x0006_A09E_667F_3BCD;
const R0_CONST: f64 = f64::from_bits(0x3FC7_1EB8_51EB_851F); // 0.180625
const R1_SHIFT: f64 = f64::from_bits(0x3FF9_9999_9999_999A); // 1.6

// fdlibm __ieee754_log bit-exact constants:
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
const LG1: f64 = f64::from_bits(0x3FE5_5555_5555_5593);
const LG2: f64 = f64::from_bits(0x3FD9_9999_9997_FA04);
const LG3: f64 = f64::from_bits(0x3FD2_4924_9422_9359);
const LG4: f64 = f64::from_bits(0x3FCC_71C5_1D8E_78AF);
const LG5: f64 = f64::from_bits(0x3FC7_4664_96CB_03DE);
const LG6: f64 = f64::from_bits(0x3FC3_9A09_D078_C69F);
const LG7: f64 = f64::from_bits(0x3FC2_F112_DF3E_5244);

// Wichura (1988) Algorithm AS 241 bit-exact rational coefficients:
const A0: [f64; 8] = [
    f64::from_bits(0x400B_18D9_1E9E_EF75),
    f64::from_bits(0x4060_A488_8B1A_436E),
    f64::from_bits(0x409E_CE5D_2213_C0CC),
    f64::from_bits(0x40CA_D1D8_CD4E_E71D),
    f64::from_bits(0x40E6_6C3E_869B_752A),
    f64::from_bits(0x40F0_6C1C_55B7_8F20),
    f64::from_bits(0x40E0_52D2_6B2E_45E4),
    f64::from_bits(0x40A3_9A29_6F7D_925E),
];
const B0: [f64; 8] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x4045_281B_386E_1AB5),
    f64::from_bits(0x4085_797E_FDC8_B3F7),
    f64::from_bits(0x40B5_1232_2E75_C89F),
    f64::from_bits(0x40D4_B772_D5D6_5266),
    f64::from_bits(0x40E3_317C_AA64_F4BE),
    f64::from_bits(0x40DC_0E45_7CB1_AE76),
    f64::from_bits(0x40B4_6A7E_CA98_4B69),
];
const C1: [f64; 8] = [
    f64::from_bits(0x3FF6_C665_FDE9_526A),
    f64::from_bits(0x4012_8577_48CA_B19B),
    f64::from_bits(0x4017_13F7_1462_256A),
    f64::from_bits(0x400D_2ECB_1A3D_02C4),
    f64::from_bits(0x3FF4_53CC_0853_75B2),
    f64::from_bits(0x3FCE_F2AB_B9B8_5C37),
    f64::from_bits(0x3F97_44EB_6C45_EC67),
    f64::from_bits(0x3F49_615A_C0B7_ACE9),
];
const D1: [f64; 8] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x4000_6CEF_BB46_A449),
    f64::from_bits(0x3FFA_D278_E652_6633),
    f64::from_bits(0x3FE6_1292_F233_85C9),
    f64::from_bits(0x3FC2_F512_3394_F040),
    f64::from_bits(0x3F8F_207A_7EAB_17BF),
    f64::from_bits(0x3F41_F18C_BFDF_2728),
    f64::from_bits(0x3E12_0D3F_6864_39E4),
];
const E2: [f64; 8] = [
    f64::from_bits(0x401A_A1B1_C13E_E526),
    f64::from_bits(0x4015_DAEA_6E87_5003),
    f64::from_bits(0x3FFC_8EA6_461F_A445),
    f64::from_bits(0x3FD2_FAD9_3152_55CF),
    f64::from_bits(0x3F9B_2B41_193B_4EE7),
    f64::from_bits(0x3F54_5C19_0842_5345),
    f64::from_bits(0x3EFC_6EC6_CC59_E02A),
    f64::from_bits(0x3E8A_FB74_D693_BF93),
];
const F2: [f64; 8] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x3FE3_31D3_4FC7_D77F),
    f64::from_bits(0x3FC1_86EB_1834_43FB),
    f64::from_bits(0x3F8E_76F9_3215_462A),
    f64::from_bits(0x3F49_C8BC_979D_C5D7),
    f64::from_bits(0x3EF3_5C2C_4963_74BF),
    f64::from_bits(0x3E83_1446_F740_B9E0),
    f64::from_bits(0x3CE2_69BF_F1F8_C190),
];

const MAX_PRNG_PARTS: usize = if cfg!(miri) { 4 } else { 16 };
const PAR_FILL_MIN_ELEMS: usize = 16_384;

/// Evaluate the 10-round `Philox4x32-10` counter-based bijection.
#[inline]
pub(super) fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        if round > 0 {
            key[0] = key[0].wrapping_add(PHILOX_W0);
            key[1] = key[1].wrapping_add(PHILOX_W1);
        }
        let p0 = PHILOX_M0 * u64::from(ctr[0]);
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let p1 = PHILOX_M1 * u64::from(ctr[2]);
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
    }
    ctr
}

/// Strictly unfused IEEE-754 Horner evaluation of a degree-7 polynomial.
#[inline(always)]
fn eval_poly8(c: &[f64; 8], x: f64) -> f64 {
    let mut acc = c[7];
    let mut i = 7;
    while i > 0 {
        i -= 1;
        acc = acc * x + c[i];
    }
    acc
}

/// Pure unfused IEEE-754 `+ - * / sqrt` evaluation of `sqrt(-ln(p))` for normal `p in [2^-54, 0.075)`.
#[inline]
fn pure_sqrt_neg_ln(p: f64) -> f64 {
    let bits = p.to_bits();
    let biased = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    let (m, k) = if frac >= SQRT2_HALF_FRAC {
        (f64::from_bits((1022_u64 << 52) | frac), (biased - 1023) + 1)
    } else {
        (f64::from_bits((1023_u64 << 52) | frac), biased - 1023)
    };
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (LG2 + w * (LG4 + w * LG6));
    let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    let r_poly = t2 + t1;
    let hfsq = 0.5 * f * f;
    let dk = f64::from(-k);
    let hi_part = dk * LN2_HI;
    let lo_part = (dk * LN2_LO - s * (hfsq + r_poly)) + (hfsq - f);
    let nl_hi = hi_part + lo_part;
    let nl_lo = lo_part - (nl_hi - hi_part);
    let r0 = nl_hi.sqrt();
    r0 + nl_lo / (2.0 * r0)
}

/// Convert a uniform 64-bit word into an exact, rejection-free $N(0, 1)$ draw using strictly
/// unfused IEEE-754 arithmetic (never wrapped in `with_fma`).
#[inline]
pub(super) fn u64_to_standard_normal(raw: u64) -> f64 {
    let u53 = raw >> 11;
    let (sign_bit, odd53) = if u53 < (1_u64 << 52) {
        (1_u64 << 63, (u53 << 1) | 1)
    } else {
        let mirror = ((1_u64 << 53) - 1) - u53;
        (0_u64, (mirror << 1) | 1)
    };
    let mag = if odd53 >= CENTRAL_ODD53_MIN {
        let q_abs = ((1_u64 << 53) - odd53) as f64 * POW2_NEG54;
        let r = R0_CONST - q_abs * q_abs;
        q_abs * (eval_poly8(&A0, r) / eval_poly8(&B0, r))
    } else {
        let p = (odd53 as f64) * POW2_NEG54;
        let r = pure_sqrt_neg_ln(p);
        if r <= 5.0 {
            let s = r - R1_SHIFT;
            eval_poly8(&C1, s) / eval_poly8(&D1, s)
        } else {
            let s = r - 5.0;
            eval_poly8(&E2, s) / eval_poly8(&F2, s)
        }
    };
    f64::from_bits(mag.to_bits() ^ sign_bit)
}

fn fill_col_range(
    slice: &mut [f64],
    nrows: usize,
    start_col: usize,
    num_cols: usize,
    key: [u32; 2],
) {
    for col_off in 0..num_cols {
        let col64 = (start_col + col_off) as u64;
        let col_lo = col64 as u32;
        let col_hi = (col64 >> 32) as u32;
        let col_data = &mut slice[col_off * nrows..(col_off + 1) * nrows];
        let mut row = 0_usize;
        while row < nrows {
            let pair_row = (row / 2) as u64;
            let ctr = [pair_row as u32, (pair_row >> 32) as u32, col_lo, col_hi];
            let [o0, o1, o2, o3] = philox4x32_10(ctr, key);
            let w0 = u64::from(o0) | (u64::from(o1) << 32);
            col_data[row] = u64_to_standard_normal(w0);
            if row + 1 < nrows {
                let w1 = u64::from(o2) | (u64::from(o3) << 32);
                col_data[row + 1] = u64_to_standard_normal(w1);
            }
            row += 2;
        }
    }
}

/// Fill `out` with coordinate-indexed $N(0, 1)$ entries seeded by `seed`.
///
/// Output bits are strictly invariant to thread count, chunk boundaries, and matrix layout.
pub(super) fn fill_standard_normal_mat(mut out: MatMut<'_, f64>, seed: u64, par: Par) {
    let (nrows, ncols) = out.shape();
    if nrows == 0 || ncols == 0 {
        return;
    }
    let key = [seed as u32, (seed >> 32) as u32];
    if let Some(flat) = out.try_as_col_major_slice_mut() {
        let budget = par.partition_budget();
        if nrows.saturating_mul(ncols) >= PAR_FILL_MIN_ELEMS && ncols >= 2 && budget > 1 {
            let parts = budget.min(MAX_PRNG_PARTS).min(ncols);
            let mut slots: [Mutex<(&mut [f64], usize)>; MAX_PRNG_PARTS] =
                [const { Mutex::new((&mut [], 0)) }; MAX_PRNG_PARTS];
            let base = ncols / parts;
            let rem = ncols % parts;
            let mut tail = flat;
            let mut col0 = 0_usize;
            for (idx, slot) in slots.iter_mut().take(parts).enumerate() {
                let width = base + usize::from(idx < rem);
                let (part, next) = tail.split_at_mut(width * nrows);
                *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = (part, col0);
                tail = next;
                col0 += width;
            }
            execute_chunks(par, parts, 1, |start, end| {
                for slot in &slots[start..end] {
                    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                    let (chunk, start_col) = &mut *guard;
                    let width = chunk.len() / nrows;
                    fill_col_range(chunk, nrows, *start_col, width, key);
                }
            });
        } else {
            fill_col_range(flat, nrows, 0, ncols, key);
        }
        return;
    }

    for col in 0..ncols {
        let col64 = col as u64;
        let col_lo = col64 as u32;
        let col_hi = (col64 >> 32) as u32;
        let mut row = 0_usize;
        while row < nrows {
            let pair_row = (row / 2) as u64;
            let ctr = [pair_row as u32, (pair_row >> 32) as u32, col_lo, col_hi];
            let [o0, o1, o2, o3] = philox4x32_10(ctr, key);
            let w0 = u64::from(o0) | (u64::from(o1) << 32);
            out[(row, col)] = u64_to_standard_normal(w0);
            if row + 1 < nrows {
                let w1 = u64::from(o2) | (u64::from(o3) << 32);
                out[(row + 1, col)] = u64_to_standard_normal(w1);
            }
            row += 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, Par};

    use super::{
        CENTRAL_ODD53_MIN, fill_standard_normal_mat, philox4x32_10, u64_to_standard_normal,
    };

    #[test]
    fn philox4x32_10_official_random123_kats() {
        assert_eq!(
            philox4x32_10([0, 0, 0, 0], [0, 0]),
            [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]
        );
        assert_eq!(
            philox4x32_10([0xFFFF_FFFF; 4], [0xFFFF_FFFF; 2]),
            [0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD]
        );
        assert_eq!(
            philox4x32_10(
                [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344],
                [0xA409_3822, 0x299F_31D0]
            ),
            [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1]
        );
    }

    #[test]
    fn standard_normal_seed42_4x2_bit_exact_kats() {
        let mut omega = Mat::<f64>::zeros(4, 2);
        fill_standard_normal_mat(omega.as_mut(), 42, Par::Seq);

        let expected: [[u64; 4]; 2] = [
            [
                0xBFB4_2DC6_5CE0_FF8B,
                0xBFDA_3F4A_5B3E_5028,
                0xBFDC_ACA1_D20E_D487,
                0xBFBD_6141_2D6E_26A2,
            ],
            [
                0xBFF2_4F0C_571F_777C,
                0x3FE1_DBF9_5F4A_6141,
                0x4003_16DB_BA6B_D6EB,
                0xBFE8_1990_225F_2CCC,
            ],
        ];
        for (col, col_bits) in expected.iter().enumerate() {
            for (row, &bits) in col_bits.iter().enumerate() {
                assert_eq!(
                    omega[(row, col)].to_bits(),
                    bits,
                    "seed=42 KAT mismatch at ({row}, {col}): got {:#018x}, expected {bits:#018x}",
                    omega[(row, col)].to_bits()
                );
            }
        }
    }

    #[test]
    fn u64_to_standard_normal_endpoints_monotonicity_and_antithetic_symmetry() {
        let max_u53 = (1_u64 << 53) - 1;
        let central_u53 = CENTRAL_ODD53_MIN >> 1;
        let probe_u53: [u64; 14] = [
            0,
            1,
            2,
            1_000,
            1_000_000_000,
            central_u53.saturating_sub(2),
            central_u53.saturating_sub(1),
            central_u53,
            central_u53 + 1,
            (1_u64 << 52) - 2,
            (1_u64 << 52) - 1,
            1_u64 << 52,
            max_u53 - 1,
            max_u53,
        ];
        let mut prev = f64::NEG_INFINITY;
        for &u53 in &probe_u53 {
            let z = u64_to_standard_normal(u53 << 11);
            assert!(z.is_finite(), "non-finite draw at u53={u53}");
            assert!(z >= prev, "non-monotonic draw at u53={u53}: {z} < {prev}");
            prev = z;

            let mirror = max_u53 - u53;
            let z_mirror = u64_to_standard_normal(mirror << 11);
            assert_eq!(
                z.to_bits(),
                (-z_mirror).to_bits(),
                "antithetic symmetry violated at u53={u53}"
            );
        }
        let z_min = u64_to_standard_normal(0);
        let z_max = u64_to_standard_normal(u64::MAX);
        assert!(z_min < -8.29 && z_min > -8.30, "unexpected z_min={z_min}");
        assert!(z_max > 8.29 && z_max < 8.30, "unexpected z_max={z_max}");
    }

    #[test]
    fn fill_standard_normal_seq_par_and_layout_zero_ulp_parity() {
        for &(nrows, ncols) in &[(257, 19), (513, 64)] {
            let mut seq = Mat::<f64>::zeros(nrows, ncols);
            let mut par = Mat::<f64>::zeros(nrows, ncols);
            let mut row_major = Mat::<f64>::zeros_row_major(nrows, ncols);
            fill_standard_normal_mat(seq.as_mut(), 2025, Par::Seq);
            fill_standard_normal_mat(par.as_mut(), 2025, Par::Threads(4));
            fill_standard_normal_mat(row_major.as_mut(), 2025, Par::Threads(4));
            for col in 0..ncols {
                for row in 0..nrows {
                    assert_eq!(
                        seq[(row, col)].to_bits(),
                        par[(row, col)].to_bits(),
                        "1T != 4T at ({row}, {col}) for {nrows}x{ncols}"
                    );
                    assert_eq!(
                        seq[(row, col)].to_bits(),
                        row_major[(row, col)].to_bits(),
                        "ColMajor != RowMajor at ({row}, {col}) for {nrows}x{ncols}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn fill_standard_normal_empirical_moments() {
        let mut omega = Mat::<f64>::zeros(512, 128);
        fill_standard_normal_mat(omega.as_mut(), 42, Par::Seq);
        let slice = omega.as_ref().as_storage_slice();
        let n = slice.len() as f64;
        let mean = slice.iter().sum::<f64>() / n;
        let m2 = slice.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
        let m3 = slice.iter().map(|&x| (x - mean).powi(3)).sum::<f64>() / n;
        let m4 = slice.iter().map(|&x| (x - mean).powi(4)).sum::<f64>() / n;
        let skew = m3 / m2.powf(1.5);
        let excess_kurt = m4 / (m2 * m2) - 3.0;
        assert!(mean.abs() < 0.02, "mean={mean}");
        assert!((m2 - 1.0).abs() < 0.02, "var={m2}");
        assert!(skew.abs() < 0.05, "skew={skew}");
        assert!(excess_kurt.abs() < 0.1, "excess_kurt={excess_kurt}");
    }
}
