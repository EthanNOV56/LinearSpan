//! Differential SIMD-vs-scalar parity matrix across `linearspan-blas` Level-1/2/3,
//! tile-transpose, and elementwise matrix kernels (GitHub issue #28).
//!
//! Covers tail lengths (`0..=65`), unaligned slice offsets, padded and non-unit strided
//! matrix views, extreme scales (`1e-308` subnormals to `1e308`), and special IEEE-754
//! values (`+0.0`, `-0.0`, subnormals, `±Inf`, `NaN`). Compiles and runs identically
//! under both default `simd` and `--no-default-features`.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    reason = "integration test fixtures have statically valid shapes and finite inputs"
)]

use linearspan_blas::{
    argmax_abs, axpy, dot, dot_f32, gemm, gemm_into, gemmt_lower_into, gemmt_lower_into_with_frame,
    gemmt_upper_into, gemmt_upper_into_with_frame, gemmt_workspace_bytes, gemv, gemv_into, gemv_t,
    gemv_t_into, gram_xtwx_into, gram_xtx_into, hadamard_mul_into, l1d_tile_row_stride,
    mat_add_into, mat_axpy_in_place, mat_scal_in_place, mat_sub_into, scal, scale_into, syrk_into,
    transpose_tile_col_to_row, transpose_tile_col_to_row_widening, transpose_tile_row_to_col,
    transpose_tile_row_to_col_widening, trmm_lower_left_in_place, trmm_lower_left_into,
    trmm_lower_lower_in_place, trmm_lower_lower_into, trmm_lower_t_right_in_place,
    trmm_lower_t_right_into, trsm_lower_left_in_place, trsm_lower_t_left_in_place,
    trsm_lower_t_right_in_place, trsm_unit_lower_left_in_place, trsm_upper_left_in_place,
    trsm_upper_right_in_place, trsm_upper_t_left_in_place, vec_add_in_place, vec_add_into,
    vec_sub_in_place, vec_sub_into, widen_f32_to_f64, xpby,
};
use linearspan_core::exact::sum_triple_products;
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace};

const TAIL_LENS: [usize; 18] = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
];
const UNALIGNED_OFFSETS: [usize; 3] = [0, 1, 3];
const SENTINEL_F64_BITS: u64 = 0x7ff8_cafe_babe_0123;
const SENTINEL_F32_BITS: u32 = 0x7fc0_cafe;
const SUBNORMAL_F64: f64 = f64::from_bits(1);
const SUBNORMAL_F32: f32 = f32::from_bits(1);

#[derive(Clone, Copy, Debug)]
enum Layout {
    ColMajor,
    RowMajor,
    PaddedColMajor,
    PaddedRowMajor,
    GeneralStrided,
}

const ALL_LAYOUTS: [Layout; 5] = [
    Layout::ColMajor,
    Layout::RowMajor,
    Layout::PaddedColMajor,
    Layout::PaddedRowMajor,
    Layout::GeneralStrided,
];

#[derive(Debug)]
struct StridedBuf<T> {
    data: Vec<T>,
    offset: usize,
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
    sentinel: T,
}

impl StridedBuf<f64> {
    fn from_fn(
        nrows: usize,
        ncols: usize,
        layout: Layout,
        offset: usize,
        mut f: impl FnMut(usize, usize) -> f64,
    ) -> Self {
        let sentinel = f64::from_bits(SENTINEL_F64_BITS);
        let (row_stride, col_stride, body_len) = layout_strides(nrows, ncols, layout);
        let guard_tail = if offset > 0
            || matches!(
                layout,
                Layout::PaddedColMajor | Layout::PaddedRowMajor | Layout::GeneralStrided
            ) {
            2
        } else {
            0
        };
        let mut data = vec![sentinel; offset + body_len + guard_tail];
        for i in 0..nrows {
            for j in 0..ncols {
                data[offset + i * row_stride + j * col_stride] = f(i, j);
            }
        }
        Self {
            data,
            offset,
            nrows,
            ncols,
            row_stride,
            col_stride,
            sentinel,
        }
    }

    fn as_ref(&self) -> MatRef<'_, f64> {
        MatRef::from_strided_slice(
            &self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn as_mut(&mut self) -> MatMut<'_, f64> {
        MatMut::from_strided_slice_mut(
            &mut self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        self.data[self.offset + i * self.row_stride + j * self.col_stride]
    }

    fn assert_sentinels_intact(&self, ctx: &str) {
        let mut active = vec![false; self.data.len()];
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                active[self.offset + i * self.row_stride + j * self.col_stride] = true;
            }
        }
        for (idx, (&v, &is_active)) in self.data.iter().zip(active.iter()).enumerate() {
            if !is_active {
                assert_eq!(
                    v.to_bits(),
                    self.sentinel.to_bits(),
                    "{ctx}: guard/padding clobbered at flat idx {idx}"
                );
            }
        }
    }
}

impl StridedBuf<f32> {
    fn from_fn(
        nrows: usize,
        ncols: usize,
        layout: Layout,
        offset: usize,
        mut f: impl FnMut(usize, usize) -> f32,
    ) -> Self {
        let sentinel = f32::from_bits(SENTINEL_F32_BITS);
        let (row_stride, col_stride, body_len) = layout_strides(nrows, ncols, layout);
        let guard_tail = if offset > 0
            || matches!(
                layout,
                Layout::PaddedColMajor | Layout::PaddedRowMajor | Layout::GeneralStrided
            ) {
            2
        } else {
            0
        };
        let mut data = vec![sentinel; offset + body_len + guard_tail];
        for i in 0..nrows {
            for j in 0..ncols {
                data[offset + i * row_stride + j * col_stride] = f(i, j);
            }
        }
        Self {
            data,
            offset,
            nrows,
            ncols,
            row_stride,
            col_stride,
            sentinel,
        }
    }

    fn as_ref(&self) -> MatRef<'_, f32> {
        MatRef::from_strided_slice(
            &self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn as_mut(&mut self) -> MatMut<'_, f32> {
        MatMut::from_strided_slice_mut(
            &mut self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn get(&self, i: usize, j: usize) -> f32 {
        self.data[self.offset + i * self.row_stride + j * self.col_stride]
    }

    fn assert_sentinels_intact(&self, ctx: &str) {
        let mut active = vec![false; self.data.len()];
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                active[self.offset + i * self.row_stride + j * self.col_stride] = true;
            }
        }
        for (idx, (&v, &is_active)) in self.data.iter().zip(active.iter()).enumerate() {
            if !is_active {
                assert_eq!(
                    v.to_bits(),
                    self.sentinel.to_bits(),
                    "{ctx}: f32 guard/padding clobbered at flat idx {idx}"
                );
            }
        }
    }
}

fn layout_strides(nrows: usize, ncols: usize, layout: Layout) -> (usize, usize, usize) {
    match layout {
        Layout::ColMajor => {
            let ld = nrows.max(1);
            (1, ld, ld * ncols)
        }
        Layout::RowMajor => {
            let ld = ncols.max(1);
            (ld, 1, ld * nrows)
        }
        Layout::PaddedColMajor => {
            let ld = nrows.max(1) + 3;
            (1, ld, ld * ncols)
        }
        Layout::PaddedRowMajor => {
            let ld = l1d_tile_row_stride(ncols.max(1)) + 3;
            (ld, 1, ld * nrows)
        }
        Layout::GeneralStrided => {
            let rs = 2;
            let cs = nrows.max(1) * rs + 3;
            let body = if nrows == 0 || ncols == 0 {
                0
            } else {
                (nrows - 1) * rs + (ncols - 1) * cs + 1
            };
            (rs, cs, body)
        }
    }
}

/// Deterministic well-spread finite `f64` generator with non-trivial mantissa bits.
fn gen_f64(seed: usize) -> f64 {
    let mut x = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    x ^= x >> 30;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let frac = ((x >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
    (frac * 2.0 - 1.0) * 3.125
}

fn gen_f32(seed: usize) -> f32 {
    gen_f64(seed) as f32
}

fn padded_vec_f64(n: usize, offset: usize, mut f: impl FnMut(usize) -> f64) -> Vec<f64> {
    let sentinel = f64::from_bits(SENTINEL_F64_BITS);
    let mut buf = vec![sentinel; offset + n + 2];
    for i in 0..n {
        buf[offset + i] = f(i);
    }
    buf
}

fn padded_vec_f32(n: usize, offset: usize, mut f: impl FnMut(usize) -> f32) -> Vec<f32> {
    let sentinel = f32::from_bits(SENTINEL_F32_BITS);
    let mut buf = vec![sentinel; offset + n + 2];
    for i in 0..n {
        buf[offset + i] = f(i);
    }
    buf
}

fn assert_vec_guards_f64(buf: &[f64], offset: usize, n: usize, ctx: &str) {
    for &v in &buf[..offset] {
        assert_eq!(
            v.to_bits(),
            SENTINEL_F64_BITS,
            "{ctx}: leading guard clobbered"
        );
    }
    for &v in &buf[offset + n..] {
        assert_eq!(
            v.to_bits(),
            SENTINEL_F64_BITS,
            "{ctx}: trailing guard clobbered"
        );
    }
}

fn assert_bits_eq(got: f64, expected: f64, ctx: &str) {
    assert_eq!(
        got.to_bits(),
        expected.to_bits(),
        "{ctx}: got={got:e} ({:#018x}), expected={expected:e} ({:#018x})",
        got.to_bits(),
        expected.to_bits()
    );
}

fn assert_slice_bits_eq(got: &[f64], expected: &[f64], ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{ctx}[{i}]: got={g:e} ({:#018x}), expected={e:e} ({:#018x})",
            g.to_bits(),
            e.to_bits()
        );
    }
}

fn assert_close(got: f64, reference: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && reference.is_finite(),
        "{ctx}: non-finite comparison got={got:e}, ref={reference:e}"
    );
    let diff = (got - reference).abs();
    assert!(
        diff <= tol,
        "{ctx}: got={got:e}, ref={reference:e}, diff={diff:e} > tol={tol:e}"
    );
}

// ============================================================================
// Pure-safe scalar reference oracles
// ============================================================================

fn ref_dot_4way(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let end = (a.len() / 4) * 4;
    let mut i = 0;
    while i < end {
        s[0] = a[i].mul_add(b[i], s[0]);
        s[1] = a[i + 1].mul_add(b[i + 1], s[1]);
        s[2] = a[i + 2].mul_add(b[i + 2], s[2]);
        s[3] = a[i + 3].mul_add(b[i + 3], s[3]);
        i += 4;
    }
    let mut tail = 0.0_f64;
    for k in end..a.len() {
        tail = a[k].mul_add(b[k], tail);
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + tail
}

fn ref_dot_blocked_512(a: &[f64], b: &[f64]) -> f64 {
    const BLOCK: usize = 512;
    const LANES: usize = 16;

    let mut levels = [0.0_f64; usize::BITS as usize];
    let mut count = 0_usize;

    let mut offset = 0;
    while offset < a.len() {
        let len = (a.len() - offset).min(BLOCK);
        let mut sums = [0.0_f64; LANES];
        for idx in 0..len {
            let lane = idx % LANES;
            sums[lane] = a[offset + idx].mul_add(b[offset + idx], sums[lane]);
        }
        let mut l4 = [0.0_f64; 4];
        for k in 0..4 {
            l4[k] = (sums[k] + sums[k + 4]) + (sums[k + 8] + sums[k + 12]);
        }
        let mut val = (l4[0] + l4[1]) + (l4[2] + l4[3]);

        let level = count.trailing_ones() as usize;
        for &left in &levels[..level] {
            val += left;
        }
        levels[level] = val;
        count += 1;
        offset += len;
    }

    let mut n = count;
    let mut total = levels[n.trailing_zeros() as usize];
    n &= n - 1;
    while n != 0 {
        total += levels[n.trailing_zeros() as usize];
        n &= n - 1;
    }
    total
}

fn ref_dot_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0.0_f64; 4];
    let end = (a.len() / 4) * 4;
    let mut i = 0;
    while i < end {
        s[0] += f64::from(a[i]) * f64::from(b[i]);
        s[1] += f64::from(a[i + 1]) * f64::from(b[i + 1]);
        s[2] += f64::from(a[i + 2]) * f64::from(b[i + 2]);
        s[3] += f64::from(a[i + 3]) * f64::from(b[i + 3]);
        i += 4;
    }
    let mut tail = 0.0_f64;
    for k in end..a.len() {
        tail += f64::from(a[k]) * f64::from(b[k]);
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + tail
}

fn ref_gemv(
    beta: f64,
    y0: &[f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
    transpose: bool,
) -> (Vec<f64>, Vec<f64>) {
    let (m, n) = if transpose {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    let mut out = vec![0.0; m];
    let mut cond = vec![0.0; m];
    for i in 0..m {
        let mut acc = 0.0_f64;
        let mut abs_acc = 0.0_f64;
        for (j, &xj) in x.iter().enumerate().take(n) {
            let aij = if transpose { a[(j, i)] } else { a[(i, j)] };
            acc = aij.mul_add(xj, acc);
            abs_acc += (aij * xj).abs();
        }
        let base = if beta == 0.0 { 0.0 } else { beta * y0[i] };
        out[i] = alpha.mul_add(acc, base);
        cond[i] = alpha.abs() * abs_acc + base.abs();
    }
    (out, cond)
}

fn ref_gemm(
    beta: f64,
    c0: MatRef<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> (Mat<f64>, Mat<f64>) {
    let (m, n, k) = (a.nrows(), b.ncols(), a.ncols());
    let mut out = Mat::<f64>::zeros(m, n);
    let mut cond = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0.0_f64;
            let mut abs_acc = 0.0_f64;
            for p in 0..k {
                let aip = a[(i, p)];
                let bpj = b[(p, j)];
                acc = aip.mul_add(bpj, acc);
                abs_acc += (aip * bpj).abs();
            }
            let base = if beta == 0.0 { 0.0 } else { beta * c0[(i, j)] };
            out[(i, j)] = alpha.mul_add(acc, base);
            cond[(i, j)] = alpha.abs() * abs_acc + base.abs();
        }
    }
    (out, cond)
}

fn ref_syrk(
    beta: f64,
    c0: MatRef<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
) -> (Mat<f64>, Mat<f64>) {
    let (n, k) = (a.nrows(), a.ncols());
    let mut out = Mat::<f64>::zeros(n, n);
    let mut cond = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let mut acc = 0.0_f64;
            let mut abs_acc = 0.0_f64;
            for p in 0..k {
                let aip = a[(i, p)];
                let ajp = a[(j, p)];
                acc = aip.mul_add(ajp, acc);
                abs_acc += (aip * ajp).abs();
            }
            let base = if beta == 0.0 { 0.0 } else { beta * c0[(i, j)] };
            out[(i, j)] = alpha.mul_add(acc, base);
            cond[(i, j)] = alpha.abs() * abs_acc + base.abs();
        }
    }
    (out, cond)
}

fn ref_trsm_lower_left(l: MatRef<'_, f64>, unit: bool, b: MatRef<'_, f64>) -> Mat<f64> {
    let (n, nrhs) = (b.nrows(), b.ncols());
    let mut x = Mat::from_fn(n, nrhs, |i, j| b[(i, j)]);
    for j in 0..nrhs {
        for i in 0..n {
            let mut sum = x[(i, j)];
            for k in 0..i {
                sum = (-l[(i, k)]).mul_add(x[(k, j)], sum);
            }
            x[(i, j)] = if unit { sum } else { sum / l[(i, i)] };
        }
    }
    x
}

fn ref_trsm_lower_t_left(l: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let (n, nrhs) = (b.nrows(), b.ncols());
    let mut x = Mat::from_fn(n, nrhs, |i, j| b[(i, j)]);
    for j in 0..nrhs {
        for i in (0..n).rev() {
            let mut sum = x[(i, j)];
            for k in (i + 1)..n {
                sum = (-l[(k, i)]).mul_add(x[(k, j)], sum);
            }
            x[(i, j)] = sum / l[(i, i)];
        }
    }
    x
}

fn ref_trsm_upper_left(u: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let (n, nrhs) = (b.nrows(), b.ncols());
    let mut x = Mat::from_fn(n, nrhs, |i, j| b[(i, j)]);
    for j in 0..nrhs {
        for i in (0..n).rev() {
            let mut sum = x[(i, j)];
            for k in (i + 1)..n {
                sum = (-u[(i, k)]).mul_add(x[(k, j)], sum);
            }
            x[(i, j)] = sum / u[(i, i)];
        }
    }
    x
}

fn ref_trsm_upper_t_left(u: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let (n, nrhs) = (b.nrows(), b.ncols());
    let mut x = Mat::from_fn(n, nrhs, |i, j| b[(i, j)]);
    for j in 0..nrhs {
        for i in 0..n {
            let mut sum = x[(i, j)];
            for k in 0..i {
                sum = (-u[(k, i)]).mul_add(x[(k, j)], sum);
            }
            x[(i, j)] = sum / u[(i, i)];
        }
    }
    x
}

fn ref_trsm_lower_t_right(l: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    // X * L^T = B
    let (m, n) = (b.nrows(), b.ncols());
    let mut x = Mat::from_fn(m, n, |i, j| b[(i, j)]);
    for i in 0..m {
        for j in 0..n {
            let mut sum = x[(i, j)];
            for k in 0..j {
                sum = (-x[(i, k)]).mul_add(l[(j, k)], sum);
            }
            x[(i, j)] = sum / l[(j, j)];
        }
    }
    x
}

fn ref_trsm_upper_right(u: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    // X * U = B
    let (m, n) = (b.nrows(), b.ncols());
    let mut x = Mat::from_fn(m, n, |i, j| b[(i, j)]);
    for i in 0..m {
        for j in 0..n {
            let mut sum = x[(i, j)];
            for k in 0..j {
                sum = (-x[(i, k)]).mul_add(u[(k, j)], sum);
            }
            x[(i, j)] = sum / u[(j, j)];
        }
    }
    x
}

fn ref_trmm_lower_left(l: MatRef<'_, f64>, z: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let (m, n) = (z.nrows(), z.ncols());
    let mut out = Mat::<f64>::zeros(m, n);
    let mut cond = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0.0_f64;
            let mut abs_acc = 0.0_f64;
            for k in 0..=i {
                acc = l[(i, k)].mul_add(z[(k, j)], acc);
                abs_acc += (l[(i, k)] * z[(k, j)]).abs();
            }
            out[(i, j)] = acc;
            cond[(i, j)] = abs_acc;
        }
    }
    (out, cond)
}

fn ref_trmm_lower_t_right(z: MatRef<'_, f64>, l: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let (m, n) = (z.nrows(), z.ncols());
    let mut out = Mat::<f64>::zeros(m, n);
    let mut cond = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0.0_f64;
            let mut abs_acc = 0.0_f64;
            for k in 0..=j {
                acc = z[(i, k)].mul_add(l[(j, k)], acc);
                abs_acc += (z[(i, k)] * l[(j, k)]).abs();
            }
            out[(i, j)] = acc;
            cond[(i, j)] = abs_acc;
        }
    }
    (out, cond)
}

fn ref_trmm_lower_lower(l1: MatRef<'_, f64>, l2: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let n = l1.nrows();
    let mut out = Mat::<f64>::zeros(n, n);
    let mut cond = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let mut acc = 0.0_f64;
            let mut abs_acc = 0.0_f64;
            for k in j..=i {
                acc = l1[(i, k)].mul_add(l2[(k, j)], acc);
                abs_acc += (l1[(i, k)] * l2[(k, j)]).abs();
            }
            out[(i, j)] = acc;
            cond[(i, j)] = abs_acc;
        }
    }
    (out, cond)
}

// ============================================================================
// 1. BLAS-1: dot & dot_f32
// ============================================================================

#[test]
fn blas1_dot_parity_tails_unaligned_long_extreme_and_special() {
    for &n in &TAIL_LENS {
        for &off in &UNALIGNED_OFFSETS {
            let a_buf = padded_vec_f64(n, off, |i| gen_f64(i * 13 + n * 7 + 1));
            let b_buf = padded_vec_f64(n, off, |i| gen_f64(i * 19 + n * 5 + 3));
            let a = &a_buf[off..off + n];
            let b = &b_buf[off..off + n];

            let got = dot(a, b).unwrap();
            let expected = ref_dot_4way(a, b);
            assert_bits_eq(got, expected, &format!("dot n={n} off={off}"));
        }
    }

    // Long slices (>= 512) use fixed 16-lane blocked DotTree independent of SIMD/alignment.
    for &n in &[512_usize, 513, 515, 1024, 1025] {
        for &off in &[0_usize, 1] {
            let a_buf = padded_vec_f64(n, off, |i| 1.0 + 0.01 * gen_f64(i + 17));
            let b_buf = padded_vec_f64(n, off, |i| 1.0 + 0.01 * gen_f64(i + 97));
            let a = &a_buf[off..off + n];
            let b = &b_buf[off..off + n];

            let got = dot(a, b).unwrap();
            let expected = ref_dot_blocked_512(a, b);
            assert_bits_eq(got, expected, &format!("long dot n={n} off={off}"));
        }
    }

    // Extreme scales: subnormals (1e-308), near-MAX (1e308), cancelling overflow, exact retry.
    let sub_a = [1.0e-308, 2.0e-308, SUBNORMAL_F64, -1.0e-308, 3.0e-308];
    let sub_b = [1.0, 0.5, 2.0, 1.0, 0.25];
    assert_bits_eq(
        dot(&sub_a, &sub_b).unwrap(),
        ref_dot_4way(&sub_a, &sub_b),
        "dot subnormal 1e-308",
    );

    let big_a = [1.0e308, -0.5e308, 0.25e308, 0.125e308, -0.5e308];
    let big_b = [1.0e-100, 2.0e-100, -1.0e-100, 4.0e-100, 1.0e-100];
    assert_bits_eq(
        dot(&big_a, &big_b).unwrap(),
        ref_dot_4way(&big_a, &big_b),
        "dot 1e308 scaled",
    );

    // Cancelling overflow recovers exact finite sum.
    let cancel_a = [f64::MAX, 3.5, -f64::MAX, 1.25, 0.0];
    let cancel_b = [2.0, 1.0, 2.0, 2.0, 1.0];
    assert_bits_eq(
        dot(&cancel_a, &cancel_b).unwrap(),
        6.0,
        "dot cancel overflow",
    );

    // Heavy cancellation in >= 512 triggers exact retry matching sum_triple_products.
    let mut long_a = vec![0.0_f64; 515];
    let mut long_b = vec![1.0_f64; 515];
    long_a[0] = 1.0e20;
    long_a[1] = 1.5;
    long_a[514] = -1.0e20;
    long_b[1] = 2.0;
    let exact_ref =
        sum_triple_products(long_a.iter().zip(&long_b).map(|(&x, &y)| [x, y, 1.0])).unwrap();
    assert_bits_eq(dot(&long_a, &long_b).unwrap(), exact_ref, "dot long cancel");

    // Signed zeros.
    assert_bits_eq(
        dot(&[-0.0, 0.0, -0.0, 0.0, -0.0], &[1.0, -1.0, 2.0, -2.0, 3.0]).unwrap(),
        ref_dot_4way(&[-0.0, 0.0, -0.0, 0.0, -0.0], &[1.0, -1.0, 2.0, -2.0, 3.0]),
        "dot signed zeros",
    );

    // Genuine overflow & nonzero underflow fail closed.
    assert!(matches!(
        dot(&[f64::MAX], &[2.0]),
        Err(Error::NumericalInstability { .. })
    ));
    assert!(matches!(
        dot(&[1.0e-308; 513], &[1.0e-308; 513]),
        Err(Error::NumericalInstability { .. })
    ));

    // Special IEEE-754 non-finite inputs fail closed with exact name & index.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            dot(&[1.0, 2.0, bad, 4.0, 5.0], &[1.0, 1.0, 0.0, 1.0, 1.0]),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "a"
        ));
        assert!(matches!(
            dot(&[1.0, 0.0, 3.0, 4.0, 5.0], &[1.0, bad, 1.0, 1.0, 1.0]),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "b"
        ));
    }
}

#[test]
fn blas1_dot_f32_parity_tails_unaligned_extreme_and_special() {
    for &n in &TAIL_LENS {
        for &off in &UNALIGNED_OFFSETS {
            let a_buf = padded_vec_f32(n, off, |i| gen_f32(i * 11 + n * 3 + 2));
            let b_buf = padded_vec_f32(n, off, |i| gen_f32(i * 17 + n * 7 + 5));
            let a = &a_buf[off..off + n];
            let b = &b_buf[off..off + n];

            let got = dot_f32(a, b).unwrap();
            let expected = ref_dot_f32(a, b);
            assert_bits_eq(got, expected, &format!("dot_f32 n={n} off={off}"));
        }
    }

    // Extreme f32 scales: subnormals, MIN_POSITIVE, MAX (exact in f64!).
    let ext_a = [
        SUBNORMAL_F32,
        f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        -0.0_f32,
    ];
    let ext_b = [SUBNORMAL_F32, f32::MIN_POSITIVE, 2.0_f32, 1.5_f32, 3.0_f32];
    assert_bits_eq(
        dot_f32(&ext_a, &ext_b).unwrap(),
        ref_dot_f32(&ext_a, &ext_b),
        "dot_f32 extreme",
    );

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            dot_f32(&[1.0, bad, 2.0, 3.0, 4.0], &[1.0, 0.0, 1.0, 1.0, 1.0]),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "a"
        ));
        assert!(matches!(
            dot_f32(&[1.0, 2.0, 0.0, 3.0, 4.0], &[1.0, 1.0, bad, 1.0, 1.0]),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "b"
        ));
    }
}

// ============================================================================
// 2. BLAS-1: axpy, scal, xpby
// ============================================================================

#[test]
fn blas1_axpy_scal_xpby_parity_tails_unaligned_extreme_and_special() {
    let alphas = [0.0, -0.0, 1.0, -1.0, 0.375, -2.5];

    for &n in &TAIL_LENS {
        for &off in &UNALIGNED_OFFSETS {
            let x_buf = padded_vec_f64(n, off, |i| gen_f64(i * 7 + n + 1));
            let y0_buf = padded_vec_f64(n, off, |i| gen_f64(i * 13 + n + 9));
            let x = &x_buf[off..off + n];

            for &alpha in &alphas {
                // axpy: y <- alpha * x + y (0-ULP FMA parity)
                let mut y_buf = y0_buf.clone();
                let mut y_ref = y0_buf[off..off + n].to_vec();
                axpy(alpha, x, &mut y_buf[off..off + n]).unwrap();
                if alpha != 0.0 {
                    for (yr, &xv) in y_ref.iter_mut().zip(x.iter()) {
                        *yr = alpha.mul_add(xv, *yr);
                    }
                }
                assert_vec_guards_f64(&y_buf, off, n, "axpy");
                assert_slice_bits_eq(
                    &y_buf[off..off + n],
                    &y_ref,
                    &format!("axpy n={n} off={off} alpha={alpha}"),
                );

                // scal: x <- alpha * x (0-ULP IEEE-754 mul parity)
                let mut s_buf = x_buf.clone();
                let mut s_ref = x.to_vec();
                scal(alpha, &mut s_buf[off..off + n]);
                if alpha != 1.0 {
                    for v in &mut s_ref {
                        *v *= alpha;
                    }
                }
                assert_vec_guards_f64(&s_buf, off, n, "scal");
                assert_slice_bits_eq(
                    &s_buf[off..off + n],
                    &s_ref,
                    &format!("scal n={n} off={off} alpha={alpha}"),
                );

                // xpby: y <- x + beta * y (0-ULP FMA parity)
                let mut z_buf = y0_buf.clone();
                let mut z_ref = y0_buf[off..off + n].to_vec();
                xpby(x, alpha, &mut z_buf[off..off + n]).unwrap();
                if alpha == 0.0 {
                    z_ref.copy_from_slice(x);
                } else {
                    for (zr, &xv) in z_ref.iter_mut().zip(x.iter()) {
                        *zr = alpha.mul_add(*zr, xv);
                    }
                }
                assert_vec_guards_f64(&z_buf, off, n, "xpby");
                assert_slice_bits_eq(
                    &z_buf[off..off + n],
                    &z_ref,
                    &format!("xpby n={n} off={off} beta={alpha}"),
                );
            }
        }
    }

    // Extreme scales & signed zeros for axpy, scal, xpby.
    let ext_x = [
        1.0e-308,
        SUBNORMAL_F64,
        -0.0,
        0.0,
        0.25e308,
        -0.25e308,
        f64::MIN_POSITIVE,
    ];
    let ext_y0 = [
        -1.0e-308,
        SUBNORMAL_F64,
        0.0,
        -0.0,
        0.25e308,
        -0.25e308,
        -f64::MIN_POSITIVE,
    ];
    let mut y_axpy = ext_y0;
    let mut y_axpy_ref = ext_y0;
    axpy(1.5, &ext_x, &mut y_axpy).unwrap();
    for (yr, &xv) in y_axpy_ref.iter_mut().zip(&ext_x) {
        *yr = 1.5_f64.mul_add(xv, *yr);
    }
    assert_slice_bits_eq(&y_axpy, &y_axpy_ref, "axpy extreme");

    let mut x_scal = ext_x;
    let mut x_scal_ref = ext_x;
    scal(-0.5, &mut x_scal);
    for v in &mut x_scal_ref {
        *v *= -0.5;
    }
    assert_slice_bits_eq(&x_scal, &x_scal_ref, "scal extreme");

    let mut y_xpby = ext_y0;
    let mut y_xpby_ref = ext_y0;
    xpby(&ext_x, 0.5, &mut y_xpby).unwrap();
    for (yr, &xv) in y_xpby_ref.iter_mut().zip(&ext_x) {
        *yr = 0.5_f64.mul_add(*yr, xv);
    }
    assert_slice_bits_eq(&y_xpby, &y_xpby_ref, "xpby extreme");

    // Special no-op and fail-closed contracts:
    // axpy(0.0, ...) ignores x completely.
    let mut y_keep = [1.0, -2.0, 3.0, 4.0, 5.0];
    axpy(0.0, &[f64::NAN, f64::INFINITY, 0.0, 0.0, 0.0], &mut y_keep).unwrap();
    assert_slice_bits_eq(&y_keep, &[1.0, -2.0, 3.0, 4.0, 5.0], "axpy alpha=0");

    // scal(1.0, ...) preserves bit patterns untouched.
    let mut x_keep = [f64::from_bits(SENTINEL_F64_BITS), -0.0, 1.0, 2.0, 3.0];
    scal(1.0, &mut x_keep);
    assert_slice_bits_eq(
        &x_keep,
        &[f64::from_bits(SENTINEL_F64_BITS), -0.0, 1.0, 2.0, 3.0],
        "scal alpha=1",
    );

    // xpby(x, 0.0, y) overwrites NaN/Inf in y.
    let mut y_dirty = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 9.0];
    let x_clean = [1.0, 2.0, -3.0, 4.0, -5.0];
    xpby(&x_clean, 0.0, &mut y_dirty).unwrap();
    assert_slice_bits_eq(&y_dirty, &x_clean, "xpby beta=0 overwrite");

    // xpby rejects non-finite inputs and overflow without mutating y.
    let y_orig = [1.0, 2.0, 3.0, 4.0, 5.0];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut y_try = y_orig;
        assert!(matches!(
            xpby(&x_clean, bad, &mut y_try),
            Err(Error::NonFiniteInput { ref name, index: 0 }) if name == "beta"
        ));
        assert_slice_bits_eq(&y_try, &y_orig, "xpby bad beta untouched");

        assert!(matches!(
            xpby(&[1.0, 2.0, bad, 4.0, 5.0], 1.0, &mut y_try),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "x"
        ));
        assert_slice_bits_eq(&y_try, &y_orig, "xpby bad x untouched");

        let mut y_bad = [1.0, 2.0, 3.0, bad, 5.0];
        let y_bad_orig = y_bad;
        assert!(matches!(
            xpby(&x_clean, 1.0, &mut y_bad),
            Err(Error::NonFiniteInput { ref name, index: 3 }) if name == "y"
        ));
        assert_slice_bits_eq(&y_bad, &y_bad_orig, "xpby bad y untouched");
    }
    let mut y_ovf = [1.0, f64::MAX, 3.0, 4.0, 5.0];
    let y_ovf_orig = y_ovf;
    assert!(matches!(
        xpby(&[0.0, f64::MAX, 0.0, 0.0, 0.0], 1.0, &mut y_ovf),
        Err(Error::NumericalInstability { .. })
    ));
    assert_slice_bits_eq(&y_ovf, &y_ovf_orig, "xpby overflow untouched");
}

// ============================================================================
// 3. BLAS-1: vec_add/sub, scale_into, hadamard_mul_into, widen_f32_to_f64, argmax_abs
// ============================================================================

#[test]
fn blas1_elementwise_widen_argmax_parity_tails_unaligned_extreme_and_special() {
    for &n in &TAIL_LENS {
        for &off in &UNALIGNED_OFFSETS {
            let a_buf = padded_vec_f64(n, off, |i| gen_f64(i * 5 + n * 11 + 1));
            let b_buf = padded_vec_f64(n, off, |i| gen_f64(i * 9 + n * 13 + 2));
            let a = &a_buf[off..off + n];
            let b = &b_buf[off..off + n];

            // vec_add_into & vec_add_in_place
            let ref_add: Vec<f64> = a.iter().zip(b).map(|(&u, &v)| u + v).collect();
            let mut dst_buf = padded_vec_f64(n, off, |_| f64::NAN);
            vec_add_into(&mut dst_buf[off..off + n], a, b).unwrap();
            assert_vec_guards_f64(&dst_buf, off, n, "vec_add_into");
            assert_slice_bits_eq(&dst_buf[off..off + n], &ref_add, "vec_add_into");

            let mut inp_buf = a_buf.clone();
            vec_add_in_place(&mut inp_buf[off..off + n], b).unwrap();
            assert_vec_guards_f64(&inp_buf, off, n, "vec_add_in_place");
            assert_slice_bits_eq(&inp_buf[off..off + n], &ref_add, "vec_add_in_place");

            // vec_sub_into & vec_sub_in_place
            let ref_sub: Vec<f64> = a.iter().zip(b).map(|(&u, &v)| u - v).collect();
            let mut dst_buf = padded_vec_f64(n, off, |_| f64::INFINITY);
            vec_sub_into(&mut dst_buf[off..off + n], a, b).unwrap();
            assert_vec_guards_f64(&dst_buf, off, n, "vec_sub_into");
            assert_slice_bits_eq(&dst_buf[off..off + n], &ref_sub, "vec_sub_into");

            let mut inp_buf = a_buf.clone();
            vec_sub_in_place(&mut inp_buf[off..off + n], b).unwrap();
            assert_vec_guards_f64(&inp_buf, off, n, "vec_sub_in_place");
            assert_slice_bits_eq(&inp_buf[off..off + n], &ref_sub, "vec_sub_in_place");

            // scale_into
            let alpha = -1.625;
            let ref_scale: Vec<f64> = a.iter().map(|&u| alpha * u).collect();
            let mut dst_buf = padded_vec_f64(n, off, |_| f64::NEG_INFINITY);
            scale_into(&mut dst_buf[off..off + n], alpha, a).unwrap();
            assert_vec_guards_f64(&dst_buf, off, n, "scale_into");
            assert_slice_bits_eq(&dst_buf[off..off + n], &ref_scale, "scale_into");

            // hadamard_mul_into
            let ref_had: Vec<f64> = a.iter().zip(b).map(|(&u, &v)| u * v).collect();
            let mut dst_buf = padded_vec_f64(n, off, |_| f64::NAN);
            hadamard_mul_into(&mut dst_buf[off..off + n], a, b).unwrap();
            assert_vec_guards_f64(&dst_buf, off, n, "hadamard_mul_into");
            assert_slice_bits_eq(&dst_buf[off..off + n], &ref_had, "hadamard_mul_into");

            // widen_f32_to_f64
            let src32_buf = padded_vec_f32(n, off, |i| gen_f32(i * 17 + n + 4));
            let src32 = &src32_buf[off..off + n];
            let ref_wide: Vec<f64> = src32.iter().map(|&v| f64::from(v)).collect();
            let mut wide_buf = padded_vec_f64(n, off, |_| 0.0);
            widen_f32_to_f64(src32, &mut wide_buf[off..off + n]).unwrap();
            assert_vec_guards_f64(&wide_buf, off, n, "widen_f32_to_f64");
            assert_slice_bits_eq(&wide_buf[off..off + n], &ref_wide, "widen_f32_to_f64");

            // argmax_abs
            let expected_idx = a
                .iter()
                .enumerate()
                .fold(None, |best: Option<(usize, f64)>, (i, &v)| {
                    let av = v.abs();
                    match best {
                        None => Some((i, av)),
                        Some((_, b_abs)) if av > b_abs => Some((i, av)),
                        Some(prev) => Some(prev),
                    }
                })
                .map(|(idx, _)| idx);
            assert_eq!(
                argmax_abs(a).unwrap(),
                expected_idx,
                "argmax_abs n={n} off={off}"
            );
        }
    }

    // Extreme scales & special IEEE-754 values.
    let ext_a = [
        -0.0,
        0.0,
        SUBNORMAL_F64,
        1.0e-308,
        f64::MIN_POSITIVE,
        0.4e308,
        -0.4e308,
    ];
    let ext_b = [0.0, -0.0, SUBNORMAL_F64, -1.0e-308, 2.0, 0.4e308, 0.4e308];
    let mut dst = [0.0; 7];
    vec_add_into(&mut dst, &ext_a, &ext_b).unwrap();
    let ref_add: Vec<f64> = ext_a.iter().zip(&ext_b).map(|(&u, &v)| u + v).collect();
    assert_slice_bits_eq(&dst, &ref_add, "vec_add_into extreme");

    vec_sub_into(&mut dst, &ext_a, &ext_b).unwrap();
    let ref_sub: Vec<f64> = ext_a.iter().zip(&ext_b).map(|(&u, &v)| u - v).collect();
    assert_slice_bits_eq(&dst, &ref_sub, "vec_sub_into extreme");

    scale_into(&mut dst, 2.0, &ext_a).unwrap();
    let ref_sc: Vec<f64> = ext_a.iter().map(|&u| 2.0 * u).collect();
    assert_slice_bits_eq(&dst, &ref_sc, "scale_into extreme");

    let ext_h_b = [1.0, -1.0, 2.0, 0.5, 2.0, 1.5, -1.5];
    hadamard_mul_into(&mut dst, &ext_a, &ext_h_b).unwrap();
    let ref_had: Vec<f64> = ext_a.iter().zip(&ext_h_b).map(|(&u, &v)| u * v).collect();
    assert_slice_bits_eq(&dst, &ref_had, "hadamard_mul_into extreme");

    // widen_f32_to_f64 preserves -0.0, subnormals, ±Inf, NaN.
    let special_f32 = [
        0.0_f32,
        -0.0_f32,
        SUBNORMAL_F32,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut wide_special = [0.0_f64; 8];
    widen_f32_to_f64(&special_f32, &mut wide_special).unwrap();
    for i in 0..7 {
        assert_bits_eq(wide_special[i], f64::from(special_f32[i]), "widen special");
    }
    assert!(wide_special[7].is_nan(), "widen NaN must stay NaN");

    // argmax_abs ties, subnormals, signed zeros, and non-finite errors.
    assert_eq!(argmax_abs(&[-0.0, 0.0, -0.0]).unwrap(), Some(0));
    assert_eq!(
        argmax_abs(&[SUBNORMAL_F64, -f64::from_bits(2), f64::from_bits(2)]).unwrap(),
        Some(1)
    );
    assert_eq!(argmax_abs(&[1.0e-308, -1.0e308, 1.0e308]).unwrap(), Some(1));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            argmax_abs(&[1.0, 2.0, bad, 4.0]),
            Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "x"
        ));
    }

    // Fail-closed untouched destination on NaN/±Inf and overflow.
    let untouched = [11.0, 22.0, 33.0, 44.0, 55.0];
    let mut dst_try = untouched;
    assert!(matches!(
        vec_add_into(&mut dst_try, &[1.0; 5], &[1.0, f64::NAN, 1.0, 1.0, 1.0]),
        Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "b"
    ));
    assert_slice_bits_eq(&dst_try, &untouched, "vec_add_into NaN untouched");

    assert!(matches!(
        vec_add_into(
            &mut dst_try,
            &[0.0, f64::MAX, 0.0, 0.0, 0.0],
            &[0.0, f64::MAX, 0.0, 0.0, 0.0]
        ),
        Err(Error::NumericalInstability { .. })
    ));
    assert_slice_bits_eq(&dst_try, &untouched, "vec_add_into overflow untouched");

    assert!(matches!(
        vec_sub_into(
            &mut dst_try,
            &[0.0, f64::MAX, 0.0, 0.0, 0.0],
            &[0.0, -f64::MAX, 0.0, 0.0, 0.0]
        ),
        Err(Error::NumericalInstability { .. })
    ));
    assert_slice_bits_eq(&dst_try, &untouched, "vec_sub_into overflow untouched");

    assert!(matches!(
        scale_into(&mut dst_try, 2.0, &[1.0, f64::MAX, 1.0, 1.0, 1.0]),
        Err(Error::NumericalInstability { .. })
    ));
    assert_slice_bits_eq(&dst_try, &untouched, "scale_into overflow untouched");

    assert!(matches!(
        hadamard_mul_into(
            &mut dst_try,
            &[1.0, 1.0e200, 1.0, 1.0, 1.0],
            &[1.0, 1.0e200, 1.0, 1.0, 1.0]
        ),
        Err(Error::NumericalInstability { .. })
    ));
    assert_slice_bits_eq(&dst_try, &untouched, "hadamard_mul_into overflow untouched");
}

// ============================================================================
// 4. Tile Transposes & Elementwise Matrix Ops
// ============================================================================

#[test]
fn tile_transpose_and_mat_ops_parity_tails_strides_extreme_and_special() {
    // Sweep every tail length as both rows and cols across layouts & unaligned offsets.
    let mut shapes: Vec<(usize, usize)> = Vec::new();
    for &n in &TAIL_LENS {
        shapes.push((n, 9));
        shapes.push((9, n));
    }
    shapes.extend_from_slice(&[(0, 0), (1, 1), (4, 4), (17, 17), (33, 33), (64, 65)]);

    for &(m, n) in &shapes {
        let layouts = if m <= 17 && n <= 17 {
            &ALL_LAYOUTS[..]
        } else {
            &[
                Layout::ColMajor,
                Layout::PaddedRowMajor,
                Layout::GeneralStrided,
            ][..]
        };
        for &src_layout in layouts {
            let dst_layout = match src_layout {
                Layout::ColMajor => Layout::RowMajor,
                Layout::RowMajor => Layout::ColMajor,
                Layout::PaddedColMajor => Layout::PaddedRowMajor,
                Layout::PaddedRowMajor => Layout::PaddedColMajor,
                Layout::GeneralStrided => Layout::GeneralStrided,
            };
            let off = usize::from(matches!(
                src_layout,
                Layout::PaddedColMajor | Layout::PaddedRowMajor | Layout::GeneralStrided
            ));

            // f64 col<->row transposes
            let src64 = StridedBuf::<f64>::from_fn(m, n, src_layout, off, |i, j| {
                gen_f64(i * 31 + j * 17 + 3)
            });
            let mut dst64 = StridedBuf::<f64>::from_fn(m, n, dst_layout, off, |_, _| f64::NAN);
            transpose_tile_col_to_row(src64.as_ref(), dst64.as_mut()).unwrap();
            dst64.assert_sentinels_intact("transpose_tile_col_to_row f64");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(
                        dst64.get(i, j),
                        src64.get(i, j),
                        &format!("col_to_row f64 ({m}x{n}) ({i},{j})"),
                    );
                }
            }

            let mut dst64_r2c = StridedBuf::<f64>::from_fn(m, n, src_layout, off, |_, _| f64::NAN);
            transpose_tile_row_to_col(dst64.as_ref(), dst64_r2c.as_mut()).unwrap();
            dst64_r2c.assert_sentinels_intact("transpose_tile_row_to_col f64");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(
                        dst64_r2c.get(i, j),
                        src64.get(i, j),
                        &format!("row_to_col f64 ({m}x{n}) ({i},{j})"),
                    );
                }
            }

            // f32 same-type + widening f32 -> f64 transposes
            let src32 = StridedBuf::<f32>::from_fn(m, n, src_layout, off, |i, j| {
                gen_f32(i * 23 + j * 13 + 7)
            });
            let mut dst32 = StridedBuf::<f32>::from_fn(m, n, dst_layout, off, |_, _| f32::NAN);
            transpose_tile_col_to_row(src32.as_ref(), dst32.as_mut()).unwrap();
            dst32.assert_sentinels_intact("transpose_tile_col_to_row f32");
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        dst32.get(i, j).to_bits(),
                        src32.get(i, j).to_bits(),
                        "col_to_row f32 ({m}x{n}) ({i},{j})"
                    );
                }
            }

            let mut dst_w1 = StridedBuf::<f64>::from_fn(m, n, dst_layout, off, |_, _| f64::NAN);
            transpose_tile_col_to_row_widening(src32.as_ref(), dst_w1.as_mut()).unwrap();
            dst_w1.assert_sentinels_intact("transpose_tile_col_to_row_widening");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(
                        dst_w1.get(i, j),
                        f64::from(src32.get(i, j)),
                        &format!("col_to_row_widening ({m}x{n}) ({i},{j})"),
                    );
                }
            }

            let mut dst_w2 = StridedBuf::<f64>::from_fn(m, n, src_layout, off, |_, _| f64::NAN);
            transpose_tile_row_to_col_widening(dst32.as_ref(), dst_w2.as_mut()).unwrap();
            dst_w2.assert_sentinels_intact("transpose_tile_row_to_col_widening");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(
                        dst_w2.get(i, j),
                        f64::from(src32.get(i, j)),
                        &format!("row_to_col_widening ({m}x{n}) ({i},{j})"),
                    );
                }
            }

            let mut dst32_r2c = StridedBuf::<f32>::from_fn(m, n, src_layout, off, |_, _| f32::NAN);
            transpose_tile_row_to_col(dst32.as_ref(), dst32_r2c.as_mut()).unwrap();
            dst32_r2c.assert_sentinels_intact("transpose_tile_row_to_col f32");
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        dst32_r2c.get(i, j).to_bits(),
                        src32.get(i, j).to_bits(),
                        "row_to_col f32 ({m}x{n}) ({i},{j})"
                    );
                }
            }
        }
    }

    // Special IEEE-754 values in tile transpose (preserves -0.0, subnormals, ±Inf, NaN).
    let specials = [
        0.0,
        -0.0,
        SUBNORMAL_F64,
        1.0e-308,
        1.0e308,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let src_sp = StridedBuf::<f64>::from_fn(5, 7, Layout::PaddedColMajor, 1, |i, j| {
        specials[(i * 7 + j) % specials.len()]
    });
    let mut dst_sp = StridedBuf::<f64>::from_fn(5, 7, Layout::PaddedRowMajor, 3, |_, _| 0.0);
    transpose_tile_col_to_row(src_sp.as_ref(), dst_sp.as_mut()).unwrap();
    dst_sp.assert_sentinels_intact("transpose special");
    for i in 0..5 {
        for j in 0..7 {
            let s = src_sp.get(i, j);
            let d = dst_sp.get(i, j);
            if s.is_nan() {
                assert!(d.is_nan());
            } else {
                assert_bits_eq(d, s, "transpose special bits");
            }
        }
    }

    // Matrix elementwise ops (`mat_add_into`, `mat_sub_into`, `mat_axpy_in_place`, `mat_scal_in_place`).
    for &(m, n) in &[(0, 0), (1, 1), (5, 7), (17, 15), (33, 19)] {
        for &layout in &ALL_LAYOUTS {
            let a = StridedBuf::<f64>::from_fn(m, n, layout, 1, |i, j| gen_f64(i * 7 + j * 3 + 1));
            let b = StridedBuf::<f64>::from_fn(m, n, layout, 3, |i, j| gen_f64(i * 5 + j * 11 + 2));

            let mut out = StridedBuf::<f64>::from_fn(m, n, layout, 1, |_, _| f64::NAN);
            mat_add_into(out.as_mut(), a.as_ref(), b.as_ref()).unwrap();
            out.assert_sentinels_intact("mat_add_into");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(out.get(i, j), a.get(i, j) + b.get(i, j), "mat_add_into");
                }
            }

            mat_sub_into(out.as_mut(), a.as_ref(), b.as_ref()).unwrap();
            out.assert_sentinels_intact("mat_sub_into");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(out.get(i, j), a.get(i, j) - b.get(i, j), "mat_sub_into");
                }
            }

            let mut y = StridedBuf::<f64>::from_fn(m, n, layout, 1, |i, j| b.get(i, j));
            mat_axpy_in_place(-1.25, a.as_ref(), y.as_mut()).unwrap();
            y.assert_sentinels_intact("mat_axpy_in_place");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(
                        y.get(i, j),
                        (-1.25_f64).mul_add(a.get(i, j), b.get(i, j)),
                        "mat_axpy_in_place",
                    );
                }
            }

            let mut s = StridedBuf::<f64>::from_fn(m, n, layout, 1, |i, j| a.get(i, j));
            mat_scal_in_place(0.75, s.as_mut()).unwrap();
            s.assert_sentinels_intact("mat_scal_in_place");
            for i in 0..m {
                for j in 0..n {
                    assert_bits_eq(s.get(i, j), 0.75 * a.get(i, j), "mat_scal_in_place");
                }
            }
        }
    }
}

// ============================================================================
// 5. BLAS-2: gemv, gemv_into, gemv_t, gemv_t_into
// ============================================================================

#[test]
fn blas2_gemv_and_gemv_t_parity_tails_strides_extreme_and_special() {
    let mut shapes: Vec<(usize, usize)> = Vec::new();
    for &n in &TAIL_LENS {
        shapes.push((n, 13));
        shapes.push((13, n));
    }
    shapes.extend_from_slice(&[(0, 0), (1, 1), (8, 8), (33, 33), (65, 65)]);

    let scalars = [
        (1.0, 0.0),
        (1.0, 1.0),
        (-1.25, 0.5),
        (0.0, 0.0),
        (0.0, -2.0),
    ];

    for &(m, n) in &shapes {
        let layouts = if m <= 17 && n <= 17 {
            &ALL_LAYOUTS[..]
        } else {
            &[Layout::ColMajor, Layout::RowMajor, Layout::PaddedColMajor][..]
        };
        for &layout in layouts {
            let off = usize::from(!matches!(layout, Layout::ColMajor | Layout::RowMajor));
            let a =
                StridedBuf::<f64>::from_fn(m, n, layout, off, |i, j| gen_f64(i * 19 + j * 29 + 5));
            let x_buf = padded_vec_f64(n, off, |j| gen_f64(j * 11 + 3));
            let y0_buf = padded_vec_f64(m, off, |i| gen_f64(i * 7 + 17));
            let x = &x_buf[off..off + n];

            // Allocating gemv
            let y_alloc = gemv(a.as_ref(), x).unwrap();
            let (ref_y, cond_y) = ref_gemv(0.0, &y0_buf[off..off + m], 1.0, a.as_ref(), x, false);
            let k_fac = (n + 2) as f64;
            for i in 0..m {
                let tol = 8.0 * k_fac * f64::EPSILON * cond_y[i] + 4.0 * f64::MIN_POSITIVE;
                assert_close(
                    y_alloc[i],
                    ref_y[i],
                    tol,
                    &format!("gemv ({m}x{n}) {layout:?}[{i}]"),
                );
            }

            // Allocating gemv_t
            let xt_buf = padded_vec_f64(m, off, |i| gen_f64(i * 13 + 7));
            let xt = &xt_buf[off..off + m];
            let yt_alloc = gemv_t(a.as_ref(), xt).unwrap();
            let (ref_yt, cond_yt) = ref_gemv(0.0, x, 1.0, a.as_ref(), xt, true);
            let kt_fac = (m + 2) as f64;
            for j in 0..n {
                let tol = 8.0 * kt_fac * f64::EPSILON * cond_yt[j] + 4.0 * f64::MIN_POSITIVE;
                assert_close(
                    yt_alloc[j],
                    ref_yt[j],
                    tol,
                    &format!("gemv_t ({m}x{n}) {layout:?}[{j}]"),
                );
            }

            // In-place gemv_into and gemv_t_into across (alpha, beta)
            let ab_slice = if m <= 17 && n <= 17 {
                &scalars[..]
            } else {
                &[(1.0, 0.0), (-1.25, 0.5)][..]
            };
            for &(alpha, beta) in ab_slice {
                let mut y_buf = y0_buf.clone();
                gemv_into(beta, &mut y_buf[off..off + m], alpha, a.as_ref(), x).unwrap();
                assert_vec_guards_f64(&y_buf, off, m, "gemv_into");
                let (ref_y, cond_y) =
                    ref_gemv(beta, &y0_buf[off..off + m], alpha, a.as_ref(), x, false);
                for i in 0..m {
                    let tol = 8.0 * k_fac * f64::EPSILON * cond_y[i] + 4.0 * f64::MIN_POSITIVE;
                    assert_close(
                        y_buf[off + i],
                        ref_y[i],
                        tol,
                        &format!("gemv_into ({m}x{n}) a={alpha} b={beta} {layout:?}[{i}]"),
                    );
                }

                let mut yt_buf = x_buf.clone();
                gemv_t_into(beta, &mut yt_buf[off..off + n], alpha, a.as_ref(), xt).unwrap();
                assert_vec_guards_f64(&yt_buf, off, n, "gemv_t_into");
                let (ref_yt, cond_yt) =
                    ref_gemv(beta, &x_buf[off..off + n], alpha, a.as_ref(), xt, true);
                for j in 0..n {
                    let tol = 8.0 * kt_fac * f64::EPSILON * cond_yt[j] + 4.0 * f64::MIN_POSITIVE;
                    assert_close(
                        yt_buf[off + j],
                        ref_yt[j],
                        tol,
                        &format!("gemv_t_into ({m}x{n}) a={alpha} b={beta} {layout:?}[{j}]"),
                    );
                }
            }
        }
    }

    // Extreme scales (1e-308 subnormals, 1e308 with scaling, cancelling overflows) -> exact 0-ULP!
    let a_sub = Mat::from_fn(5, 5, |i, j| ((i + j + 1) as f64) * 1.0e-308);
    let x_one = [1.0, -0.5, 2.0, -1.0, 0.25];
    let mut y_sub = [0.0; 5];
    gemv_into(0.0, &mut y_sub, 1.0, a_sub.as_ref(), &x_one).unwrap();
    for (i, &got) in y_sub.iter().enumerate() {
        let exact = sum_triple_products((0..5).map(|j| [a_sub[(i, j)], x_one[j], 1.0])).unwrap();
        assert_bits_eq(got, exact, &format!("gemv subnormal row {i}"));
    }

    let a_big = Mat::from_fn(4, 3, |i, j| match j {
        0 => f64::MAX,
        1 => (i + 1) as f64,
        _ => -f64::MAX,
    });
    let x_cancel = [2.0, 1.5, 2.0];
    let mut y_cancel = [f64::NAN; 4];
    gemv_into(0.0, &mut y_cancel, 1.0, a_big.as_ref(), &x_cancel).unwrap();
    for (i, &got) in y_cancel.iter().enumerate() {
        assert_bits_eq(got, 1.5 * ((i + 1) as f64), "gemv cancelling overflow");
    }

    // Special IEEE-754: NaN/±Inf in active matrix/x/y fails closed leaving y untouched.
    let mut a_bad = Mat::from_fn(4, 4, |i, j| (i + j + 1) as f64);
    a_bad[(2, 1)] = f64::NAN;
    let y_keep = [1.0, 2.0, 3.0, 4.0];
    let mut y_try = y_keep;
    assert!(matches!(
        gemv_into(1.0, &mut y_try, 1.0, a_bad.as_ref(), &[1.0; 4]),
        Err(Error::NonFiniteInput { ref name, .. }) if name == "a"
    ));
    assert_slice_bits_eq(&y_try, &y_keep, "gemv NaN leaves y untouched");

    // beta == 0.0 overwrites NaN/±Inf in y cleanly.
    let a_ok = Mat::from_fn(4, 4, |i, j| (i + j + 1) as f64);
    let mut y_salt = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0];
    gemv_into(0.0, &mut y_salt, 1.0, a_ok.as_ref(), &[1.0, -1.0, 0.5, 2.0]).unwrap();
    let (ref_salt, _) = ref_gemv(
        0.0,
        &[0.0; 4],
        1.0,
        a_ok.as_ref(),
        &[1.0, -1.0, 0.5, 2.0],
        false,
    );
    for i in 0..4 {
        assert_close(
            y_salt[i],
            ref_salt[i],
            1.0e-12,
            "gemv beta=0 salt overwrite",
        );
    }
}

// ============================================================================
// 6. BLAS-3: gemm & gemm_into
// ============================================================================

#[test]
fn blas3_gemm_parity_tails_layouts_strides_extreme_and_special() {
    let mut ws = Workspace::new();

    // 1. Every tail length in TAIL_LENS (covers small direct + BLIS packed paths).
    for &n in &TAIL_LENS {
        let a = Mat::from_fn(n, n, |i, j| gen_f64(i * 17 + j * 31 + n));
        let b = Mat::from_fn(n, n, |i, j| gen_f64(i * 23 + j * 13 + n + 7));
        let got = gemm(a.as_ref(), b.as_ref(), Par::Seq).unwrap();
        let (expected, cond) = ref_gemm(0.0, got.as_ref(), 1.0, a.as_ref(), b.as_ref());
        let k_fac = (n + 2) as f64;
        for j in 0..n {
            for i in 0..n {
                let tol = 8.0 * k_fac * f64::EPSILON * cond[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                assert_close(
                    got[(i, j)],
                    expected[(i, j)],
                    tol,
                    &format!("gemm square n={n} ({i},{j})"),
                );
            }
        }
    }

    // 2. All 8 (C/F, C/F, C/F) layout triples at both small-direct (17x19x13) & packed (33x35x31).
    let cf = [Layout::ColMajor, Layout::RowMajor];
    for &(m, k, n) in &[(17_usize, 19_usize, 13_usize), (33, 35, 31)] {
        for &la in &cf {
            for &lb in &cf {
                for &lc in &cf {
                    let a =
                        StridedBuf::<f64>::from_fn(m, k, la, 0, |i, p| gen_f64(i * 11 + p * 7 + 1));
                    let b =
                        StridedBuf::<f64>::from_fn(k, n, lb, 0, |p, j| gen_f64(p * 13 + j * 5 + 3));
                    let c0 =
                        StridedBuf::<f64>::from_fn(m, n, lc, 0, |i, j| gen_f64(i * 3 + j * 19 + 9));
                    let mut c = StridedBuf::<f64>::from_fn(m, n, lc, 0, |i, j| c0.get(i, j));
                    gemm_into(
                        0.5,
                        c.as_mut(),
                        -1.25,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();
                    let (expected, cond) =
                        ref_gemm(0.5, c0.as_ref(), -1.25, a.as_ref(), b.as_ref());
                    let k_fac = (k + 2) as f64;
                    for j in 0..n {
                        for i in 0..m {
                            let tol =
                                8.0 * k_fac * f64::EPSILON * cond[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                            assert_close(
                                c.get(i, j),
                                expected[(i, j)],
                                tol,
                                &format!("gemm ({m}x{k}x{n}) {la:?}/{lb:?}/{lc:?} ({i},{j})"),
                            );
                        }
                    }
                }
            }
        }
    }

    // 3. Padded, unaligned, and non-unit general strides + sentinel preservation + (alpha, beta).
    let stride_layouts = [
        Layout::PaddedColMajor,
        Layout::PaddedRowMajor,
        Layout::GeneralStrided,
    ];
    for &(m, k, n) in &[(9_usize, 7_usize, 11_usize), (17, 33, 15)] {
        for &layout in &stride_layouts {
            let a = StridedBuf::<f64>::from_fn(m, k, layout, 1, |i, p| gen_f64(i * 7 + p * 17 + 2));
            let b = StridedBuf::<f64>::from_fn(k, n, layout, 3, |p, j| gen_f64(p * 9 + j * 23 + 4));
            let c0 =
                StridedBuf::<f64>::from_fn(m, n, layout, 1, |i, j| gen_f64(i * 13 + j * 5 + 6));
            for &(alpha, beta) in &[(1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (0.0, -1.5)] {
                let mut c = StridedBuf::<f64>::from_fn(m, n, layout, 1, |i, j| c0.get(i, j));
                gemm_into(
                    beta,
                    c.as_mut(),
                    alpha,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                c.assert_sentinels_intact(&format!("gemm strided {layout:?}"));
                let (expected, cond) = ref_gemm(beta, c0.as_ref(), alpha, a.as_ref(), b.as_ref());
                let k_fac = (k + 2) as f64;
                for j in 0..n {
                    for i in 0..m {
                        let tol =
                            8.0 * k_fac * f64::EPSILON * cond[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                        assert_close(
                            c.get(i, j),
                            expected[(i, j)],
                            tol,
                            &format!("gemm strided ({m}x{k}x{n}) {layout:?} a={alpha} b={beta}"),
                        );
                    }
                }
            }
        }
    }

    // 3b. Dedicated 12-row (`overwrite_12x_strip_w` & `direct_12x_strip_avx2`) sweep across
    //     strip widths `1..=13`, odd/even depths, strided views, and overwrite/accumulate modes.
    for &n in &[1_usize, 2, 3, 4, 5, 7, 12, 13] {
        for &k in &[1_usize, 7, 12, 13] {
            for &layout in &[Layout::ColMajor, Layout::RowMajor, Layout::PaddedColMajor] {
                let off = usize::from(matches!(layout, Layout::PaddedColMajor));
                let a =
                    StridedBuf::<f64>::from_fn(12, k, layout, off, |i, p| gen_f64(i * 19 + p * 7));
                let b = StridedBuf::<f64>::from_fn(k, n, layout, off, |p, j| {
                    gen_f64(p * 11 + j * 23 + 3)
                });
                let c0 = StridedBuf::<f64>::from_fn(12, n, layout, off, |i, j| {
                    gen_f64(i * 5 + j * 13 + 7)
                });
                for &(alpha, beta) in &[(1.0, 0.0), (-0.75, 0.5)] {
                    let mut c = StridedBuf::<f64>::from_fn(12, n, layout, off, |i, j| {
                        if beta == 0.0 { f64::NAN } else { c0.get(i, j) }
                    });
                    gemm_into(
                        beta,
                        c.as_mut(),
                        alpha,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();
                    c.assert_sentinels_intact("gemm m=12 strip");
                    let (expected, cond) =
                        ref_gemm(beta, c0.as_ref(), alpha, a.as_ref(), b.as_ref());
                    let k_fac = (k + 2) as f64;
                    for j in 0..n {
                        for i in 0..12 {
                            let tol =
                                8.0 * k_fac * f64::EPSILON * cond[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                            assert_close(
                                c.get(i, j),
                                expected[(i, j)],
                                tol,
                                &format!("gemm 12x{k}x{n} {layout:?} a={alpha} b={beta}"),
                            );
                        }
                    }
                }
            }
        }
    }

    // 4. Extreme scales (subnormal 1e-308, 1e308 scaled, cancelling overflow -> exact 0-ULP).
    let a_sub = Mat::from_fn(5, 5, |i, p| ((i + p + 1) as f64) * 1.0e-308);
    let b_sub = Mat::from_fn(5, 5, |p, j| if p == j { 2.0 } else { 0.25 });
    let mut c_sub = Mat::<f64>::zeros(5, 5);
    gemm_into(
        0.0,
        c_sub.as_mut(),
        1.0,
        a_sub.as_ref(),
        b_sub.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for j in 0..5 {
        for i in 0..5 {
            let exact =
                sum_triple_products((0..5).map(|p| [1.0, a_sub[(i, p)], b_sub[(p, j)]])).unwrap();
            assert_bits_eq(c_sub[(i, j)], exact, "gemm subnormal 1e-308");
        }
    }

    let a_ovf = Mat::from_fn(3, 3, |i, p| match p {
        0 => f64::MAX,
        1 => (i + 1) as f64,
        _ => -f64::MAX,
    });
    let b_ovf = Mat::from_fn(3, 3, |p, j| match p {
        0 | 2 => 2.0,
        _ => (j + 1) as f64,
    });
    let mut c_ovf = Mat::from_fn(3, 3, |_, _| f64::NAN);
    gemm_into(
        0.0,
        c_ovf.as_mut(),
        1.0,
        a_ovf.as_ref(),
        b_ovf.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for j in 0..3 {
        for i in 0..3 {
            assert_bits_eq(
                c_ovf[(i, j)],
                ((i + 1) * (j + 1)) as f64,
                "gemm cancelling overflow",
            );
        }
    }

    // 5. Special IEEE-754: active NaN/±Inf fails closed leaving C untouched.
    let mut a_bad = Mat::from_fn(5, 5, |i, j| (i + j + 1) as f64);
    a_bad[(3, 2)] = f64::INFINITY;
    let b_ok = Mat::from_fn(5, 5, |i, j| (i + j + 1) as f64);
    let c_orig = Mat::from_fn(5, 5, |i, j| (i * 5 + j + 1) as f64);
    let mut c_try = c_orig.clone();
    assert!(matches!(
        gemm_into(1.0, c_try.as_mut(), 1.0, a_bad.as_ref(), b_ok.as_ref(), Par::Seq, &mut ws),
        Err(Error::NonFiniteInput { ref name, .. }) if name == "a"
    ));
    for j in 0..5 {
        for i in 0..5 {
            assert_bits_eq(c_try[(i, j)], c_orig[(i, j)], "gemm NaN leaves C untouched");
        }
    }
}

#[test]
fn blas3_gemmt_parity_tails_strides_multi_panel_extreme_and_special() {
    let mut ws = Workspace::new();
    let snan = f64::from_bits(0x7ff0_0000_0000_05a5);

    let mut nk_pairs: Vec<(usize, usize)> = Vec::new();
    for &t in &TAIL_LENS {
        nk_pairs.push((t, 17));
        nk_pairs.push((19, t));
    }
    if cfg!(miri) {
        nk_pairs.extend_from_slice(&[
            (0, 0),
            (1, 1),
            (12, 12),
            (19, 35),
            (25, 35),
            (33, 35),
            (35, 17),
        ]);
    } else {
        nk_pairs.extend_from_slice(&[
            (0, 0),
            (1, 1),
            (12, 12),
            (19, 259),
            (25, 259),
            (33, 259),
            (127, 65),
            (128, 128),
            (128, 259),
            (129, 259),
            (257, 65),
        ]);
    }

    for &(n, k) in &nk_pairs {
        let layouts = if n <= 19 && k <= 19 {
            &ALL_LAYOUTS[..]
        } else {
            &[
                Layout::ColMajor,
                Layout::RowMajor,
                Layout::PaddedColMajor,
                Layout::PaddedRowMajor,
            ][..]
        };
        for &layout in layouts {
            let off = usize::from(!matches!(layout, Layout::ColMajor | Layout::RowMajor));
            let a =
                StridedBuf::<f64>::from_fn(n, k, layout, off, |i, p| gen_f64(i * 17 + p * 29 + 5));
            let b =
                StridedBuf::<f64>::from_fn(k, n, layout, off, |p, j| gen_f64(p * 11 + j * 23 + 7));
            let c0 =
                StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| gen_f64(i * 13 + j * 7 + 3));

            let ab_pairs: &[(f64, f64)] = if k > 128 {
                &[(1.0, 0.0), (1.0, 1.0), (-0.75, 0.5)]
            } else {
                &[(1.0, 0.0), (-0.75, 0.5)]
            };
            for &(alpha, beta) in ab_pairs {
                let (expected, cond) = ref_gemm(beta, c0.as_ref(), alpha, a.as_ref(), b.as_ref());
                let k_fac = (k + 2) as f64;

                let mut c_lo = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
                    if i < j {
                        snan
                    } else if beta == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        c0.get(i, j)
                    }
                });
                let mut c_up = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
                    if i > j {
                        snan
                    } else if beta == 0.0 {
                        f64::INFINITY
                    } else {
                        c0.get(i, j)
                    }
                });

                gemmt_lower_into(
                    beta,
                    c_lo.as_mut(),
                    alpha,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                gemmt_upper_into(
                    beta,
                    c_up.as_mut(),
                    alpha,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                c_lo.assert_sentinels_intact(&format!("gemmt_lower ({n}x{k}) {layout:?}"));
                c_up.assert_sentinels_intact(&format!("gemmt_upper ({n}x{k}) {layout:?}"));

                for j in 0..n {
                    for i in 0..n {
                        let tol =
                            8.0 * k_fac * f64::EPSILON * cond[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                        if i >= j {
                            assert_close(
                                c_lo.get(i, j),
                                expected[(i, j)],
                                tol,
                                &format!("gemmt_lower ({n}x{k}) {layout:?} ({i},{j})"),
                            );
                        } else {
                            assert_bits_eq(c_lo.get(i, j), snan, "gemmt_lower opposite NaN");
                        }
                        if i <= j {
                            assert_close(
                                c_up.get(i, j),
                                expected[(i, j)],
                                tol,
                                &format!("gemmt_upper ({n}x{k}) {layout:?} ({i},{j})"),
                            );
                        } else {
                            assert_bits_eq(c_up.get(i, j), snan, "gemmt_upper opposite NaN");
                        }
                    }
                }
            }
        }
    }

    // 1T == 4T 0-ULP determinism across multi-panel shapes, mixed layouts, and both triangles.
    let (nd, kd) = if cfg!(miri) { (35, 19) } else { (259, 257) };
    let ad = Mat::from_fn(nd, kd, |i, p| gen_f64(i * 31 + p * 17 + 1));
    let bd = Mat::from_fn_row_major(kd, nd, |p, j| gen_f64(p * 19 + j * 29 + 2));
    let bytes_4t = gemmt_workspace_bytes(nd, kd, Par::Threads(4)).unwrap();
    let mut fws = Workspace::with_capacity_bytes(bytes_4t).unwrap();
    for row_out in [false, true] {
        let mk = |lo: bool| {
            let init = |i: usize, j: usize| {
                if (lo && i < j) || (!lo && i > j) {
                    snan
                } else {
                    gen_f64(i * 7 + j * 11 + 9)
                }
            };
            if row_out {
                Mat::from_fn_row_major(nd, nd, init)
            } else {
                Mat::from_fn(nd, nd, init)
            }
        };
        let (mut lo_1t, mut lo_4t) = (mk(true), mk(true));
        let (mut up_1t, mut up_4t) = (mk(false), mk(false));
        gemmt_lower_into_with_frame(
            0.25,
            lo_1t.as_mut(),
            -1.25,
            ad.as_ref(),
            bd.as_ref(),
            Par::Seq,
            fws.scope(),
        )
        .unwrap();
        gemmt_lower_into_with_frame(
            0.25,
            lo_4t.as_mut(),
            -1.25,
            ad.as_ref(),
            bd.as_ref(),
            Par::Threads(4),
            fws.scope(),
        )
        .unwrap();
        gemmt_upper_into_with_frame(
            0.25,
            up_1t.as_mut(),
            -1.25,
            ad.as_ref(),
            bd.as_ref(),
            Par::Seq,
            fws.scope(),
        )
        .unwrap();
        gemmt_upper_into_with_frame(
            0.25,
            up_4t.as_mut(),
            -1.25,
            ad.as_ref(),
            bd.as_ref(),
            Par::Threads(4),
            fws.scope(),
        )
        .unwrap();
        for j in 0..nd {
            for i in 0..nd {
                assert_bits_eq(lo_1t[(i, j)], lo_4t[(i, j)], "gemmt_lower 1T==4T");
                assert_bits_eq(up_1t[(i, j)], up_4t[(i, j)], "gemmt_upper 1T==4T");
            }
        }
    }

    // Subnormal & super-MAX cancellation exact 0-ULP parity on active triangle only.
    let a_sub = Mat::from_fn(4, 3, |i, p| ((i + p + 1) as f64) * 1.0e-308);
    let b_one = Mat::from_fn(3, 4, |p, j| if p == j { 1.0 } else { 0.5 });
    let mut c_up_sub = Mat::from_fn(4, 4, |i, j| if i > j { snan } else { 0.0 });
    gemmt_upper_into(
        0.0,
        c_up_sub.as_mut(),
        1.0,
        a_sub.as_ref(),
        b_one.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for j in 0..4 {
        for i in 0..4 {
            if i <= j {
                let exact =
                    sum_triple_products((0..3).map(|p| [1.0, a_sub[(i, p)], b_one[(p, j)]]))
                        .unwrap();
                assert_bits_eq(c_up_sub[(i, j)], exact, "gemmt_upper subnormal 1e-308");
            } else {
                assert_bits_eq(c_up_sub[(i, j)], snan, "gemmt_upper subnormal opposite NaN");
            }
        }
    }
}

// ============================================================================
// 7. BLAS-3: syrk_into, gram_xtx_into, gram_xtwx_into
// ============================================================================

#[test]
fn blas3_syrk_and_gram_parity_tails_strides_extreme_and_special() {
    let mut ws = Workspace::new();

    // Sweep every tail length as n (with k=17) and as k (with n=13).
    let mut nk_pairs: Vec<(usize, usize)> = Vec::new();
    for &t in &TAIL_LENS {
        nk_pairs.push((t, 17));
        nk_pairs.push((13, t));
    }
    nk_pairs.extend_from_slice(&[(0, 0), (1, 1), (33, 33), (65, 33)]);

    for &(n, k) in &nk_pairs {
        let layouts = if n <= 17 && k <= 17 {
            &ALL_LAYOUTS[..]
        } else {
            &[Layout::ColMajor, Layout::RowMajor, Layout::PaddedColMajor][..]
        };
        for &layout in layouts {
            let off = usize::from(!matches!(layout, Layout::ColMajor | Layout::RowMajor));
            let a =
                StridedBuf::<f64>::from_fn(n, k, layout, off, |i, p| gen_f64(i * 13 + p * 29 + 3));
            let c0 = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
                let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
                gen_f64(lo * 17 + hi * 7 + 1)
            });

            let ab_pairs: &[(f64, f64)] = if k > 128 {
                &[(1.0, 0.0), (1.0, 1.0), (-0.75, 0.5)]
            } else {
                &[(1.0, 0.0), (-0.75, 0.5)]
            };
            for &(alpha, beta) in ab_pairs {
                let mut c = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| c0.get(i, j));
                syrk_into(beta, c.as_mut(), alpha, a.as_ref(), Par::Seq, &mut ws).unwrap();
                c.assert_sentinels_intact(&format!("syrk ({n}x{k}) {layout:?}"));
                let (expected, cond) = ref_syrk(beta, c0.as_ref(), alpha, a.as_ref());
                let k_fac = (k + 2) as f64;
                for j in 0..n {
                    for i in 0..n {
                        // Bitwise symmetry invariant!
                        assert_bits_eq(
                            c.get(i, j),
                            c.get(j, i),
                            &format!("syrk bitwise symmetry ({n}x{k}) ({i},{j})"),
                        );
                        let tol =
                            8.0 * k_fac * f64::EPSILON * cond[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                        assert_close(
                            c.get(i, j),
                            expected[(i, j)],
                            tol,
                            &format!("syrk ({n}x{k}) {layout:?} a={alpha} b={beta} ({i},{j})"),
                        );
                    }
                }
            }
        }
    }

    // gram_xtx_into & gram_xtwx_into across representative tail sizes + bitwise symmetry.
    for &(n, p) in &[
        (0_usize, 0_usize),
        (1, 1),
        (7, 5),
        (17, 9),
        (33, 17),
        (65, 15),
    ] {
        let x = StridedBuf::<f64>::from_fn(n, p, Layout::PaddedColMajor, 1, |i, j| {
            gen_f64(i * 19 + j * 11 + 2)
        });
        let w: Vec<f64> = (0..n).map(|i| gen_f64(i * 7 + 5)).collect();

        let mut g_xtx =
            StridedBuf::<f64>::from_fn(p, p, Layout::PaddedRowMajor, 1, |_, _| f64::NAN);
        gram_xtx_into(g_xtx.as_mut(), x.as_ref(), Par::Seq, &mut ws).unwrap();
        g_xtx.assert_sentinels_intact("gram_xtx_into");

        let mut g_xtwx =
            StridedBuf::<f64>::from_fn(p, p, Layout::PaddedColMajor, 1, |_, _| f64::NAN);
        gram_xtwx_into(g_xtwx.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        g_xtwx.assert_sentinels_intact("gram_xtwx_into");

        let k_fac = (n + 2) as f64;
        for j in 0..p {
            for i in 0..p {
                assert_bits_eq(g_xtx.get(i, j), g_xtx.get(j, i), "gram_xtx symmetry");
                assert_bits_eq(g_xtwx.get(i, j), g_xtwx.get(j, i), "gram_xtwx symmetry");

                let mut ref_xtx = 0.0_f64;
                let mut abs_xtx = 0.0_f64;
                let mut ref_w = 0.0_f64;
                let mut abs_w = 0.0_f64;
                for (r, &wr) in w.iter().enumerate().take(n) {
                    let xi = x.get(r, i);
                    let xj = x.get(r, j);
                    ref_xtx = xi.mul_add(xj, ref_xtx);
                    abs_xtx += (xi * xj).abs();
                    let wxi = wr * xi;
                    ref_w = wxi.mul_add(xj, ref_w);
                    abs_w += (wr * xi * xj).abs();
                }
                assert_close(
                    g_xtx.get(i, j),
                    ref_xtx,
                    8.0 * k_fac * f64::EPSILON * abs_xtx + 4.0 * f64::MIN_POSITIVE,
                    "gram_xtx parity",
                );
                assert_close(
                    g_xtwx.get(i, j),
                    ref_w,
                    12.0 * k_fac * f64::EPSILON * abs_w + 4.0 * f64::MIN_POSITIVE,
                    "gram_xtwx parity",
                );
            }
        }
    }

    // Extreme scale SYRK (1e-150 squaring to ~1e-300, 1e150 with alpha=1e-100, and subnormal C).
    let a_small = Mat::from_fn(4, 3, |i, p| ((i + p + 1) as f64) * 1.0e-150);
    let mut c_small = Mat::<f64>::zeros(4, 4);
    syrk_into(
        0.0,
        c_small.as_mut(),
        1.0,
        a_small.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    let (ref_small, cond_small) = ref_syrk(0.0, c_small.as_ref(), 1.0, a_small.as_ref());
    for j in 0..4 {
        for i in 0..4 {
            assert_bits_eq(c_small[(i, j)], c_small[(j, i)], "syrk extreme symmetry");
            let tol = 8.0 * 5.0 * f64::EPSILON * cond_small[(i, j)] + 4.0 * SUBNORMAL_F64;
            assert_close(
                c_small[(i, j)],
                ref_small[(i, j)],
                tol,
                "syrk 1e-150 parity",
            );
        }
    }

    let a_large = Mat::from_fn(4, 3, |i, p| ((i + p + 1) as f64) * 1.0e150);
    let c_sub0 = Mat::from_fn(4, 4, |i, j| ((i.min(j) + 1) as f64) * 1.0e-308);
    let mut c_large = c_sub0.clone();
    syrk_into(
        1.0,
        c_large.as_mut(),
        1.0e-100,
        a_large.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    let (ref_large, cond_large) = ref_syrk(1.0, c_sub0.as_ref(), 1.0e-100, a_large.as_ref());
    for j in 0..4 {
        for i in 0..4 {
            assert_bits_eq(c_large[(i, j)], c_large[(j, i)], "syrk 1e150 symmetry");
            let tol = 8.0 * 5.0 * f64::EPSILON * cond_large[(i, j)] + 4.0 * f64::MIN_POSITIVE;
            assert_close(c_large[(i, j)], ref_large[(i, j)], tol, "syrk 1e150 parity");
        }
    }

    // NaN/±Inf fails closed leaving C untouched.
    let mut a_bad = Mat::from_fn(4, 4, |i, j| (i + j + 1) as f64);
    a_bad[(1, 3)] = f64::NAN;
    let c_orig = Mat::from_fn(4, 4, |i, j| (i + j + 1) as f64);
    let mut c_try = c_orig.clone();
    assert!(matches!(
        syrk_into(1.0, c_try.as_mut(), 1.0, a_bad.as_ref(), Par::Seq, &mut ws),
        Err(Error::NonFiniteInput { ref name, .. }) if name == "a"
    ));
    for j in 0..4 {
        for i in 0..4 {
            assert_bits_eq(c_try[(i, j)], c_orig[(i, j)], "syrk NaN untouched");
        }
    }
}

// ============================================================================
// 8. BLAS-3: trsm_*_in_place
// ============================================================================

fn diag_dominant_lower(
    n: usize,
    layout: Layout,
    off: usize,
    poison_upper: bool,
) -> StridedBuf<f64> {
    let diag_scale = (n as f64).max(1.0) * 2.5 + 2.0;
    StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
        if i == j {
            diag_scale + 0.1 * ((i % 7) as f64)
        } else if i > j {
            0.25 * gen_f64(i * 19 + j * 11 + 1)
        } else if poison_upper {
            if (i + j) % 2 == 0 {
                f64::NAN
            } else {
                f64::INFINITY
            }
        } else {
            0.0
        }
    })
}

fn diag_dominant_upper(
    n: usize,
    layout: Layout,
    off: usize,
    poison_lower: bool,
) -> StridedBuf<f64> {
    let diag_scale = (n as f64).max(1.0) * 2.5 + 2.0;
    StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
        if i == j {
            diag_scale + 0.1 * ((i % 7) as f64)
        } else if i < j {
            0.25 * gen_f64(i * 13 + j * 23 + 2)
        } else if poison_lower {
            if (i + j) % 2 == 0 {
                f64::NAN
            } else {
                f64::NEG_INFINITY
            }
        } else {
            0.0
        }
    })
}

#[test]
fn blas3_trsm_parity_tails_strides_extreme_and_special() {
    let mut ws = Workspace::new();

    for &n in &TAIL_LENS {
        let nrhs = if n == 0 {
            0
        } else if n <= 17 {
            9
        } else {
            13
        };
        let layouts = if n <= 17 {
            &ALL_LAYOUTS[..]
        } else {
            &[Layout::ColMajor, Layout::RowMajor, Layout::PaddedColMajor][..]
        };

        for &layout in layouts {
            let off = usize::from(!matches!(layout, Layout::ColMajor | Layout::RowMajor));
            let l = diag_dominant_lower(n, layout, off, true);
            let u = diag_dominant_upper(n, layout, off, true);
            let b0 = StridedBuf::<f64>::from_fn(n, nrhs, layout, off, |i, j| {
                gen_f64(i * 7 + j * 17 + 5)
            });

            let tol_scale = ((n + 2) as f64) * 64.0 * f64::EPSILON;

            // 1. trsm_lower_left_in_place
            let mut x = StridedBuf::<f64>::from_fn(n, nrhs, layout, off, |i, j| b0.get(i, j));
            trsm_lower_left_in_place(l.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
            x.assert_sentinels_intact("trsm_lower_left");
            let x_ref = ref_trsm_lower_left(l.as_ref(), false, b0.as_ref());
            for j in 0..nrhs {
                for i in 0..n {
                    let tol = tol_scale * (x_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        x.get(i, j),
                        x_ref[(i, j)],
                        tol,
                        &format!("trsm_lower_left n={n}"),
                    );
                }
            }

            // 2. trsm_unit_lower_left_in_place (also poison diagonal!)
            let l_unit = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
                if i > j {
                    0.05 * gen_f64(i * 19 + j * 11 + 1) / ((n as f64).max(1.0))
                } else {
                    f64::NAN
                }
            });
            let mut x = StridedBuf::<f64>::from_fn(n, nrhs, layout, off, |i, j| b0.get(i, j));
            trsm_unit_lower_left_in_place(l_unit.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
            x.assert_sentinels_intact("trsm_unit_lower_left");
            let x_ref = ref_trsm_lower_left(l_unit.as_ref(), true, b0.as_ref());
            for j in 0..nrhs {
                for i in 0..n {
                    let tol = tol_scale * (x_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        x.get(i, j),
                        x_ref[(i, j)],
                        tol,
                        &format!("trsm_unit_lower_left n={n}"),
                    );
                }
            }

            // 3. trsm_lower_t_left_in_place
            let mut x = StridedBuf::<f64>::from_fn(n, nrhs, layout, off, |i, j| b0.get(i, j));
            trsm_lower_t_left_in_place(l.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
            x.assert_sentinels_intact("trsm_lower_t_left");
            let x_ref = ref_trsm_lower_t_left(l.as_ref(), b0.as_ref());
            for j in 0..nrhs {
                for i in 0..n {
                    let tol = tol_scale * (x_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        x.get(i, j),
                        x_ref[(i, j)],
                        tol,
                        &format!("trsm_lower_t_left n={n}"),
                    );
                }
            }

            // 4. trsm_upper_left_in_place
            let mut x = StridedBuf::<f64>::from_fn(n, nrhs, layout, off, |i, j| b0.get(i, j));
            trsm_upper_left_in_place(u.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
            x.assert_sentinels_intact("trsm_upper_left");
            let x_ref = ref_trsm_upper_left(u.as_ref(), b0.as_ref());
            for j in 0..nrhs {
                for i in 0..n {
                    let tol = tol_scale * (x_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        x.get(i, j),
                        x_ref[(i, j)],
                        tol,
                        &format!("trsm_upper_left n={n}"),
                    );
                }
            }

            // 5. trsm_upper_t_left_in_place
            let mut x = StridedBuf::<f64>::from_fn(n, nrhs, layout, off, |i, j| b0.get(i, j));
            trsm_upper_t_left_in_place(u.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
            x.assert_sentinels_intact("trsm_upper_t_left");
            let x_ref = ref_trsm_upper_t_left(u.as_ref(), b0.as_ref());
            for j in 0..nrhs {
                for i in 0..n {
                    let tol = tol_scale * (x_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        x.get(i, j),
                        x_ref[(i, j)],
                        tol,
                        &format!("trsm_upper_t_left n={n}"),
                    );
                }
            }

            // 6. trsm_lower_t_right_in_place (m = nrhs, n = n -> covers n = 65 > RIGHT_DIRECT_MAX)
            let br0 = StridedBuf::<f64>::from_fn(nrhs, n, layout, off, |i, j| {
                gen_f64(i * 11 + j * 7 + 9)
            });
            let mut xr = StridedBuf::<f64>::from_fn(nrhs, n, layout, off, |i, j| br0.get(i, j));
            trsm_lower_t_right_in_place(l.as_ref(), xr.as_mut(), Par::Seq, &mut ws).unwrap();
            xr.assert_sentinels_intact("trsm_lower_t_right");
            let xr_ref = ref_trsm_lower_t_right(l.as_ref(), br0.as_ref());
            for j in 0..n {
                for i in 0..nrhs {
                    let tol = tol_scale * (xr_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        xr.get(i, j),
                        xr_ref[(i, j)],
                        tol,
                        &format!("trsm_lower_t_right n={n}"),
                    );
                }
            }

            // 7. trsm_upper_right_in_place
            let mut xr = StridedBuf::<f64>::from_fn(nrhs, n, layout, off, |i, j| br0.get(i, j));
            trsm_upper_right_in_place(u.as_ref(), xr.as_mut(), Par::Seq, &mut ws).unwrap();
            xr.assert_sentinels_intact("trsm_upper_right");
            let xr_ref = ref_trsm_upper_right(u.as_ref(), br0.as_ref());
            for j in 0..n {
                for i in 0..nrhs {
                    let tol = tol_scale * (xr_ref[(i, j)].abs() + 1.0);
                    assert_close(
                        xr.get(i, j),
                        xr_ref[(i, j)],
                        tol,
                        &format!("trsm_upper_right n={n}"),
                    );
                }
            }
        }
    }

    // Extreme-scale RHS (1e-308 subnormal & 1e200) and singular/non-finite diagonal rejection.
    let l_id = Mat::from_fn(4, 4, |i, j| {
        if i == j {
            2.0
        } else if i > j {
            0.25
        } else {
            f64::NAN
        }
    });
    for scale in [1.0e-308, 1.0e200] {
        let b_ext = Mat::from_fn(4, 3, |i, j| ((i + j + 1) as f64) * scale);
        let mut x_ext = b_ext.clone();
        trsm_lower_left_in_place(l_id.as_ref(), x_ext.as_mut(), Par::Seq, &mut ws).unwrap();
        let x_ref = ref_trsm_lower_left(l_id.as_ref(), false, b_ext.as_ref());
        for j in 0..3 {
            for i in 0..4 {
                let tol = 16.0 * f64::EPSILON * x_ref[(i, j)].abs() + 4.0 * SUBNORMAL_F64;
                assert_close(x_ext[(i, j)], x_ref[(i, j)], tol, "trsm extreme scale");
            }
        }
    }

    for bad_diag in [0.0, f64::NAN, f64::INFINITY] {
        let mut l_bad = Mat::from_fn(4, 4, |i, j| if i == j { 2.0 } else { 0.0 });
        l_bad[(2, 2)] = bad_diag;
        let b_orig = Mat::from_fn(4, 3, |i, j| (i + j + 1) as f64);
        let mut b_try = b_orig.clone();
        assert!(matches!(
            trsm_lower_left_in_place(l_bad.as_ref(), b_try.as_mut(), Par::Seq, &mut ws),
            Err(Error::SingularMatrix { .. })
        ));
        for j in 0..3 {
            for i in 0..4 {
                assert_bits_eq(b_try[(i, j)], b_orig[(i, j)], "trsm singular untouched");
            }
        }
    }

    // 8-wide / 4-wide / 5..7-remainder `try_trsm_lower_diag_col_major` + recursive multi-level
    // (`m = 65 > 2 * TRSM_NB`) parity with signaling-NaN strict-upper isolation.
    let snan = f64::from_bits(0x7ff0_0000_0000_05a5);
    let trsm_ms: &[usize] = if cfg!(miri) { &[19, 32] } else { &[19, 32, 65] };
    for &m in trsm_ms {
        for &nrhs in &[5_usize, 8, 9, 12, 17] {
            for &layout in &[Layout::ColMajor, Layout::PaddedColMajor] {
                let off = usize::from(matches!(layout, Layout::PaddedColMajor));
                let mut l = diag_dominant_lower(m, layout, off, false);
                for j in 0..m {
                    for i in 0..j {
                        l.as_mut()[(i, j)] = snan;
                    }
                }
                let b0 = StridedBuf::<f64>::from_fn(m, nrhs, layout, off, |i, j| {
                    gen_f64(i * 13 + j * 29 + 11)
                });
                let tol_scale = ((m + 2) as f64) * 64.0 * f64::EPSILON;

                let mut x = StridedBuf::<f64>::from_fn(m, nrhs, layout, off, |i, j| b0.get(i, j));
                trsm_lower_left_in_place(l.as_ref(), x.as_mut(), Par::Seq, &mut ws).unwrap();
                x.assert_sentinels_intact("trsm_lower_left 8-wide");
                let x_ref = ref_trsm_lower_left(l.as_ref(), false, b0.as_ref());
                for j in 0..nrhs {
                    for i in 0..m {
                        let tol = tol_scale * (x_ref[(i, j)].abs() + 1.0);
                        assert_close(x.get(i, j), x_ref[(i, j)], tol, "trsm_lower_left 8-wide");
                    }
                }

                let l_unit = StridedBuf::<f64>::from_fn(m, m, layout, off, |i, j| {
                    if i > j {
                        0.05 * gen_f64(i * 19 + j * 11 + 1) / (m as f64)
                    } else {
                        snan
                    }
                });
                let mut xu = StridedBuf::<f64>::from_fn(m, nrhs, layout, off, |i, j| b0.get(i, j));
                trsm_unit_lower_left_in_place(l_unit.as_ref(), xu.as_mut(), Par::Seq, &mut ws)
                    .unwrap();
                xu.assert_sentinels_intact("trsm_unit_lower_left 8-wide");
                let xu_ref = ref_trsm_lower_left(l_unit.as_ref(), true, b0.as_ref());
                for j in 0..nrhs {
                    for i in 0..m {
                        let tol = tol_scale * (xu_ref[(i, j)].abs() + 1.0);
                        assert_close(
                            xu.get(i, j),
                            xu_ref[(i, j)],
                            tol,
                            "trsm_unit_lower_left 8-wide",
                        );
                    }
                }
            }
        }
    }
}

// ============================================================================
// 9. BLAS-3: trmm_*_into & trmm_*_in_place
// ============================================================================

#[test]
fn blas3_trmm_parity_tails_strides_extreme_and_special() {
    let mut ws = Workspace::new();

    for &n in &TAIL_LENS {
        let k_other = if n == 0 {
            0
        } else if n <= 17 {
            9
        } else {
            13
        };
        let layouts = if n <= 17 {
            &ALL_LAYOUTS[..]
        } else {
            &[Layout::ColMajor, Layout::RowMajor, Layout::PaddedColMajor][..]
        };

        for &layout in layouts {
            let off = usize::from(!matches!(layout, Layout::ColMajor | Layout::RowMajor));
            let l1 = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
                if i >= j {
                    gen_f64(i * 19 + j * 7 + 1)
                } else {
                    f64::NAN
                }
            });
            let l2 = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| {
                if i >= j {
                    gen_f64(i * 11 + j * 23 + 3)
                } else {
                    f64::INFINITY
                }
            });
            let zl = StridedBuf::<f64>::from_fn(n, k_other, layout, off, |i, j| {
                gen_f64(i * 13 + j * 5 + 2)
            });
            let zr = StridedBuf::<f64>::from_fn(k_other, n, layout, off, |i, j| {
                gen_f64(i * 17 + j * 9 + 4)
            });

            let k_fac = (n + 2) as f64;

            // 1. trmm_lower_left_into & trmm_lower_left_in_place
            let mut out_l =
                StridedBuf::<f64>::from_fn(n, k_other, layout, off, |_, _| f64::NEG_INFINITY);
            trmm_lower_left_into(out_l.as_mut(), l1.as_ref(), zl.as_ref(), Par::Seq, &mut ws)
                .unwrap();
            out_l.assert_sentinels_intact("trmm_lower_left_into");

            let mut inp_l =
                StridedBuf::<f64>::from_fn(n, k_other, layout, off, |i, j| zl.get(i, j));
            trmm_lower_left_in_place(l1.as_ref(), inp_l.as_mut(), Par::Seq, &mut ws).unwrap();
            inp_l.assert_sentinels_intact("trmm_lower_left_in_place");

            let (ref_l, cond_l) = ref_trmm_lower_left(l1.as_ref(), zl.as_ref());
            for j in 0..k_other {
                for i in 0..n {
                    let tol = 8.0 * k_fac * f64::EPSILON * cond_l[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                    assert_close(out_l.get(i, j), ref_l[(i, j)], tol, "trmm_lower_left_into");
                    assert_close(
                        inp_l.get(i, j),
                        ref_l[(i, j)],
                        tol,
                        "trmm_lower_left_in_place",
                    );
                }
            }

            // 2. trmm_lower_t_right_into & trmm_lower_t_right_in_place
            let mut out_r = StridedBuf::<f64>::from_fn(k_other, n, layout, off, |_, _| f64::NAN);
            trmm_lower_t_right_into(out_r.as_mut(), zr.as_ref(), l1.as_ref(), Par::Seq, &mut ws)
                .unwrap();
            out_r.assert_sentinels_intact("trmm_lower_t_right_into");

            let mut inp_r =
                StridedBuf::<f64>::from_fn(k_other, n, layout, off, |i, j| zr.get(i, j));
            trmm_lower_t_right_in_place(l1.as_ref(), inp_r.as_mut(), Par::Seq, &mut ws).unwrap();
            inp_r.assert_sentinels_intact("trmm_lower_t_right_in_place");

            let (ref_r, cond_r) = ref_trmm_lower_t_right(zr.as_ref(), l1.as_ref());
            for j in 0..n {
                for i in 0..k_other {
                    let tol = 8.0 * k_fac * f64::EPSILON * cond_r[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                    assert_close(
                        out_r.get(i, j),
                        ref_r[(i, j)],
                        tol,
                        "trmm_lower_t_right_into",
                    );
                    assert_close(
                        inp_r.get(i, j),
                        ref_r[(i, j)],
                        tol,
                        "trmm_lower_t_right_in_place",
                    );
                }
            }

            // 3. trmm_lower_lower_into & trmm_lower_lower_in_place
            let mut out_ll = StridedBuf::<f64>::from_fn(n, n, layout, off, |_, _| f64::NAN);
            trmm_lower_lower_into(out_ll.as_mut(), l1.as_ref(), l2.as_ref(), Par::Seq, &mut ws)
                .unwrap();
            out_ll.assert_sentinels_intact("trmm_lower_lower_into");

            let mut inp_ll = StridedBuf::<f64>::from_fn(n, n, layout, off, |i, j| l2.get(i, j));
            trmm_lower_lower_in_place(l1.as_ref(), inp_ll.as_mut(), Par::Seq, &mut ws).unwrap();
            inp_ll.assert_sentinels_intact("trmm_lower_lower_in_place");

            let (ref_ll, cond_ll) = ref_trmm_lower_lower(l1.as_ref(), l2.as_ref());
            for j in 0..n {
                for i in 0..n {
                    let tol =
                        8.0 * k_fac * f64::EPSILON * cond_ll[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                    assert_close(
                        out_ll.get(i, j),
                        ref_ll[(i, j)],
                        tol,
                        "trmm_lower_lower_into",
                    );
                    if i >= j {
                        assert_close(
                            inp_ll.get(i, j),
                            ref_ll[(i, j)],
                            tol,
                            "trmm_lower_lower_in_place",
                        );
                    }
                }
            }
        }
    }

    // Extreme-scale TRMM (1e-308 subnormal & 1e308 * 1e-100 -> exact 0-ULP via sum_triple_products).
    // Plus dedicated `m in [16, 32]` x `n in [5, 6, 7, 13]` sweep exercising `try_trmm_16_col_major_into`
    // 6-column strips and remainders with sNaN strict-upper `L` and NaN-initialized output.
    let snan = f64::from_bits(0x7ff0_0000_0000_05a5);
    for &m in &[16_usize, 32] {
        for &nr in &[5_usize, 6, 7, 13] {
            for &layout in &[Layout::ColMajor, Layout::PaddedColMajor] {
                let off = usize::from(matches!(layout, Layout::PaddedColMajor));
                let l1 = StridedBuf::<f64>::from_fn(m, m, layout, off, |i, j| {
                    if i >= j {
                        gen_f64(i * 23 + j * 7 + 3)
                    } else {
                        snan
                    }
                });
                let zl = StridedBuf::<f64>::from_fn(m, nr, layout, off, |i, j| {
                    gen_f64(i * 11 + j * 17 + 5)
                });
                let mut out_l = StridedBuf::<f64>::from_fn(m, nr, layout, off, |_, _| f64::NAN);
                trmm_lower_left_into(out_l.as_mut(), l1.as_ref(), zl.as_ref(), Par::Seq, &mut ws)
                    .unwrap();
                out_l.assert_sentinels_intact("trmm_lower_left m=16/32");
                let mut inp_l = StridedBuf::<f64>::from_fn(m, nr, layout, off, |i, j| zl.get(i, j));
                trmm_lower_left_in_place(l1.as_ref(), inp_l.as_mut(), Par::Seq, &mut ws).unwrap();
                inp_l.assert_sentinels_intact("trmm_lower_left_in_place m=16/32");
                let (ref_l, cond_l) = ref_trmm_lower_left(l1.as_ref(), zl.as_ref());
                let k_fac = (m + 2) as f64;
                for j in 0..nr {
                    for i in 0..m {
                        let tol =
                            8.0 * k_fac * f64::EPSILON * cond_l[(i, j)] + 4.0 * f64::MIN_POSITIVE;
                        assert_close(out_l.get(i, j), ref_l[(i, j)], tol, "trmm_lower_left 16/32");
                        assert_close(
                            inp_l.get(i, j),
                            ref_l[(i, j)],
                            tol,
                            "trmm_lower_left_in_place 16/32",
                        );
                    }
                }
            }
        }
    }
    let l_sub = Mat::from_fn(4, 4, |i, j| {
        if i >= j {
            ((i + j + 1) as f64) * 1.0e-308
        } else {
            f64::NAN
        }
    });
    let z_one = Mat::from_fn(4, 3, |i, j| if i == j { 1.0 } else { 0.5 });
    let mut out_sub = Mat::<f64>::zeros(4, 3);
    trmm_lower_left_into(
        out_sub.as_mut(),
        l_sub.as_ref(),
        z_one.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .unwrap();
    for j in 0..3 {
        for i in 0..4 {
            let exact =
                sum_triple_products((0..=i).map(|k| [l_sub[(i, k)], z_one[(k, j)], 1.0])).unwrap();
            assert_bits_eq(out_sub[(i, j)], exact, "trmm subnormal 1e-308");
        }
    }

    // Active NaN/±Inf rejected leaving destination untouched.
    let mut l_bad = Mat::from_fn(4, 4, |i, j| if i >= j { 1.0 } else { 0.0 });
    l_bad[(3, 1)] = f64::NAN;
    let out_orig = Mat::from_fn(4, 3, |i, j| (i * 3 + j + 1) as f64);
    let mut out_try = out_orig.clone();
    assert!(matches!(
        trmm_lower_left_into(
            out_try.as_mut(),
            l_bad.as_ref(),
            z_one.as_ref(),
            Par::Seq,
            &mut ws
        ),
        Err(Error::NonFiniteInput { ref name, .. }) if name == "l"
    ));
    for j in 0..3 {
        for i in 0..4 {
            assert_bits_eq(out_try[(i, j)], out_orig[(i, j)], "trmm NaN untouched");
        }
    }
}

// ============================================================================
// 10. Multi-ISA BLAS-1 & 4x4 Tile-Transpose Extended Edge & Strip Parity (#24)
// ============================================================================

#[test]
fn blas1_multi_isa_cross_lane_ties_inf_nan_order_and_wide_strip_transposes() {
    // 1. argmax_abs tie breaking across 8-lane (NEON) and 16-lane (AVX2) vector boundaries,
    //    signed zeros, subnormals, and Inf-before-NaN earliest non-finite index reporting.
    for n in [1_usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131] {
        let zeros = vec![-0.0_f64; n];
        assert_eq!(argmax_abs(&zeros).unwrap(), Some(0));

        if n >= 19 {
            let mut tied = vec![0.25_f64; n];
            tied[3] = -12.75;
            tied[11] = 12.75;
            tied[18] = -12.75;
            assert_eq!(argmax_abs(&tied).unwrap(), Some(3));

            let mut sub_tied = vec![0.0_f64; n];
            sub_tied[5] = -SUBNORMAL_F64;
            sub_tied[17] = SUBNORMAL_F64;
            assert_eq!(argmax_abs(&sub_tied).unwrap(), Some(5));

            // Inf at index 2 followed by NaN at index 18 (where NaN magnitude bits > Inf bits)
            // must still report earliest index 2!
            let mut inf_nan = vec![1.0_f64; n];
            inf_nan[2] = f64::NEG_INFINITY;
            inf_nan[18] = f64::NAN;
            assert!(matches!(
                argmax_abs(&inf_nan),
                Err(Error::NonFiniteInput { ref name, index: 2 }) if name == "x"
            ));
        }
    }

    // 2. Multi-block (n = 129, 259) dot_f32, widen_f32_to_f64, scale_into, hadamard_mul_into, xpby
    //    across unaligned offsets 0..=5 and exact exponent-ceiling boundaries (2^511, 2^1022).
    let big_mul_ok = f64::from_bits((1023 + 510) << 52);
    let big_mul_edge = f64::from_bits((1023 + 512) << 52);
    for &n in &[65_usize, 129, 259] {
        for off in 0..=5 {
            let a32 = padded_vec_f32(n, off, |i| gen_f32(i * 19 + 7));
            let b32 = padded_vec_f32(n, off, |i| gen_f32(i * 23 + 11));
            let sa = &a32[off..off + n];
            let sb = &b32[off..off + n];
            assert_bits_eq(
                dot_f32(sa, sb).unwrap(),
                ref_dot_f32(sa, sb),
                "wide dot_f32",
            );

            let mut wide = padded_vec_f64(n, off, |_| f64::NAN);
            widen_f32_to_f64(sa, &mut wide[off..off + n]).unwrap();
            assert_vec_guards_f64(&wide, off, n, "wide widen_f32_to_f64");
            for (i, &sv) in sa.iter().enumerate() {
                assert_bits_eq(wide[off + i], f64::from(sv), "wide widen_f32_to_f64");
            }

            let mut x = padded_vec_f64(n, off, |i| {
                if i % 17 == 0 {
                    big_mul_ok
                } else {
                    gen_f64(i + 3)
                }
            });
            let y = padded_vec_f64(n, off, |i| if i % 29 == 0 { big_mul_edge } else { 0.5 });
            let mut out = padded_vec_f64(n, off, |_| f64::NAN);
            hadamard_mul_into(&mut out[off..off + n], &x[off..off + n], &y[off..off + n]).unwrap();
            assert_vec_guards_f64(&out, off, n, "wide hadamard");
            for i in 0..n {
                assert_bits_eq(out[off + i], x[off + i] * y[off + i], "wide hadamard edge");
            }
            scale_into(&mut out[off..off + n], 0.25, &y[off..off + n]).unwrap();
            for i in 0..n {
                assert_bits_eq(out[off + i], 0.25 * y[off + i], "wide scale_into edge");
            }
            x[off + n - 1] = 0.25 * f64::MAX;
            let mut y_xp = y[off..off + n].to_vec();
            let y_xp_orig = y_xp.clone();
            xpby(&x[off..off + n], -0.5, &mut y_xp).unwrap();
            for i in 0..n {
                assert_bits_eq(
                    y_xp[i],
                    (-0.5_f64).mul_add(y_xp_orig[i], x[off + i]),
                    "wide xpby edge",
                );
            }
        }
    }

    // 3. Multi-128-column strip 4x4 tile transposes (65 x 131, 19 x 259) preserving custom
    //    signaling/quiet NaN payloads bit-for-bit on same-width copies and sentinel padding.
    let snan32 = f32::from_bits(0x7f80_05a5);
    let qnan32 = f32::from_bits(0x7fc0_1234);
    let snan64 = f64::from_bits(0x7ff0_0000_0000_05a5);
    for &(m, n) in &[(19_usize, 131_usize), (65, 131), (19, 259)] {
        let s32 = StridedBuf::<f32>::from_fn(m, n, Layout::PaddedColMajor, 1, |i, j| {
            match (i * 13 + j * 7) % 97 {
                0 => snan32,
                1 => qnan32,
                2 => -0.0,
                _ => gen_f32(i * 31 + j + 5),
            }
        });
        let mut d32 = StridedBuf::<f32>::from_fn(m, n, Layout::PaddedRowMajor, 3, |_, _| 0.0);
        transpose_tile_col_to_row(s32.as_ref(), d32.as_mut()).unwrap();
        d32.assert_sentinels_intact("wide f32 col_to_row");
        for i in 0..m {
            for j in 0..n {
                assert_eq!(d32.get(i, j).to_bits(), s32.get(i, j).to_bits());
            }
        }

        let mut dw64 = StridedBuf::<f64>::from_fn(m, n, Layout::PaddedRowMajor, 1, |_, _| 0.0);
        transpose_tile_col_to_row_widening(s32.as_ref(), dw64.as_mut()).unwrap();
        dw64.assert_sentinels_intact("wide f32->f64 col_to_row_widening");
        for i in 0..m {
            for j in 0..n {
                let want = f64::from(s32.get(i, j));
                let got = dw64.get(i, j);
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
            }
        }

        let s64 = StridedBuf::<f64>::from_fn(m, n, Layout::PaddedColMajor, 1, |i, j| {
            if (i * 11 + j * 5) % 89 == 0 {
                snan64
            } else {
                gen_f64(i * 29 + j + 3)
            }
        });
        let mut d64 = StridedBuf::<f64>::from_fn(m, n, Layout::PaddedRowMajor, 3, |_, _| 0.0);
        transpose_tile_col_to_row(s64.as_ref(), d64.as_mut()).unwrap();
        d64.assert_sentinels_intact("wide f64 col_to_row");
        for i in 0..m {
            for j in 0..n {
                assert_eq!(d64.get(i, j).to_bits(), s64.get(i, j).to_bits());
            }
        }
    }
}

#[test]
#[ignore = "Release throughput comparison probe (`cargo test --release -p linearspan-blas --test simd_parity -- --ignored --nocapture`)"]
fn blas1_and_tile_transpose_throughput_probe() {
    use std::hint::black_box;
    use std::time::Instant;

    let n = 4096_usize;
    let a: Vec<f64> = (0..n).map(gen_f64).collect();
    let b: Vec<f64> = (0..n).map(|i| gen_f64(i + 9999)).collect();
    let mut dst = vec![0.0_f64; n];
    let af32: Vec<f32> = (0..n).map(gen_f32).collect();
    let bf32: Vec<f32> = (0..n).map(|i| gen_f32(i + 9999)).collect();
    let mat_cm = Mat::from_fn(128, 128, |i, j| gen_f64(i * 128 + j));
    let mat32_cm = Mat::from_fn(128, 128, |i, j| gen_f32(i * 128 + j));
    let mut mat_rm = Mat::<f64>::zeros_row_major(128, 128);

    fn bench(name: &str, iters: usize, mut f: impl FnMut()) {
        for _ in 0..200 {
            f();
        }
        let mut samples = [0_u128; 9];
        for s in &mut samples {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            *s = t0.elapsed().as_nanos();
        }
        samples.sort_unstable();
        let med_ns = samples[4] as f64 / iters as f64;
        println!("{name:<38}: {med_ns:8.1} ns/call");
    }

    bench("vec_add_into (N=4096)", 10_000, || {
        vec_add_into(black_box(&mut dst), black_box(&a), black_box(&b)).unwrap();
    });
    bench("scale_into (N=4096)", 10_000, || {
        scale_into(black_box(&mut dst), black_box(1.375), black_box(&a)).unwrap();
    });
    bench("hadamard_mul_into (N=4096)", 10_000, || {
        hadamard_mul_into(black_box(&mut dst), black_box(&a), black_box(&b)).unwrap();
    });
    bench("widen_f32_to_f64 (N=4096)", 10_000, || {
        widen_f32_to_f64(black_box(&af32), black_box(&mut dst)).unwrap();
    });
    bench("dot_f32 (N=4096)", 10_000, || {
        black_box(dot_f32(black_box(&af32), black_box(&bf32)).unwrap());
    });
    bench("argmax_abs (N=4096)", 10_000, || {
        black_box(argmax_abs(black_box(&a)).unwrap());
    });
    bench("transpose_tile_col_to_row f64 128x128", 5_000, || {
        transpose_tile_col_to_row(black_box(mat_cm.as_ref()), black_box(mat_rm.as_mut())).unwrap();
    });
    bench("transpose_tile_widening f32->f64 128x128", 5_000, || {
        transpose_tile_col_to_row_widening(
            black_box(mat32_cm.as_ref()),
            black_box(mat_rm.as_mut()),
        )
        .unwrap();
    });
}
