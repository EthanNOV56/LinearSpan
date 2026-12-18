//! Ordered four-column updates for packed Cholesky panels.
//! Each of four columns holds four or eight rows.
use linearspan_blas::{blas1::with_fma, blas3::syrk_lower_into};
use linearspan_core::{MatMut, MatRef, Par, Result, Workspace};

type Quad = [f64; 4];
type Tile<const H: usize = 4> = [[f64; H]; 4];
type Input<'a> = Option<(&'a [f64], usize)>;

#[inline(always)]
fn update<const H: usize>(tile: &mut Tile<H>, coeff: &Quad, values: &[f64; H]) {
    for col in 0..4 {
        for row in 0..H {
            tile[col][row] = (-coeff[col]).mul_add(values[row], tile[col][row]);
        }
    }
}

#[inline(always)]
fn values<const H: usize>(src: &[f64], start: usize) -> &[f64; H] {
    &src[start..].as_chunks::<H>().0[0]
}

#[inline(always)]
fn updated<const H: usize>(
    initial: Input<'_>,
    left: &[f64],
    first: usize,
    pitch: usize,
    row: usize,
    block: &[f64],
) -> Tile<H> {
    let (src, ld) = initial.unwrap_or((block, pitch));
    let mut tile: Tile<H> = std::array::from_fn(|c| *values(src, c * ld + row));
    for col in left.chunks_exact(pitch) {
        update(&mut tile, values(col, first), values(col, row));
    }
    tile
}

/// Divide one column and apply it to the unprocessed columns.
#[inline(always)]
fn solve_step<const K: usize, const H: usize>(tile: &mut Tile<H>, top: Quad) {
    for x in &mut tile[K] {
        *x /= top[K];
    }
    for col in K + 1..4 {
        for i in 0..H {
            tile[col][i] = (-top[col]).mul_add(tile[K][i], tile[col][i]);
        }
    }
}

#[inline(always)]
fn finish_tile<const H: usize>(
    block: &mut [f64],
    pitch: usize,
    row: usize,
    mut tile: Tile<H>,
    top: &Tile,
) {
    solve_step::<1, H>(&mut tile, top[1]);
    solve_step::<2, H>(&mut tile, top[2]);
    solve_step::<3, H>(&mut tile, top[3]);
    for (j, values) in tile.into_iter().enumerate() {
        block[j * pitch + row..].as_chunks_mut::<H>().0[0] = values;
    }
}

/// Solve the next four columns of one independent row strip and
/// keep the result in the same pack used by the rank update.
#[inline(always)]
pub(super) fn solve_strip<const H: usize>(
    diagonal: &[[f64; super::CHOL_NB]; super::CHOL_NB],
    pack: &mut [[f64; H]; super::CHOL_NB],
    j: usize,
    mut tile: Tile<H>,
) -> Tile<H> {
    let part = j / 4;
    for p in 0..j {
        update(&mut tile, &diagonal[p].as_chunks::<4>().0[part], &pack[p]);
    }
    solve_step::<0, H>(&mut tile, diagonal[j].as_chunks::<4>().0[part]);
    solve_step::<1, H>(&mut tile, diagonal[j + 1].as_chunks::<4>().0[part]);
    solve_step::<2, H>(&mut tile, diagonal[j + 2].as_chunks::<4>().0[part]);
    solve_step::<3, H>(&mut tile, diagonal[j + 3].as_chunks::<4>().0[part]);
    pack.as_chunks_mut::<4>().0[part] = tile;
    tile
}

/// Return false before changing the block if the columns must be
/// evaluated individually. GEMV skips zero coefficients (significant for
/// signed zero), and a bad pivot can follow an earlier overflowing division.
#[inline(always)]
fn group<const H: usize>(
    initial: Input<'_>,
    left: &[f64],
    block: &mut [f64],
    first: usize,
    pitch: usize,
) -> bool {
    let (src, ld) = initial.unwrap_or((block, pitch));
    let diagonal: [&Quad; 4] = std::array::from_fn(|j| values(src, j * ld + first));
    // Accumulate the negative sums of squares from -0. Off-diagonals
    // start from A itself. Each entry sees k in the same order as GEMV.
    let mut top = [
        [-0., diagonal[0][1], diagonal[0][2], diagonal[0][3]],
        [0., -0., diagonal[1][2], diagonal[1][3]],
        [0., 0., -0., diagonal[2][3]],
        [0., 0., 0., -0.],
    ];
    for col in left.chunks_exact(pitch) {
        let p = values(col, first);
        if p.iter().fold(false, |any, v| any | (*v == 0.)) {
            return false;
        }
        update(&mut top, p, p);
    }

    // Finish the diagonal tile in registers before writing any of it.
    let [
        [s0, r10, r20, r30],
        [_, s1, r21, r31],
        [_, _, s2, r32],
        [_, _, _, s3],
    ] = top;
    let p0 = (diagonal[0][0] + s0).sqrt();
    let l10 = r10 / p0;
    let l20 = r20 / p0;
    let l30 = r30 / p0;
    let p1 = (diagonal[1][1] + (-l10).mul_add(l10, s1)).sqrt();
    // The first tile below the diagonal depends only on the prefix.
    // Solve its first column as soon as p0 is available, retaining
    // the entire tile locally until the pivot checks are complete.
    let mut next =
        (first + 4 < pitch).then(|| updated::<4>(initial, left, first, pitch, first + 4, block));
    if let Some(tile) = next.as_mut() {
        solve_step::<0, 4>(tile, [p0, l10, l20, l30]);
    }
    let l21 = (-l10).mul_add(l20, r21) / p1;
    let l31 = (-l10).mul_add(l30, r31) / p1;
    let p2 = (diagonal[2][2] + (-l21).mul_add(l21, (-l20).mul_add(l20, s2))).sqrt();
    let l32 = (-l21).mul_add(l31, (-l20).mul_add(l30, r32)) / p2;
    let s3 = (-l32).mul_add(l32, (-l31).mul_add(l31, (-l30).mul_add(l30, s3)));
    let p3 = (diagonal[3][3] + s3).sqrt();
    // The square root of every finite positive f64 is normal, even
    // for the smallest subnormal. Negative arguments give NaN.
    if ![p0, p1, p2, p3].iter().all(|x| x.is_normal())
        || [l10, l20, l30, l21, l31, l32].contains(&0.)
    {
        return false;
    }
    let top = [
        [p0, l10, l20, l30],
        [0., p1, l21, l31],
        [0., 0., p2, l32],
        [0., 0., 0., p3],
    ];
    for j in 0..4 {
        block[j * pitch + first..].as_chunks_mut::<4>().0[0][j..].copy_from_slice(&top[j][j..]);
    }

    if let Some(tile) = next {
        finish_tile(block, pitch, first + 4, tile, &top);
    }
    // Beyond the first tile the solved pivots are all available.
    // Pair adjacent four-row tiles where the panel has room. Keep a
    // single four-row kernel for short buffers and the final fringe.
    let mut row = first + 8;
    while H > 4 && row + H <= pitch {
        let mut tile = updated::<H>(initial, left, first, pitch, row, block);
        solve_step::<0, H>(&mut tile, top[0]);
        finish_tile(block, pitch, row, tile, &top);
        row += H;
    }
    for row in (row..pitch).step_by(4) {
        let mut tile = updated::<4>(initial, left, first, pitch, row, block);
        solve_step::<0, 4>(&mut tile, top[0]);
        finish_tile(block, pitch, row, tile, &top);
    }
    true
}

/// Stop before the first disputed group. On a full square block starting
/// at zero, completion also certifies the strict lower triangle has no
/// zeros. Each entry occurred in a diagonal tile or as a prefix coefficient.
pub(super) fn groups<const H: usize>(
    original: Input<'_>,
    data: &mut [f64],
    n: usize,
    width: usize,
    lead: usize,
) -> usize {
    with_fma(
        #[inline(always)]
        || {
            let mut j = lead;
            while j + 4 <= width {
                let (left, right) = data.split_at_mut(j * n);
                if !group::<H>(
                    original.map(|(s, ld)| (&s[j * ld..], ld)),
                    left,
                    &mut right[..4 * n],
                    j,
                    n,
                ) {
                    break;
                }
                j += 4;
            }
            j
        },
    )
}

/// The optional original supplies columns at their input stride. In-place
/// panels already contain their validated inputs. H is the height
/// of an independent strip below the diagonal, four or eight.
pub(super) fn factor<const H: usize>(
    original: Input<'_>,
    data: &mut [f64],
    n: usize,
    width: usize,
    offset: usize,
) -> Result<()> {
    let single = |j: usize, data: &mut [f64]| {
        let (left, right) = data.split_at_mut(j * n);
        if let Some((src, ld)) = original {
            right[j..n].copy_from_slice(&src[j * ld + j..j * ld + n]);
        }
        super::factor_panel_column(left, n, &mut right[..n], j, offset + j)
    };
    // Place the fringe first so each remaining column ends in full tiles.
    let lead = (n % 4).min(width);
    for j in 0..lead {
        single(j, data)?;
    }
    let done = groups::<H>(original, data, n, width, lead);
    // Every off-diagonal in a completed square prefix participates in
    // its row's sum of squares. A nonfinite entry makes that pivot invalid.
    // Only the rectangle below the prefix still needs an explicit scan,
    // in column order to preserve the first failing division.
    if done < n {
        for (j, col) in data.chunks_exact(n).take(done).enumerate() {
            if !col[done..].iter().fold(true, |ok, v| ok & v.is_finite()) {
                return Err(super::column_overflow(offset + j));
            }
        }
        for j in done..width {
            single(j, data)?;
        }
    }
    Ok(())
}

// Cap the temporary Schur complement at 2 KiB.
const TAIL: usize = 16;
pub(super) const STACK_LIMIT: usize = super::CHOL_NB + TAIL;

/// Read the private factor directly from a packed input. Beyond one panel,
/// keep the same BLAS rank update and round it before the next factor.
/// Copy back a failed panel's completed prefix for the pivot probe too.
fn owned(src: &[f64], dst: &mut [f64], n: usize) -> Result<()> {
    let width = super::PANEL_CAPACITY.min(n);
    let (panel, columns) = dst.split_at_mut(width * n);
    factor::<8>(Some((src, n)), panel, n, width, 0)?;
    let rem = n - width;
    if rem == 0 {
        return Ok(());
    }
    let mut tmp = [0.; TAIL * TAIL];
    let buf = &mut tmp[..rem * rem];
    for (j, col) in buf.chunks_exact_mut(rem).enumerate() {
        let start = (width + j) * n + width;
        col[j..].copy_from_slice(&src[start + j..start + rem]);
    }
    let l21 = MatRef::from_strided_slice(&panel[width..], rem, width, 1, n)?;
    let c = MatMut::from_col_major_slice_mut(buf, rem, rem)?;
    syrk_lower_into(1., c, -1., l21, Par::Seq, &mut Workspace::new())?;
    let result = factor::<4>(None, buf, rem, rem, width);
    for (j, col) in buf.chunks_exact(rem).enumerate() {
        columns[j * n + width + j..j * n + n].copy_from_slice(&col[j..]);
    }
    result
}

/// For packed input a successful private factor validates every active
/// value. A nonfinite entry survives ordered subtraction and division by
/// positive finite pivots. On failure, scan the untouched input first
/// to report the canonical column-major error before checking pivots.
#[inline]
pub(super) fn checked(src: &[f64], dst: &mut [f64], n: usize) -> Result<()> {
    let result = owned(src, dst, n);
    verify(src, dst, n, result)
}

#[inline]
fn verify(src: &[f64], dst: &mut [f64], n: usize, result: Result<()>) -> Result<()> {
    if result.is_ok()
        && super::pivot::bounded(n, |i| {
            let k = i * (n + 1);
            (src[k], dst[k])
        })
    {
        return Ok(());
    }
    check_disputed(src, dst, n, result)
}

#[cold]
fn check_disputed(src: &[f64], dst: &mut [f64], n: usize, result: Result<()>) -> Result<()> {
    let original = MatRef::from_col_major_slice(&src[..n * n], n, n)?;
    if result.is_err() {
        super::validate_finite_lower_mat_named("a", original)?;
    }
    let mut work = [0.; 3 * STACK_LIMIT];
    let (diag, sums) = work[..3 * n].split_at_mut(n);
    super::pivot::save_diagonal(original, diag);
    let out = MatMut::from_col_major_slice_mut(dst, n, n)?;
    super::pivot::probe(out, Some(original), diag, sums, result)
}

/// Stage short packed factors with a zero upper triangle. The source
/// stays available for exact pivot certification until the single commit.
pub(super) fn staged(data: &mut [f64], n: usize) -> Result<()> {
    #[inline(always)]
    fn run<const H: usize>(data: &mut [f64], n: usize, buf: &mut [f64]) -> Result<()> {
        let dst = &mut buf[..data.len()];
        // A staged matrix fits in one panel, so no rank update is needed.
        let result = factor::<H>(Some((data, n)), dst, n, n, 0);
        verify(data, dst, n, result)?;
        // Bound each writeback to the short-copy range.
        if data.len() <= SMALL {
            data.copy_from_slice(dst);
        } else {
            for (chunk, src) in data.chunks_mut(SMALL).zip(dst.chunks(SMALL)) {
                chunk.copy_from_slice(src);
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn short<const LEN: usize>(data: &mut [f64], n: usize) -> Result<()> {
        #[repr(align(64))]
        struct Aligned<T>(T);
        let mut buf = Aligned([0.; LEN]);
        run::<4>(data, n, &mut buf.0)
    }

    // Keep each clear within the same bound as a short writeback.
    // Five contiguous arrays leave room for alignment padding while
    // keeping each clear below the short-copy bound.
    #[inline(never)]
    fn large<const BLOCK: usize>(data: &mut [f64], n: usize) -> Result<()> {
        #[inline(never)]
        fn cleared<const LEN: usize>() -> [f64; LEN] {
            [0.; LEN]
        }
        let mut buf = [
            cleared::<BLOCK>(),
            cleared(),
            cleared(),
            cleared(),
            cleared(),
        ];
        let buf = buf.as_flattened_mut();
        // An implementation may decline to compute an alignment offset.
        // In that case the ordinary array alignment suffices.
        let offset = buf.as_ptr().align_offset(ALIGN);
        let leading = if offset <= PAD { offset } else { 0 };
        run::<8>(data, n, &mut buf[leading..])
    }

    // Double capacity from the initial 1 KiB, allowing up to one
    // four-value vector of padding for larger buffers.
    const ALIGN: usize = size_of::<Quad>();
    const PAD: usize = ALIGN / size_of::<f64>() - 1;
    const TINY: usize = 1024 / size_of::<f64>();
    const SMALL: usize = 2 * TINY;
    const MEDIUM: usize = 2 * SMALL;
    const FULL: usize = super::CHOL_SMALL_THRESHOLD * super::CHOL_SMALL_THRESHOLD;
    if data.len() <= TINY {
        short::<TINY>(data, n)
    } else if data.len() <= SMALL {
        short::<SMALL>(data, n)
    } else if data.len() <= MEDIUM {
        large::<{ (MEDIUM + PAD).div_ceil(5) }>(data, n)
    } else {
        large::<{ (FULL + PAD).div_ceil(5) }>(data, n)
    }
}
