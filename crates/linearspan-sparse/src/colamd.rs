//! Pure-Rust Column Approximate Minimum Degree (COLAMD; Davis, Gilbert, Larimore & Ng,
//! ACM TOMS Algorithm 836) fill-reducing column ordering for general $m \times n$ sparse
//! CSC matrices.
//!
//! 1. **Bipartite quotient graph (zero $A^\top A$ materialization):** Every row of $A$ acts
//!    directly as a clique over its nonzero columns, keeping column lists in place (`col_iw`)
//!    and row lists bounded and compactable (`row_iw`).
//! 2. **Dense deferral & null-column placement:** Dense rows ($> \tau_{\text{row}}$) and
//!    dense columns ($> \tau_{\text{col}}$) are deferred out of the quotient graph; empty
//!    columns (`nnz == 0`) are placed last.
//! 3. **Column elimination tree postordering:** Exact column elimination tree of
//!    $(A Q)^\top (A Q)$ via virtual path compression, iteratively postordered (zero recursion).

use linearspan_core::{Error, Float, Result};

use crate::csc::CscView;

const NONE32: u32 = u32::MAX;
const MAX_COLAMD_SCRATCH_BYTES: usize = 4 * 1024 * 1024;
const COLAMD_DENSE_FACTOR: f64 = 10.0;
const MIN_DENSE_THRESHOLD: usize = 16;

/// Fill-reducing column permutation computed by Column Approximate Minimum Degree (COLAMD).
///
/// For an $m \times n$ matrix $A$, permuting columns by [`perm`](Self::perm) forms $A Q$
/// with $(A Q)_{:, k} = A_{:, \text{perm}\[k\]}$ and inverse mapping
/// `inv_perm[perm[k]] == k`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColamdOrder {
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
}

impl ColamdOrder {
    /// Fill-reducing column elimination order of length `ncols` (`perm[k]` is the original
    /// column index placed at permuted column position `k`, so
    /// $(A Q)_{:, k} = A_{:, \text{perm}\[k\]}$).
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse column permutation of length `ncols` mapping original column `j` to its
    /// permuted position `k = inv_perm[j]` (`inv_perm[perm[k]] == k`).
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// Number of columns (`ncols`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    /// Returns `true` if `ncols == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }
}

/// Compute a Column Approximate Minimum Degree (COLAMD; Davis, Gilbert, Larimore & Ng,
/// ACM TOMS Algorithm 836) fill-reducing column permutation for an $m \times n$
/// (`nrows × ncols`) CSC sparsity pattern `(col_ptr, row_idx)`, postordered by its
/// column elimination tree.
///
/// Duplicate or unsorted row indices within individual columns are canonicalized
/// deterministically. Empty columns (`nnz == 0`) are placed last so nonsingular column
/// prefixes appear first.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `ncols + 1` overflows `usize`, `col_ptr[0] != 0`,
///   `col_ptr` is not monotonically non-decreasing, or any entry of `row_idx` is `>= nrows`,
/// - [`Error::DimensionMismatch`] if `col_ptr.len() != ncols + 1` or `row_idx.len() != col_ptr[ncols]`,
/// - [`Error::AllocationFailed`] if scratch or output allocation fails, or
/// - [`Error::NumericalInstability`] if `nrows`, `ncols`, or quotient-graph index bounds
///   exceed `u32::MAX - 1`.
pub fn colamd_order(
    nrows: usize,
    ncols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Result<ColamdOrder> {
    validate_csc_pattern(nrows, ncols, col_ptr, row_idx)?;
    colamd_order_validated(nrows, ncols, col_ptr, row_idx, false)
}

/// Compute a Column Approximate Minimum Degree (COLAMD) fill-reducing column permutation
/// from a validated [`CscView`] of arbitrary shape `(nrows, ncols)`.
///
/// # Errors
///
/// Propagates [`Error::AllocationFailed`] or [`Error::NumericalInstability`] from [`colamd_order`].
#[inline]
pub fn colamd_order_csc<T: Float>(a: CscView<'_, T>) -> Result<ColamdOrder> {
    colamd_order_validated(a.nrows(), a.ncols(), a.col_ptr(), a.row_idx(), true)
}

#[inline]
fn reset_vec<T: Copy>(buf: &mut Vec<T>, len: usize, val: T) -> Result<()> {
    buf.clear();
    crate::reserve_len(buf, len)?;
    buf.resize(len, val);
    Ok(())
}

fn validate_csc_pattern(
    nrows: usize,
    ncols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Result<()> {
    let expected = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
        detail: "CSC column count overflows usize when adding 1".to_owned(),
    })?;
    if col_ptr.len() != expected {
        return Err(Error::DimensionMismatch {
            context: "CSC col_ptr length".to_owned(),
            expected,
            actual: col_ptr.len(),
        });
    }
    if col_ptr[0] != 0 {
        return Err(Error::InvalidInput {
            detail: format!("CSC col_ptr[0] must be 0, got {}", col_ptr[0]),
        });
    }
    if let Some((col, w)) = col_ptr.windows(2).enumerate().find(|(_, w)| w[1] < w[0]) {
        return Err(Error::InvalidInput {
            detail: format!("CSC col_ptr decreases at column {col}: {} > {}", w[0], w[1]),
        });
    }
    let nnz = col_ptr[ncols];
    if row_idx.len() != nnz {
        return Err(Error::DimensionMismatch {
            context: "CSC row_idx length".to_owned(),
            expected: nnz,
            actual: row_idx.len(),
        });
    }
    if let Some((pos, &row)) = row_idx.iter().enumerate().find(|(_, r)| **r >= nrows) {
        return Err(Error::InvalidInput {
            detail: format!("CSC row index {row} at offset {pos} >= nrows ({nrows})"),
        });
    }
    Ok(())
}

#[inline]
fn dense_threshold(limit: usize, base: usize) -> usize {
    let scaled = (COLAMD_DENSE_FACTOR * (base as f64).sqrt()).floor();
    if !scaled.is_finite() || scaled >= limit as f64 {
        limit
    } else {
        (scaled as usize).max(MIN_DENSE_THRESHOLD).min(limit)
    }
}

fn identity_order(ncols: usize) -> Result<ColamdOrder> {
    let (mut perm, mut inv_perm) = (Vec::new(), Vec::new());
    crate::reserve_len(&mut perm, ncols)?;
    crate::reserve_len(&mut inv_perm, ncols)?;
    perm.extend(0..ncols);
    inv_perm.extend(0..ncols);
    Ok(ColamdOrder { perm, inv_perm })
}

/// Linear-time two-pass radix/stamp canonicalization sorting and deduplicating each column's
/// row indices while computing exact row degrees in `row_deg`.
#[cold]
#[inline(never)]
fn canonicalize_unsorted_csc(
    nrows: usize,
    ncols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    row_deg: &mut Vec<usize>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    reset_vec(row_deg, nrows, 0)?;
    let mut clean_col_ptr = crate::filled_vec(ncols + 1, 0_usize)?;
    let mut stamp = crate::filled_vec(nrows, 0_u32)?;
    for (c, win) in col_ptr.windows(2).enumerate() {
        let tag = (c + 1) as u32;
        for &r in &row_idx[win[0]..win[1]] {
            if stamp[r] != tag {
                stamp[r] = tag;
                row_deg[r] += 1;
                clean_col_ptr[c + 1] += 1;
            }
        }
    }
    let mut row_ptr = crate::filled_vec(nrows + 1, 0_usize)?;
    for r in 0..nrows {
        row_ptr[r + 1] = row_ptr[r] + row_deg[r];
    }
    for c in 0..ncols {
        clean_col_ptr[c + 1] += clean_col_ptr[c];
    }
    let clean_nnz = clean_col_ptr[ncols];
    let mut row_cols = crate::filled_vec(clean_nnz, 0_u32)?;
    let mut write = crate::filled_vec(nrows.max(ncols), 0_usize)?;
    write[..nrows].copy_from_slice(&row_ptr[..nrows]);
    stamp.fill(0);
    for (c, win) in col_ptr.windows(2).enumerate() {
        let tag = (c + 1) as u32;
        for &r in &row_idx[win[0]..win[1]] {
            if stamp[r] != tag {
                stamp[r] = tag;
                row_cols[write[r]] = c as u32;
                write[r] += 1;
            }
        }
    }
    let mut clean_row_idx = crate::filled_vec(clean_nnz, 0_usize)?;
    write[..ncols].copy_from_slice(&clean_col_ptr[..ncols]);
    for (r, win) in row_ptr.windows(2).enumerate() {
        for &c32 in &row_cols[win[0]..win[1]] {
            let cu = c32 as usize;
            clean_row_idx[write[cu]] = r;
            write[cu] += 1;
        }
    }
    Ok((clean_col_ptr, clean_row_idx))
}

#[derive(Clone, Copy, Default)]
struct Col {
    start: u32,
    len: u32,
    thickness: u32,
    score: u32,
    visited: u32,
    prev: u32,
    // Degree-bucket successor while queued; hash-bucket chain link during supercolumn detection.
    next: u32,
}

#[derive(Clone, Copy, Default)]
struct Row {
    start: u32,
    len: u32,
    mass: u32,
    mark: u32,
    ext_mass: u32,
    alive: bool,
}

#[derive(Default)]
struct ColamdScratch {
    usize_buf: Vec<usize>, // row degrees before elimination; postorder subtree sizes after
    null_cols: Vec<usize>,
    cols: Vec<Col>,
    rows: Vec<Row>,
    col_iw: Vec<u32>,
    row_iw: Vec<u32>,
    row_iw_scratch: Vec<u32>,
    row_write: Vec<u32>,
    bucket_head: Vec<u32>,
    member_next: Vec<u32>,
    member_tail: Vec<u32>,
    rp: Vec<u32>,
    lp: Vec<u32>,
    survivors: Vec<u32>,
    row_stamp: Vec<u32>,
    row_stamp_tag: u32,
    hash_head: Vec<(u32, u32)>,
    hash_tag: u32,
    dense_cols: Vec<(u32, u32)>,
}

impl ColamdScratch {
    fn capacity_bytes(&self) -> usize {
        let u32_caps = self.col_iw.capacity()
            + self.row_iw.capacity()
            + self.row_iw_scratch.capacity()
            + self.row_write.capacity()
            + self.bucket_head.capacity()
            + self.member_next.capacity()
            + self.member_tail.capacity()
            + self.rp.capacity()
            + self.lp.capacity()
            + self.survivors.capacity()
            + self.row_stamp.capacity();
        (self.usize_buf.capacity() + self.null_cols.capacity()) * size_of::<usize>()
            + self.cols.capacity() * size_of::<Col>()
            + self.rows.capacity() * size_of::<Row>()
            + u32_caps * size_of::<u32>()
            + (self.hash_head.capacity() + self.dense_cols.capacity()) * size_of::<(u32, u32)>()
    }
}

fn with_colamd_scratch<R>(f: impl FnOnce(&mut ColamdScratch) -> Result<R>) -> Result<R> {
    std::thread_local! {
        static CACHE: core::cell::RefCell<ColamdScratch> =
            core::cell::RefCell::new(ColamdScratch::default());
    }
    struct Trim<'a>(&'a mut ColamdScratch);
    impl Drop for Trim<'_> {
        fn drop(&mut self) {
            if self.0.capacity_bytes() > MAX_COLAMD_SCRATCH_BYTES {
                *self.0 = ColamdScratch::default();
            }
        }
    }
    CACHE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(Trim(&mut guard).0),
        Err(_) => f(&mut ColamdScratch::default()),
    })
}

#[inline(always)]
const fn hash_id(x: u32) -> u32 {
    let h = x.wrapping_mul(0x9E37_79B9);
    h ^ (h >> 16)
}

#[inline(always)]
fn next_epoch<T: Copy>(tag: &mut u32, buf: &mut [T], zero: T) -> u32 {
    if *tag == u32::MAX {
        buf.fill(zero);
        *tag = 1;
    } else {
        *tag += 1;
    }
    *tag
}

/// Degree-bucket doubly linked list for $O(1)$ minimum-score pivot selection and updates.
struct DegreeBuckets<'a> {
    head: &'a mut [u32],
    min_deg: usize,
}

impl<'a> DegreeBuckets<'a> {
    #[inline(always)]
    fn insert(&mut self, cols: &mut [Col], c: u32) {
        let bucket = cols[c as usize].score as usize;
        let old_head = self.head[bucket];
        cols[c as usize].prev = NONE32;
        cols[c as usize].next = old_head;
        if old_head != NONE32 {
            cols[old_head as usize].prev = c;
        }
        self.head[bucket] = c;
        self.min_deg = self.min_deg.min(bucket);
    }

    #[inline(always)]
    fn remove(&mut self, cols: &mut [Col], c: u32) {
        let col = cols[c as usize];
        if col.prev == NONE32 {
            self.head[col.score as usize] = col.next;
        } else {
            cols[col.prev as usize].next = col.next;
        }
        if col.next != NONE32 {
            cols[col.next as usize].prev = col.prev;
        }
    }

    #[inline(always)]
    fn pop_min(&mut self, cols: &mut [Col]) -> Option<u32> {
        while self.min_deg < self.head.len() && self.head[self.min_deg] == NONE32 {
            self.min_deg += 1;
        }
        let &c = self.head.get(self.min_deg)?;
        self.remove(cols, c);
        Some(c)
    }
}

/// Pack all live rows (`row.alive`) keeping only live supercolumns (`col.thickness > 0`)
/// into the front of `row_iw`, ensuring at least `extra_needed` free slots remain.
#[cold]
#[inline(never)]
fn compact_row_iw(
    rows: &mut [Row],
    cols: &[Col],
    row_iw: &mut Vec<u32>,
    scratch: &mut Vec<u32>,
    extra_needed: usize,
) -> Result<()> {
    scratch.clear();
    crate::reserve_len(scratch, row_iw.capacity())?;
    for row in rows.iter_mut() {
        if !row.alive {
            continue;
        }
        let new_start = scratch.len() as u32;
        let rs = row.start as usize;
        for &c32 in &row_iw[rs..rs + row.len as usize] {
            if cols[c32 as usize].thickness != 0 {
                scratch.push(c32);
            }
        }
        let new_len = scratch.len() - new_start as usize;
        row.start = new_start;
        row.len = new_len as u32;
        row.alive = new_len != 0;
    }
    core::mem::swap(row_iw, scratch);
    if row_iw.capacity() - row_iw.len() < extra_needed {
        let needed = row_iw
            .len()
            .checked_add(extra_needed)
            .filter(|&v| v < NONE32 as usize)
            .ok_or_else(|| Error::NumericalInstability {
                detail: "COLAMD row workspace exceeded u32::MAX - 1".to_owned(),
            })?;
        crate::reserve_len(row_iw, needed)?;
    }
    Ok(())
}

/// Exact unordered set equality of two equal-length compacted live-row lists.
#[inline(always)]
fn same_row_set(a: &[u32], b: &[u32], stamp: &mut [u32], tag: &mut u32) -> bool {
    match a.len() {
        0 => true,
        1 => a[0] == b[0],
        2 => (a[0] == b[0] && a[1] == b[1]) || (a[0] == b[1] && a[1] == b[0]),
        _ => {
            let t = next_epoch(tag, stamp, 0);
            for &r in a {
                stamp[r as usize] = t;
            }
            b.iter().all(|&r| stamp[r as usize] == t)
        }
    }
}

fn colamd_order_validated(
    nrows: usize,
    ncols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    already_canonical: bool,
) -> Result<ColamdOrder> {
    if ncols == 0 {
        return identity_order(0);
    }
    if nrows >= NONE32 as usize || ncols >= NONE32 as usize {
        return Err(Error::NumericalInstability {
            detail: "COLAMD matrix dimension exceeded u32::MAX - 1".to_owned(),
        });
    }
    if nrows == 0 || col_ptr[ncols] == 0 || ncols == 1 {
        return identity_order(ncols);
    }

    with_colamd_scratch(|scratch| {
        let (owned_ptr, owned_rows);
        let (clean_col_ptr, clean_row_idx) = if already_canonical
            || col_ptr
                .windows(2)
                .all(|w| row_idx[w[0]..w[1]].windows(2).all(|p| p[0] < p[1]))
        {
            reset_vec(&mut scratch.usize_buf, nrows, 0)?;
            for &r in row_idx {
                scratch.usize_buf[r] += 1;
            }
            (col_ptr, row_idx)
        } else {
            let (c_ptr, c_rows) =
                canonicalize_unsorted_csc(nrows, ncols, col_ptr, row_idx, &mut scratch.usize_buf)?;
            owned_ptr = c_ptr;
            owned_rows = c_rows;
            (owned_ptr.as_slice(), owned_rows.as_slice())
        };
        run_colamd_with_scratch(nrows, ncols, clean_col_ptr, clean_row_idx, scratch)
    })
}

fn init_bipartite_graph(
    nrows: usize,
    ncols: usize,
    clean_col_ptr: &[usize],
    clean_row_idx: &[usize],
    s: &mut ColamdScratch,
) -> Result<u32> {
    let tau_row = dense_threshold(ncols, ncols);
    let tau_col = dense_threshold(nrows, nrows.min(ncols));

    reset_vec(&mut s.rows, nrows, Row::default())?;
    for (row, &deg) in s.rows[..nrows].iter_mut().zip(&s.usize_buf[..nrows]) {
        row.alive = deg > 0 && deg <= tau_row;
    }
    reset_vec(&mut s.cols, ncols, Col::default())?;
    s.null_cols.clear();
    s.dense_cols.clear();

    let (mut sparse_nnz, mut n_active) = (0_usize, 0_u32);
    for (c, win) in clean_col_ptr.windows(2).enumerate() {
        let col_rows = &clean_row_idx[win[0]..win[1]];
        if col_rows.is_empty() {
            s.null_cols.push(c);
            continue;
        }
        let sparse_deg = col_rows.iter().filter(|&&r| s.rows[r].alive).count();
        if sparse_deg > tau_col {
            s.dense_cols.push((col_rows.len() as u32, c as u32));
        } else {
            s.cols[c].thickness = 1;
            s.cols[c].len = sparse_deg as u32;
            sparse_nnz += sparse_deg;
            n_active += 1;
        }
    }
    s.dense_cols.sort_unstable();

    let row_iw_cap = sparse_nnz
        .checked_add(sparse_nnz / 5)
        .and_then(|v| nrows.checked_mul(2).and_then(|r2| v.checked_add(r2)))
        .and_then(|v| v.checked_add(16))
        .filter(|&cap| cap < NONE32 as usize)
        .ok_or_else(|| Error::NumericalInstability {
            detail: "COLAMD row workspace index exceeded u32::MAX - 1".to_owned(),
        })?;

    s.col_iw.clear();
    crate::reserve_len(&mut s.col_iw, sparse_nnz)?;
    for (c, win) in clean_col_ptr.windows(2).enumerate() {
        if s.cols[c].thickness == 0 {
            continue;
        }
        s.cols[c].start = s.col_iw.len() as u32;
        for &r in &clean_row_idx[win[0]..win[1]] {
            if s.rows[r].alive {
                s.col_iw.push(r as u32);
                s.rows[r].len += 1;
            }
        }
    }

    s.row_iw.clear();
    crate::reserve_len(&mut s.row_iw, row_iw_cap)?;
    s.row_iw.resize(sparse_nnz, 0);
    s.row_write.clear();
    crate::reserve_len(&mut s.row_write, nrows)?;
    let mut offset = 0_u32;
    for row in &mut s.rows[..nrows] {
        row.alive &= row.len != 0;
        row.start = offset;
        row.mass = row.len;
        s.row_write.push(offset);
        offset += row.len;
    }
    for (c, col) in s.cols[..ncols].iter().enumerate() {
        if col.thickness == 0 {
            continue;
        }
        let cs = col.start as usize;
        for &r32 in &s.col_iw[cs..cs + col.len as usize] {
            let pos = s.row_write[r32 as usize] as usize;
            s.row_iw[pos] = c as u32;
            s.row_write[r32 as usize] = (pos + 1) as u32;
        }
    }
    Ok(n_active)
}

fn run_colamd_with_scratch(
    nrows: usize,
    ncols: usize,
    clean_col_ptr: &[usize],
    clean_row_idx: &[usize],
    s: &mut ColamdScratch,
) -> Result<ColamdOrder> {
    let n_active = init_bipartite_graph(nrows, ncols, clean_col_ptr, clean_row_idx, s)?;
    reset_vec(&mut s.bucket_head, ncols + 1, NONE32)?;
    reset_vec(&mut s.member_next, ncols, NONE32)?;
    s.member_tail.clear();
    crate::reserve_len(&mut s.member_tail, ncols)?;
    s.member_tail.extend(0..ncols as u32);
    if s.row_stamp.len() < nrows {
        crate::reserve_len(&mut s.row_stamp, nrows)?;
        s.row_stamp.resize(nrows, 0);
    }
    let hash_len = ncols.div_ceil(4).next_power_of_two();
    if s.hash_head.len() < hash_len {
        crate::reserve_len(&mut s.hash_head, hash_len)?;
        s.hash_head.resize(hash_len, (0, 0));
    }

    let mut raw_perm = Vec::new();
    crate::reserve_len(&mut raw_perm, ncols)?;
    eliminate_quotient_graph(ncols, n_active, hash_len - 1, &mut raw_perm, s)?;
    raw_perm.extend(s.dense_cols.iter().map(|&(_, c32)| c32 as usize));

    let mut perm = if raw_perm.len() > 1 {
        postorder_column_etree(nrows, ncols, clean_col_ptr, clean_row_idx, &raw_perm, s)?
    } else {
        raw_perm
    };
    perm.extend_from_slice(&s.null_cols);

    let mut inv_perm = crate::filled_vec(ncols, 0_usize)?;
    for (k, &orig_c) in perm.iter().enumerate() {
        inv_perm[orig_c] = k;
    }
    Ok(ColamdOrder { perm, inv_perm })
}

fn eliminate_quotient_graph(
    ncols: usize,
    n_active: u32,
    hash_mask: usize,
    raw_perm: &mut Vec<usize>,
    s: &mut ColamdScratch,
) -> Result<()> {
    let mut buckets = DegreeBuckets {
        head: &mut s.bucket_head[..=ncols],
        min_deg: 0,
    };
    let ncols_u32 = ncols as u32;
    for c in (0..ncols).rev() {
        if s.cols[c].thickness == 0 {
            continue;
        }
        let cs = s.cols[c].start as usize;
        let mut score = 0_u32;
        for &r32 in &s.col_iw[cs..cs + s.cols[c].len as usize] {
            score = score.saturating_add(s.rows[r32 as usize].mass - 1);
        }
        s.cols[c].score = score.min(ncols_u32);
        buckets.insert(&mut s.cols, c as u32);
    }

    let (mut nel, mut step_tag) = (0_u32, 0_u32);
    while nel < n_active {
        let p = buckets
            .pop_min(&mut s.cols)
            .ok_or_else(|| Error::NumericalInstability {
                detail: "COLAMD lost an active principal column".to_owned(),
            })?;
        let pu = p as usize;
        let nv_p = s.cols[pu].thickness;
        nel += nv_p;
        s.cols[pu].thickness = 0;

        let mut member = p;
        while member != NONE32 {
            raw_perm.push(member as usize);
            member = s.member_next[member as usize];
        }

        s.rp.clear();
        let (p_start, p_len) = (s.cols[pu].start as usize, s.cols[pu].len as usize);
        s.cols[pu].len = 0;
        let mut best_reuse = (0_usize, 0_usize);
        for &r32 in &s.col_iw[p_start..p_start + p_len] {
            let row = &mut s.rows[r32 as usize];
            if row.alive {
                row.alive = false;
                if (row.len as usize) > best_reuse.0 {
                    best_reuse = (row.len as usize, row.start as usize);
                }
                s.rp.push(r32);
            }
        }
        if s.rp.is_empty() {
            continue;
        }

        step_tag += 1;
        s.lp.clear();
        let mut lp_mass = 0_u32;
        for &r32 in &s.rp {
            let row = s.rows[r32 as usize];
            let rs = row.start as usize;
            for &c32 in &s.row_iw[rs..rs + row.len as usize] {
                let cu = c32 as usize;
                let w_c = s.cols[cu].thickness;
                if w_c != 0 && s.cols[cu].visited != step_tag {
                    s.cols[cu].visited = step_tag;
                    buckets.remove(&mut s.cols, c32);
                    s.lp.push(c32);
                    lp_mass += w_c;
                    let cs = s.cols[cu].start as usize;
                    for &e32 in &s.col_iw[cs..cs + s.cols[cu].len as usize] {
                        let erow = &mut s.rows[e32 as usize];
                        if erow.alive {
                            if erow.mark != step_tag {
                                erow.mark = step_tag;
                                erow.ext_mass = erow.mass;
                            }
                            erow.ext_mass = erow.ext_mass.saturating_sub(w_c);
                        }
                    }
                }
            }
        }
        if s.lp.is_empty() {
            continue;
        }

        let rem_active = n_active - nel;
        let h_epoch = next_epoch(&mut s.hash_tag, &mut s.hash_head, (0, 0));
        s.survivors.clear();
        for &c32 in &s.lp {
            let cu = c32 as usize;
            let col = s.cols[cu];
            let (base, w_c) = (col.start as usize, col.thickness);
            let lp_minus_c = lp_mass.saturating_sub(w_c);
            let (mut write, mut ext_deg, mut h) = (base, lp_minus_c, 0_u32);
            for pos in base..base + col.len as usize {
                let e32 = s.col_iw[pos];
                let erow = &mut s.rows[e32 as usize];
                if erow.alive {
                    if erow.ext_mass == 0 {
                        erow.alive = false;
                    } else {
                        s.col_iw[write] = e32;
                        write += 1;
                        ext_deg = ext_deg.saturating_add(erow.ext_mass);
                        h = h.wrapping_add(hash_id(e32));
                    }
                }
            }
            s.cols[cu].len = (write - base) as u32;
            let prev_bound = col.score.saturating_sub(nv_p).saturating_add(lp_minus_c);
            s.cols[cu].score = ext_deg.min(prev_bound).min(rem_active.saturating_sub(w_c));

            let bucket = (h as usize) & hash_mask;
            let (epoch, head) = s.hash_head[bucket];
            let mut j = if epoch == h_epoch { head } else { NONE32 };
            s.cols[cu].next = j;
            let a_rows = &s.col_iw[base..write];
            while j != NONE32 {
                let ju = j as usize;
                let jc = s.cols[ju];
                let j_end = jc.start as usize + jc.len as usize;
                if jc.len as usize == a_rows.len()
                    && same_row_set(
                        a_rows,
                        &s.col_iw[jc.start as usize..j_end],
                        &mut s.row_stamp,
                        &mut s.row_stamp_tag,
                    )
                {
                    s.member_next[s.member_tail[ju] as usize] = c32;
                    s.member_tail[ju] = s.member_tail[cu];
                    s.cols[ju].thickness += w_c;
                    s.cols[ju].score = s.cols[ju].score.saturating_sub(w_c);
                    s.cols[cu].thickness = 0;
                    s.cols[cu].len = 0;
                    break;
                }
                j = jc.next;
            }
            if j == NONE32 {
                s.hash_head[bucket] = (h_epoch, c32);
                s.survivors.push(c32);
            }
        }

        if s.survivors.len() <= 1 {
            if let Some(&only) = s.survivors.first() {
                buckets.insert(&mut s.cols, only);
            }
            continue;
        }

        let r_piv = s.rp[0];
        let slen = s.survivors.len();
        let pos = if slen <= best_reuse.0 {
            s.row_iw[best_reuse.1..best_reuse.1 + slen].copy_from_slice(&s.survivors);
            best_reuse.1
        } else {
            if s.row_iw.capacity() - s.row_iw.len() < slen {
                compact_row_iw(
                    &mut s.rows,
                    &s.cols,
                    &mut s.row_iw,
                    &mut s.row_iw_scratch,
                    slen,
                )?;
            }
            let pos = s.row_iw.len();
            s.row_iw.extend_from_slice(&s.survivors);
            pos
        };
        s.rows[r_piv as usize] = Row {
            start: pos as u32,
            len: slen as u32,
            mass: lp_mass,
            alive: true,
            ..Row::default()
        };
        for &c32 in s.survivors.iter().rev() {
            let col = &mut s.cols[c32 as usize];
            s.col_iw[(col.start + col.len) as usize] = r_piv;
            col.len += 1;
            buckets.insert(&mut s.cols, c32);
        }
    }
    Ok(())
}

/// Column elimination tree of $(A_{:, \text{raw\_perm}})^\top (A_{:, \text{raw\_perm}})$
/// via virtual path compression, iteratively postordered (capacity pre-reserved for `ncols`).
fn postorder_column_etree(
    nrows: usize,
    ncols: usize,
    clean_col_ptr: &[usize],
    clean_row_idx: &[usize],
    raw_perm: &[usize],
    scratch: &mut ColamdScratch,
) -> Result<Vec<usize>> {
    let k_nonnull = raw_perm.len();
    let parent = &mut scratch.member_next[..k_nonnull];
    parent.fill(NONE32);
    let ancestor = &mut scratch.member_tail[..k_nonnull];
    ancestor.fill(NONE32);
    let prev_in_row = &mut scratch.row_write[..nrows];
    prev_in_row.fill(NONE32);

    for (k, &orig_c) in raw_perm.iter().enumerate() {
        let k32 = k as u32;
        for &orig_r in &clean_row_idx[clean_col_ptr[orig_c]..clean_col_ptr[orig_c + 1]] {
            let j0 = prev_in_row[orig_r];
            if j0 != NONE32 {
                let mut curr = j0 as usize;
                while curr < k {
                    let nxt = ancestor[curr];
                    ancestor[curr] = k32;
                    if nxt == NONE32 {
                        parent[curr] = k32;
                        break;
                    }
                    curr = nxt as usize;
                }
            }
            prev_in_row[orig_r] = k32;
        }
    }

    reset_vec(&mut scratch.usize_buf, k_nonnull + 1, 1)?;
    let end = &mut scratch.usize_buf;
    for (j, &p) in parent.iter().enumerate() {
        if p != NONE32 {
            end[p as usize] += end[j];
        }
    }
    end[k_nonnull] = k_nonnull;

    let mut post_perm = Vec::new();
    crate::reserve_len(&mut post_perm, ncols)?;
    post_perm.resize(k_nonnull, 0);
    for j in (0..k_nonnull).rev() {
        let p = (parent[j] as usize).min(k_nonnull);
        let k_pos = end[p] - 1;
        end[p] -= end[j];
        end[j] = k_pos;
        post_perm[k_pos] = raw_perm[j];
    }
    Ok(post_perm)
}

#[cfg(test)]
mod tests {
    use super::{Col, ColamdOrder, Row, colamd_order, colamd_order_csc, compact_row_iw};
    use crate::csc::{CscMat, CscView};
    use linearspan_core::Error;

    fn assert_valid_colamd_order(order: &ColamdOrder, ncols: usize) {
        assert_eq!(order.len(), ncols);
        assert_eq!(order.is_empty(), ncols == 0);
        assert_eq!(order.perm().len(), ncols);
        assert_eq!(order.inv_perm().len(), ncols);

        let mut seen = vec![false; ncols];
        for (k, &orig) in order.perm().iter().enumerate() {
            assert!(orig < ncols, "perm[{k}] = {orig} out of bounds for {ncols}");
            assert!(!seen[orig], "duplicate column {orig} in perm");
            seen[orig] = true;
            assert_eq!(order.inv_perm()[orig], k);
        }
    }

    fn build_2d_nonsymmetric_grid(gx: usize, gy: usize) -> CscMat {
        let n = gx * gy;
        let mut triplets = Vec::with_capacity(n * 5);
        for y in 0..gy {
            for x in 0..gx {
                let u = y * gx + x;
                triplets.push((u, u, 4.5));
                if x > 0 {
                    triplets.push((u, u - 1, -1.2));
                }
                if x + 1 < gx {
                    triplets.push((u, u + 1, -0.8));
                }
                if y > 0 {
                    triplets.push((u, u - gx, -1.3));
                }
                if y + 1 < gy {
                    triplets.push((u, u + gx, -0.7));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).expect("valid 2D grid CSC")
    }

    /// Exact symbolic Cholesky fill of `(A Q)^T (A Q)` for comparing column orderings.
    fn ata_symbolic_upper_nnz(
        nrows: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        perm: &[usize],
    ) -> usize {
        let n = perm.len();
        let mut row_cols = vec![Vec::new(); nrows];
        for (k, &orig_c) in perm.iter().enumerate() {
            for &r in &row_idx[col_ptr[orig_c]..col_ptr[orig_c + 1]] {
                row_cols[r].push(k);
            }
        }
        let mut adj = vec![Vec::new(); n];
        for cols in &row_cols {
            for (idx_a, &a) in cols.iter().enumerate() {
                for &b in &cols[idx_a + 1..] {
                    adj[b].push(a);
                }
            }
        }
        let mut parent = vec![usize::MAX; n];
        let mut ancestor = vec![usize::MAX; n];
        for (k, col_adj) in adj.iter_mut().enumerate() {
            col_adj.sort_unstable();
            col_adj.dedup();
            for &j in col_adj.iter() {
                let mut cur = j;
                while cur < k {
                    let nxt = ancestor[cur];
                    ancestor[cur] = k;
                    if nxt == usize::MAX {
                        parent[cur] = k;
                        break;
                    }
                    cur = nxt;
                }
            }
        }
        let mut mark = vec![usize::MAX; n];
        let mut total = n;
        for (k, col_adj) in adj.iter().enumerate() {
            mark[k] = k;
            for &j in col_adj {
                let mut cur = j;
                while cur != usize::MAX && cur < k && mark[cur] != k {
                    mark[cur] = k;
                    total += 1;
                    cur = parent[cur];
                }
            }
        }
        total
    }

    #[test]
    fn colamd_empty_and_trivial_shapes() {
        let empty = colamd_order(0, 0, &[0], &[]).expect("0x0");
        assert_valid_colamd_order(&empty, 0);

        let zero_rows = colamd_order(0, 5, &[0, 0, 0, 0, 0, 0], &[]).expect("0x5");
        assert_valid_colamd_order(&zero_rows, 5);
        assert_eq!(zero_rows.perm(), &[0, 1, 2, 3, 4]);

        let zero_cols = colamd_order(5, 0, &[0], &[]).expect("5x0");
        assert_valid_colamd_order(&zero_cols, 0);

        let one_empty = colamd_order(1, 1, &[0, 0], &[]).expect("1x1 empty");
        assert_valid_colamd_order(&one_empty, 1);
        assert_eq!(one_empty.perm(), &[0]);

        let one_nz = colamd_order(1, 1, &[0, 1], &[0]).expect("1x1 nz");
        assert_valid_colamd_order(&one_nz, 1);
        assert_eq!(one_nz.perm(), &[0]);

        let all_zero = colamd_order(5, 5, &[0, 0, 0, 0, 0, 0], &[]).expect("5x5 zero");
        assert_valid_colamd_order(&all_zero, 5);
        assert_eq!(all_zero.perm(), &[0, 1, 2, 3, 4]);

        // Verify generic `CscView<f32>` and `CscView<f64>` wrappers.
        let view_f32 =
            CscView::new(2, 2, &[0, 1, 3], &[0, 0, 1], &[1.0_f32, 2.0, 3.0]).expect("f32 view");
        let order_f32 = colamd_order_csc(view_f32).expect("f32 colamd");
        assert_valid_colamd_order(&order_f32, 2);

        let view_f64 =
            CscView::new(2, 2, &[0, 1, 3], &[0, 0, 1], &[1.0_f64, 2.0, 3.0]).expect("f64 view");
        let order_f64 = colamd_order_csc(view_f64).expect("f64 colamd");
        assert_eq!(order_f32, order_f64);
    }

    #[test]
    fn colamd_rectangular_tall_and_wide() {
        let mut tall_triplets = Vec::new();
        for c in 0..50 {
            let r0 = (c * 7) % 120;
            let r1 = (c * 13 + 5) % 120;
            let r2 = (c * 29 + 11) % 120;
            tall_triplets.push((r0, c, 1.0));
            tall_triplets.push((r1, c, 2.0));
            tall_triplets.push((r2, c, 3.0));
        }
        let tall = CscMat::from_triplets(120, 50, &tall_triplets).expect("tall CSC");
        let tall_order = colamd_order_csc(tall.as_view()).expect("tall colamd");
        assert_valid_colamd_order(&tall_order, 50);
        assert_eq!(
            tall_order,
            colamd_order(120, 50, tall.col_ptr(), tall.row_idx()).expect("raw tall")
        );

        let mut wide_triplets = Vec::new();
        for c in 0..120 {
            let r0 = (c * 5) % 50;
            let r1 = (c * 11 + 3) % 50;
            wide_triplets.push((r0, c, 1.0));
            wide_triplets.push((r1, c, -1.0));
        }
        let wide = CscMat::from_triplets(50, 120, &wide_triplets).expect("wide CSC");
        let wide_order = colamd_order_csc(wide.as_view()).expect("wide colamd");
        assert_valid_colamd_order(&wide_order, 120);
        assert_eq!(
            wide_order,
            colamd_order(50, 120, wide.col_ptr(), wide.row_idx()).expect("raw wide")
        );
    }

    #[test]
    fn colamd_null_columns_placed_last() {
        let mut triplets = Vec::new();
        for c in 0..10 {
            if c == 0 || c == 3 || c == 7 {
                continue;
            }
            triplets.push((c % 8, c, 1.0));
            triplets.push(((c + 1) % 8, c, 2.0));
        }
        let mat = CscMat::from_triplets(8, 10, &triplets).expect("null-col CSC");
        let order = colamd_order_csc(mat.as_view()).expect("null-col colamd");
        assert_valid_colamd_order(&order, 10);
        assert_eq!(&order.perm()[7..], &[0, 3, 7]);
    }

    #[test]
    fn colamd_unsorted_and_duplicate_entries_canonicalized() {
        let raw_col_ptr = [0, 5, 8, 11, 13, 13];
        let raw_row_idx = [3, 1, 3, 0, 1, 4, 2, 4, 1, 0, 1, 4, 2];
        let raw_order = colamd_order(5, 5, &raw_col_ptr, &raw_row_idx).expect("unsorted raw");

        let clean_col_ptr = [0, 3, 5, 7, 9, 9];
        let clean_row_idx = [0, 1, 3, 2, 4, 0, 1, 2, 4];
        let clean_order = colamd_order(5, 5, &clean_col_ptr, &clean_row_idx).expect("clean raw");

        assert_valid_colamd_order(&raw_order, 5);
        assert_eq!(raw_order, clean_order);
        assert_eq!(raw_order.perm()[4], 4);
    }

    #[test]
    fn colamd_dense_rows_and_dense_columns() {
        // n = 400 => tau_row = tau_col = 200.
        let n = 400_usize;
        let mut triplets = Vec::new();
        for i in 1..(n - 2) {
            triplets.push((i, i, 4.0));
            if i + 1 < n - 2 {
                triplets.push((i + 1, i, -1.0));
                triplets.push((i, i + 1, -1.0));
            }
        }
        // Row 0 is dense (touches all non-null columns except null column n - 1).
        for c in 0..(n - 1) {
            triplets.push((0, c, 0.5));
        }
        // Column 0 is dense (touches all rows).
        for r in 0..n {
            triplets.push((r, 0, 0.5));
        }
        // Column n - 2 only touches dense row 0 (sparse_deg == 0, orig_deg == 1).
        // Column n - 1 is a null column (orig_deg == 0).

        let mat = CscMat::from_triplets(n, n, &triplets).expect("dense row/col CSC");
        let order = colamd_order_csc(mat.as_view()).expect("dense row/col colamd");
        assert_valid_colamd_order(&order, n);

        assert_eq!(order.perm()[n - 1], n - 1);
        assert!(order.inv_perm()[0] > n / 2);
        assert!(order.inv_perm()[n - 2] < order.inv_perm()[0]);
    }

    #[test]
    fn colamd_arrow_and_hub_matrices() {
        // Lower column-arrow (n = 30, below dense threshold): degree-1 leaves precede hub col 0.
        let n_small = 30_usize;
        let mut small_triplets = Vec::new();
        for i in 0..n_small {
            small_triplets.push((i, i, 5.0));
            if i > 0 {
                small_triplets.push((i, 0, 1.0));
            }
        }
        let small = CscMat::from_triplets(n_small, n_small, &small_triplets).expect("small arrow");
        let small_order = colamd_order_csc(small.as_view()).expect("small arrow colamd");
        assert_valid_colamd_order(&small_order, n_small);
        assert!(small_order.inv_perm()[0] >= n_small - 2);

        // Large asymmetric hub matrix (n = 250, both row 0 and col 0 exceed tau = 158).
        let n_large = 250_usize;
        let mut large_triplets = Vec::new();
        for i in 0..n_large {
            large_triplets.push((i, i, 6.0));
            if i + 1 < n_large {
                large_triplets.push((i + 1, i, -1.0));
            }
            if i > 0 {
                large_triplets.push((0, i, 0.25));
                large_triplets.push((i, 0, 0.75));
            }
        }
        let large = CscMat::from_triplets(n_large, n_large, &large_triplets).expect("large hub");
        let large_order = colamd_order_csc(large.as_view()).expect("large hub colamd");
        assert_valid_colamd_order(&large_order, n_large);
        assert_eq!(large_order.perm()[n_large - 1], 0);
    }

    #[test]
    fn colamd_2d_grid_reduces_fill() {
        let grid = build_2d_nonsymmetric_grid(16, 16);
        let order = colamd_order_csc(grid.as_view()).expect("grid colamd");
        assert_valid_colamd_order(&order, grid.ncols());

        let natural: Vec<usize> = (0..grid.ncols()).collect();
        let nat_nnz =
            ata_symbolic_upper_nnz(grid.nrows(), grid.col_ptr(), grid.row_idx(), &natural);
        let colamd_nnz =
            ata_symbolic_upper_nnz(grid.nrows(), grid.col_ptr(), grid.row_idx(), order.perm());
        assert!(
            colamd_nnz < nat_nnz,
            "expected COLAMD fill ({colamd_nnz}) < natural fill ({nat_nnz})"
        );
    }

    #[test]
    fn colamd_directed_graph_and_disconnected_blocks() {
        // Directed ring + chord graph (asymmetric sparsity).
        let n = 200_usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, 4.0));
            triplets.push(((i + 1) % n, i, -0.5));
            triplets.push(((i + 7) % n, i, -0.25));
            triplets.push(((i + 23) % n, i, -0.1));
        }
        let directed = CscMat::from_triplets(n, n, &triplets).expect("directed graph");
        let dir_order = colamd_order_csc(directed.as_view()).expect("directed colamd");
        assert_valid_colamd_order(&dir_order, n);

        // Two disconnected rectangular blocks: postordering keeps each component contiguous.
        let mut block_triplets = Vec::new();
        for i in 0..12 {
            block_triplets.push((i, i, 2.0));
            if i + 1 < 12 {
                block_triplets.push((i + 1, i, -1.0));
            }
        }
        for i in 0..12 {
            block_triplets.push((15 + i, 12 + i, 2.0));
            if i + 1 < 12 {
                block_triplets.push((15 + i + 1, 12 + i, -1.0));
            }
        }
        let blocks = CscMat::from_triplets(30, 24, &block_triplets).expect("blocks CSC");
        let block_order = colamd_order_csc(blocks.as_view()).expect("blocks colamd");
        assert_valid_colamd_order(&block_order, 24);
        let comp0_positions: Vec<usize> = (0..12).map(|c| block_order.inv_perm()[c]).collect();
        let min_pos = *comp0_positions.iter().min().expect("non-empty");
        let max_pos = *comp0_positions.iter().max().expect("non-empty");
        assert_eq!(max_pos - min_pos + 1, 12);
    }

    #[test]
    fn colamd_determinism_and_scratch_reuse() {
        let grid = build_2d_nonsymmetric_grid(12, 12);
        let first = colamd_order_csc(grid.as_view()).expect("first run");

        let rect = CscMat::from_triplets(
            20,
            35,
            &(0..35)
                .flat_map(|c| [(c % 20, c, 1.0), ((c * 3 + 1) % 20, c, -1.0)])
                .collect::<Vec<_>>(),
        )
        .expect("rect CSC");
        let rect_first = colamd_order_csc(rect.as_view()).expect("rect first");

        let second = colamd_order_csc(grid.as_view()).expect("second run");
        let rect_second = colamd_order_csc(rect.as_view()).expect("rect second");
        assert_eq!(first, second);
        assert_eq!(rect_first, rect_second);
    }

    #[test]
    fn colamd_malformed_csc_rejection() {
        assert!(matches!(
            colamd_order(1, usize::MAX, &[0], &[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            colamd_order(2, 2, &[0, 1], &[]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            colamd_order(2, 1, &[1, 1], &[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            colamd_order(3, 2, &[0, 2, 1], &[0]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            colamd_order(3, 2, &[0, 1, 2], &[0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            colamd_order(2, 1, &[0, 1], &[2]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            colamd_order(0, 1, &[0, 1], &[0]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            colamd_order(u32::MAX as usize, 1, &[0, 0], &[]),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn colamd_compact_row_iw_packs_live_rows_and_drops_dead_entries() {
        let cols = [
            Col {
                thickness: 1,
                ..Col::default()
            },
            Col {
                thickness: 0,
                ..Col::default()
            },
            Col {
                thickness: 2,
                ..Col::default()
            },
        ];
        let mut rows = [
            Row {
                start: 0,
                len: 3,
                mass: 3,
                alive: true,
                ..Row::default()
            },
            Row {
                start: 3,
                len: 2,
                mass: 2,
                alive: false,
                ..Row::default()
            },
            Row {
                start: 5,
                len: 1,
                mass: 0,
                alive: true,
                ..Row::default()
            },
            Row {
                start: 6,
                len: 2,
                mass: 2,
                alive: true,
                ..Row::default()
            },
        ];
        let mut row_iw = Vec::with_capacity(16);
        row_iw.extend_from_slice(&[0, 1, 2, 0, 2, 1, 2, 1]);
        let mut scratch = Vec::new();

        compact_row_iw(&mut rows, &cols, &mut row_iw, &mut scratch, 0).expect("compact");
        assert_eq!(row_iw, vec![0, 2, 2]);
        assert!(rows[0].alive);
        assert_eq!((rows[0].start, rows[0].len), (0, 2));
        assert!(!rows[1].alive);
        assert!(!rows[2].alive);
        assert!(rows[3].alive);
        assert_eq!((rows[3].start, rows[3].len), (2, 1));
    }
}
