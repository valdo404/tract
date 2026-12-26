//! The attention of many queries, as those of a prompt: two products of matrices around the softmax.
//!
//! Sums stay in registers from one end of a block to the other, and what is read for a query is
//! laid out for the next ones as well. A query gets the same numbers as if it were alone, to the last
//! bit: what a model writes must not depend on how many tokens go through it together.

use super::vector::{MAX_LANES, Number, Vector};
use super::{Head, Sight, weigh};

/// Queries from which it pays to lay the keys out.
pub(super) const WORTH: usize = 6;

/// Queries that go through the keys, then through the values, together.
const QUERIES: usize = 128;
/// Their scores stay in the second cache.
const SCORES: usize = 1 << 18;
/// Positions that stay in the first caches while all these queries go through them.
const POSITIONS: usize = 64;
/// Queries and vectors of a tile: with one register for a query and the vectors read, it takes the
/// 16 registers of AVX2.
const ROWS: usize = 6;
const WIDTH: usize = 2;
const MAX_WIDTH: usize = WIDTH * MAX_LANES;

/// `sums[r] += a[r * a_stride + k * a_step] * b[k * b_stride..]` over all `k`, for `R` rows of `W`
/// vectors.
#[inline(always)]
unsafe fn tile<V: Vector, const R: usize, const W: usize>(
    (a, a_stride, a_step): (*const f32, usize, usize),
    (b, b_stride): (*const f32, usize),
    depth: usize,
    mut sums: [[V; W]; R],
) -> [[V; W]; R] {
    unsafe {
        for k in 0..depth {
            let row: [V; W] = std::array::from_fn(|w| V::load(b.add(k * b_stride + w * V::LANES)));
            for (r, sums) in sums.iter_mut().enumerate() {
                let x = V::splat(*a.add(r * a_stride + k * a_step));
                for (sum, b) in sums.iter_mut().zip(row) {
                    *sum = x.mul_add(b, *sum);
                }
            }
        }
        sums
    }
}

/// Scores of `R` queries for the keys of a panel, `count` of them, at the start of each of `out`.
#[inline(always)]
unsafe fn score<V: Vector, const R: usize>(
    queries: *const f32,
    dim: usize,
    panel: *const f32,
    count: usize,
    out: *mut f32,
    out_stride: usize,
) {
    unsafe {
        let width = WIDTH * V::LANES;
        // Alone, a query is multiplied by a key in vectors, whose lanes are then added by halves.
        // Here is what a lane has summed, lane after lane, in the order in which they meet.
        let bits = V::LANES.trailing_zeros();
        let mut halves = [[[V::zero(); WIDTH]; R]; MAX_LANES.trailing_zeros() as usize + 1];
        for ix in 0..V::LANES {
            let lane = (ix << 1).reverse_bits() >> (usize::BITS - 1 - bits);
            let (queries, panel) = (queries.add(lane), panel.add(lane * width));
            let lanes = (queries, dim, V::LANES);
            let sums = [[V::zero(); WIDTH]; R];
            let mut sums =
                tile::<V, R, WIDTH>(lanes, (panel, width * V::LANES), dim / V::LANES, sums);
            let level = ix.trailing_ones() as usize;
            for half in &halves[..level] {
                for (sums, half) in sums.iter_mut().flatten().zip(half.iter().flatten()) {
                    *sums = half.add(*sums);
                }
            }
            halves[level] = sums;
        }
        let mut sums = halves[bits as usize];
        for k in dim / V::LANES * V::LANES..dim {
            for (r, sums) in sums.iter_mut().enumerate() {
                let x = V::splat(*queries.add(r * dim + k));
                for (w, sum) in sums.iter_mut().enumerate() {
                    *sum = sum.add(x.mul(V::load(panel.add(k * width + w * V::LANES))));
                }
            }
        }
        for (r, sums) in sums.into_iter().enumerate() {
            let out = out.add(r * out_stride);
            if count == width {
                for (w, sum) in sums.into_iter().enumerate() {
                    sum.store(out.add(w * V::LANES));
                }
            } else {
                let mut row = [0f32; MAX_WIDTH];
                for (w, sum) in sums.into_iter().enumerate() {
                    sum.store(row.as_mut_ptr().add(w * V::LANES));
                }
                std::ptr::copy_nonoverlapping(row.as_ptr(), out, count);
            }
        }
    }
}

/// Adds to `R` rows of `out` what `count` rows of values weigh in each.
#[inline(always)]
unsafe fn gather<V: Vector, const R: usize>(
    weights: *const f32,
    stride: usize,
    values: *const f32,
    count: usize,
    out: *mut f32,
    dim: usize,
) {
    #[inline(always)]
    unsafe fn columns<V: Vector, const R: usize, const W: usize>(
        weights: (*const f32, usize),
        values: *const f32,
        count: usize,
        out: *mut f32,
        dim: usize,
    ) {
        unsafe {
            let at = |r: usize, w: usize| out.add(r * dim + w * V::LANES);
            let sums = std::array::from_fn(|r| std::array::from_fn(|w| V::load(at(r, w))));
            let sums = tile::<V, R, W>((weights.0, weights.1, 1), (values, dim), count, sums);
            for (r, sums) in sums.into_iter().enumerate() {
                for (w, sum) in sums.into_iter().enumerate() {
                    sum.store(at(r, w));
                }
            }
        }
    }
    unsafe {
        let mut at = 0;
        while at + WIDTH * V::LANES <= dim {
            let (values, out) = (values.add(at), out.add(at));
            columns::<V, R, WIDTH>((weights, stride), values, count, out, dim);
            at += WIDTH * V::LANES;
        }
        while at + V::LANES <= dim {
            columns::<V, R, 1>((weights, stride), values.add(at), count, out.add(at), dim);
            at += V::LANES;
        }
        while at < dim {
            columns::<f32, R, 1>((weights, stride), values.add(at), count, out.add(at), dim);
            at += 1;
        }
    }
}

/// `f` for the queries of `0..count` by tiles of `ROWS`, then one by one.
macro_rules! by_rows {
    ($count:expr, |$at:ident, $rows:ident| $run:expr) => {{
        let mut $at = 0;
        while $at + ROWS <= $count {
            const $rows: usize = ROWS;
            $run;
            $at += ROWS;
        }
        while $at < $count {
            const $rows: usize = 1;
            $run;
            $at += 1;
        }
    }};
}

/// `rows` as f32.
#[inline(always)]
unsafe fn widen<V: Vector, T: Number>(rows: &[T], out: &mut [f32]) {
    assert!(out.len() >= rows.len());
    let whole = rows.len() / V::LANES * V::LANES;
    unsafe {
        for at in (0..whole).step_by(V::LANES) {
            T::load::<V>(rows.as_ptr().add(at)).store(out.as_mut_ptr().add(at));
        }
        for at in whole..rows.len() {
            out[at] = T::load::<f32>(rows.as_ptr().add(at));
        }
    }
}

/// `seen` tells how many positions a query has to go through.
#[inline(always)]
pub(super) unsafe fn attend<V: Vector, T: Number>(
    head: &Head<T>,
    queries: &[f32],
    sight: &Sight,
    seen: &impl Fn(usize) -> usize,
    out: &mut [f32],
) {
    let Head { keys, values, dim, len, scale } = *head;
    let width = WIDTH * V::LANES;
    let together = (SCORES / len).clamp(ROWS, QUERIES).min(queries.len() / dim);
    let mut scores = vec![0f32; together * len];
    // Positions of a block, a row for each.
    let mut rows = vec![0f32; POSITIONS * dim];
    // The keys again, those of a panel side by side: all their first numbers, then the next ones.
    let mut panels = vec![0f32; POSITIONS.next_multiple_of(width) * dim];
    let mut ends = vec![0; together];
    let groups = queries.chunks(together * dim).zip(out.chunks_mut(together * dim));
    for (group, (queries, out)) in groups.enumerate() {
        let (first, count) = (group * together, queries.len() / dim);
        for (ix, end) in ends[..count].iter_mut().enumerate() {
            *end = seen(first + ix);
        }
        let ends = &ends[..count];
        let last = ends.iter().copied().max().unwrap_or(0);
        out.fill(0.);
        for start in (0..last).step_by(POSITIONS) {
            let positions = POSITIONS.min(last - start);
            unsafe { widen::<V, T>(&keys[start * dim..][..positions * dim], &mut rows) };
            for (panel, rows) in panels
                .chunks_exact_mut(width * dim)
                .zip(rows[..positions * dim].chunks(width * dim))
            {
                lay_out(rows, dim, width, panel);
            }
            by_rows!(count, |at, R| {
                // Past the end of a query, scores that nothing reads.
                let end = ends[at..at + R].iter().copied().max().unwrap_or(0).min(last);
                for from in (start..end.min(start + positions)).step_by(width) {
                    unsafe {
                        score::<V, R>(
                            queries.as_ptr().add(at * dim),
                            dim,
                            panels.as_ptr().add((from - start) * dim),
                            width.min(start + positions - from),
                            scores.as_mut_ptr().add(at * len + from),
                            len,
                        )
                    }
                }
            });
        }
        for (ix, end) in ends.iter().enumerate() {
            let scores = &mut scores[ix * len..][..len];
            unsafe { weigh::<V>(&mut scores[..*end], scale, sight, first + ix, len) };
            scores[*end..last].fill(0.);
        }
        for start in (0..last).step_by(POSITIONS) {
            let positions = POSITIONS.min(last - start);
            unsafe { widen::<V, T>(&values[start * dim..][..positions * dim], &mut rows) };
            by_rows!(count, |at, R| {
                let end = ends[at..at + R].iter().copied().max().unwrap_or(0);
                let positions = positions.min(end.saturating_sub(start));
                if positions > 0 {
                    unsafe {
                        gather::<V, R>(
                            scores.as_ptr().add(at * len + start),
                            len,
                            rows.as_ptr(),
                            positions,
                            out.as_mut_ptr().add(at * dim),
                            dim,
                        )
                    }
                }
            });
        }
    }
}

/// Puts rows side by side, `width` of them. Where some lack, nothing reads what stays there.
#[inline(always)]
fn lay_out(rows: &[f32], dim: usize, width: usize, panel: &mut [f32]) {
    for (ix, row) in rows.chunks_exact(dim).enumerate() {
        for (x, to) in row.iter().zip(panel[ix..].iter_mut().step_by(width)) {
            *to = *x;
        }
    }
}
