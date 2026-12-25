//! Sums of i8 as i32, which quantized products need to compensate zero points.

use crate::vectorized;

/// Rows, or items, that a sum of i16 takes without overflow.
const I16_ROWS: usize = i16::MAX as usize / 128;

pub fn sum(items: &[i8]) -> i32 {
    #[inline(always)]
    fn run(items: &[i8]) -> i32 {
        const LANES: usize = 32;
        let mut sum = 0;
        for chunk in items.chunks(LANES * I16_ROWS) {
            let mut partial = [0i16; LANES];
            let (rows, rest) = chunk.as_chunks::<LANES>();
            for row in rows {
                partial.iter_mut().zip(row).for_each(|(sum, item)| *sum += *item as i16);
            }
            sum += partial.iter().map(|x| *x as i32).sum::<i32>();
            sum += rest.iter().map(|x| *x as i32).sum::<i32>();
        }
        sum
    }
    vectorized(|| run(items))
}

/// Adds to `sums` rows of `items`, each `stride` items after the one before.
pub fn add_rows(sums: &mut [i32], items: &[i8], stride: usize, rows: usize) {
    /// Sums of i16 that stay in the first level of cache, along with a row.
    const BLOCK: usize = 4096;
    #[inline(always)]
    fn run(sums: &mut [i32], items: &[i8], stride: usize, rows: usize) {
        let mut partial = [0i16; BLOCK];
        for (block, sums) in sums.chunks_mut(BLOCK).enumerate() {
            let partial = &mut partial[..sums.len()];
            for first in (0..rows).step_by(I16_ROWS) {
                partial.fill(0);
                for row in first..rows.min(first + I16_ROWS) {
                    let row = &items[row * stride + block * BLOCK..][..partial.len()];
                    partial.iter_mut().zip(row).for_each(|(sum, item)| *sum += *item as i16);
                }
                sums.iter_mut().zip(&*partial).for_each(|(sum, x)| *sum += *x as i32);
            }
        }
    }
    vectorized(|| run(sums, items, stride, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Items from one end of the range to the other, or all at the lowest.
    fn items(len: usize) -> [Vec<i8>; 2] {
        [(0..len).map(|i| (i * 7919 % 256) as u8 as i8).collect(), vec![i8::MIN; len]]
    }

    #[test]
    fn sum_is_exact() {
        for len in [0, 1, 31, 32, 100, 32 * 255, 32 * 256, 20_000] {
            for items in items(len) {
                assert_eq!(sum(&items), items.iter().map(|x| *x as i32).sum::<i32>(), "{len}");
            }
        }
    }

    #[test]
    fn sums_of_rows_are_exact() {
        for (rows, len, stride) in
            [(1, 1, 1), (3, 17, 20), (255, 8, 8), (600, 9, 9), (4, 5000, 5001)]
        {
            for items in items(rows * stride) {
                let mut sums = vec![3; len];
                add_rows(&mut sums, &items, stride, rows);
                for (ix, sum) in sums.iter().enumerate() {
                    let column = items[ix..].iter().step_by(stride).map(|x| *x as i32);
                    assert_eq!(*sum, 3 + column.sum::<i32>(), "{rows} rows of {len}, {ix}");
                }
            }
        }
    }
}
