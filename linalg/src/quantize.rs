//! Quantization of f32 to 8 bits, by a scale and a zero point.

use crate::vectorized;

/// The min and max of `xs` together with 0, which the quantized range must include.
///
/// A NaN is skipped, and -0.0 never replaces the +0.0 that both start from.
pub fn min_max_with_zero(xs: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        #[target_feature(enable = "avx512f")]
        fn avx512(xs: &[f32]) -> (f32, f32) {
            fold_min_max::<64>(xs)
        }
        return unsafe { avx512(xs) };
    }
    vectorized(|| fold_min_max::<32>(xs))
}

/// Folds in independent lanes, for no vector of them to wait for the one before. Each keeps the
/// compare-and-select form, whose result is that of a single scalar fold.
#[inline(always)]
fn fold_min_max<const LANES: usize>(xs: &[f32]) -> (f32, f32) {
    let mut lo = [0f32; LANES];
    let mut hi = [0f32; LANES];
    let (blocks, rest) = xs.as_chunks::<LANES>();
    for block in blocks {
        for i in 0..LANES {
            lo[i] = if block[i] < lo[i] { block[i] } else { lo[i] };
        }
        for i in 0..LANES {
            hi[i] = if block[i] > hi[i] { block[i] } else { hi[i] };
        }
    }
    let min = lo.iter().chain(rest).fold(0f32, |min, v| if *v < min { *v } else { min });
    let max = hi.iter().chain(rest).fold(0f32, |max, v| if *v > max { *v } else { max });
    (min, max)
}

/// `ys = saturate(round_ties_even(xs / scale) + zero_point)`. NaN quantizes to the zero point.
pub fn quantize_linear_u8(scale: f32, zero_point: u8, xs: &[f32], ys: &mut [u8]) {
    quantize::<0>(scale, zero_point, xs, ys)
}

/// [`quantize_linear_u8`] offset by -128: the same quantization, by `zero_point - 128`, in i8.
pub fn quantize_linear_u8_as_i8(scale: f32, zero_point: u8, xs: &[f32], ys: &mut [i8]) {
    let ys = unsafe { std::slice::from_raw_parts_mut(ys.as_mut_ptr() as *mut u8, ys.len()) };
    quantize::<0x80>(scale, zero_point, xs, ys)
}

/// Quantizes to u8, with the bits of `FLIP` flipped: that of the sign offsets by -128 as an i8.
fn quantize<const FLIP: u8>(scale: f32, zero_point: u8, xs: &[f32], ys: &mut [u8]) {
    assert_eq!(xs.len(), ys.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw") && scale.recip().is_normal() {
        return unsafe { avx512::quantize::<FLIP>(scale, zero_point, xs, ys) };
    }
    vectorized(|| portable::<FLIP>(scale, zero_point, xs, ys))
}

#[inline(always)]
fn portable<const FLIP: u8>(scale: f32, zero_point: u8, xs: &[f32], ys: &mut [u8]) {
    xs.iter().zip(ys).for_each(|(x, y)| *y = quantize_one(*x, scale, zero_point) ^ FLIP);
}

/// Adding 1.5 * 2^23 leaves the nearest integer, ties to even, in the low bits of the float: this
/// stands in for `round_ties_even` and a saturating cast, neither of which vectorizes on every
/// target. It holds below 2^22, so the quotient is first clamped to one u8 range on each side,
/// where the output saturates anyway.
#[inline(always)]
fn quantize_one(x: f32, scale: f32, zero_point: u8) -> u8 {
    const ROUND: f32 = 12_582_912.0;
    let v = x / scale;
    let v = if v.is_nan() { 0.0 } else { v };
    let v = if v > -256.0 { v } else { -256.0 };
    let v = if v < 256.0 { v } else { 256.0 };
    let rounded = (v + ROUND).to_bits() as i32 - ROUND.to_bits() as i32;
    (rounded + zero_point as i32).clamp(u8::MIN as i32, u8::MAX as i32) as u8
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    /// Multiplies by the inverse of the scale, many times faster than a division. The product may
    /// round to another integer than the quotient only if it is next to a tie: a block with such
    /// an item is divided, and so is one with an item that is not finite.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn quantize<const FLIP: u8>(scale: f32, zero_point: u8, xs: &[f32], ys: &mut [u8]) {
        // Up to 512, twice what a u8 can need, both roundings of the product and that of the
        // quotient add up to less than 2^-13. Past it the output saturates, whatever the rounding.
        let near_tie = _mm512_set1_ps(0.5 - 1. / 4096.);
        let inverse = _mm512_set1_ps(scale.recip());
        let zero_points = _mm512_set1_epi16(zero_point as i16);
        // The packing instructions work within lanes of 128 bits.
        let in_order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let flip = _mm512_set1_epi8(FLIP as i8);
        let (x_blocks, x_rest) = xs.as_chunks::<64>();
        let (y_blocks, y_rest) = ys.as_chunks_mut::<64>();
        for (x, y) in x_blocks.iter().zip(y_blocks) {
            let mut rounded = [_mm512_setzero_si512(); 4];
            let mut sure = u16::MAX;
            for (rounded, x) in rounded.iter_mut().zip(x.as_chunks::<16>().0) {
                let product = _mm512_mul_ps(unsafe { _mm512_loadu_ps(x.as_ptr()) }, inverse);
                *rounded = _mm512_cvtps_epi32(product);
                let distance = _mm512_abs_ps(_mm512_sub_ps(product, _mm512_cvtepi32_ps(*rounded)));
                sure &= _mm512_cmp_ps_mask::<_CMP_LT_OQ>(distance, near_tie);
            }
            if sure != u16::MAX {
                super::portable::<FLIP>(scale, zero_point, x, y);
                continue;
            }
            let low = _mm512_adds_epi16(_mm512_packs_epi32(rounded[0], rounded[1]), zero_points);
            let high = _mm512_adds_epi16(_mm512_packs_epi32(rounded[2], rounded[3]), zero_points);
            let bytes = _mm512_permutexvar_epi32(in_order, _mm512_packus_epi16(low, high));
            let bytes = _mm512_xor_si512(bytes, flip);
            unsafe { _mm512_storeu_si512(y.as_mut_ptr() as _, bytes) };
        }
        super::portable::<FLIP>(scale, zero_point, x_rest, y_rest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values on ties, one step off them, far out of range and not numbers, among ordinary ones.
    fn hard_values(scale: f32) -> Vec<f32> {
        let mut xs = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, -0.0];
        xs.extend([8388608., 2147483520., 2147483648., -2147483648.].map(|v| v * scale));
        for i in -1100..1100 {
            let x = i as f32 * 0.5 * scale;
            xs.extend([x, x.next_up(), x.next_down(), x + 0.3 * scale]);
        }
        xs
    }

    #[test]
    fn quantize_is_the_rounded_quotient() {
        for scale in [1., 0.1, 0.007_843_138, 3.7, 1e-30, 1e-42, 2e38] {
            for zero_point in [0, 1, 128, 255] {
                let xs = hard_values(scale);
                // Groups of ordinary values, as one hard value sends its whole vector to the
                // division.
                let ordinary = (0..6400).map(|i| ((i * 37 % 4001) as f32 / 8. - 250.) * scale);
                for xs in [xs, ordinary.collect()] {
                    let mut ys = vec![7; xs.len()];
                    quantize_linear_u8(scale, zero_point, &xs, &mut ys);
                    let mut signed = vec![7; xs.len()];
                    quantize_linear_u8_as_i8(scale, zero_point, &xs, &mut signed);
                    assert!(ys.iter().zip(signed).all(|(y, s)| *y as i32 - 128 == s as i32));
                    // Each of the hardest among ordinary ones too, in every vector of a block, for
                    // no other value to send the block to the division.
                    for (x, y) in xs.iter().zip(&ys).take(40) {
                        for at in [5, 21, 38, 63] {
                            let mut block = [3. * scale; 64];
                            block[at] = *x;
                            let mut quantized = [0; 64];
                            quantize_linear_u8(scale, zero_point, &block, &mut quantized);
                            assert_eq!(quantized[at], *y, "{x:e} / {scale:e} + {zero_point}");
                            let mut signed = [0; 64];
                            quantize_linear_u8_as_i8(scale, zero_point, &block, &mut signed);
                            assert_eq!(signed.map(|s| (s as i32 + 128) as u8), quantized);
                        }
                    }
                    for (x, y) in xs.iter().zip(ys) {
                        // The cast of a NaN is 0, others saturate.
                        let rounded = (x / scale).round_ties_even() as i32;
                        let expected = rounded.saturating_add(zero_point as i32).clamp(0, 255);
                        assert_eq!(y as i32, expected, "{x:e} / {scale:e} + {zero_point}");
                    }
                }
            }
        }
    }

    /// The lane fold against the scalar fold it replaced, across lengths that leave every
    /// remainder size, with NaN, signed zeros and infinities mixed in.
    #[test]
    fn min_max_with_zero_matches_scalar_fold() {
        fn scalar(xs: &[f32]) -> (f32, f32) {
            xs.iter().fold((0., 0.), |(a_min, a_max), &v| {
                if v < a_min {
                    (v, a_max)
                } else if v > a_max {
                    (a_min, v)
                } else {
                    (a_min, a_max)
                }
            })
        }
        let specials = [f32::NAN, -0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, -1e-30, 1e30];
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in (0..80).chain([127, 128, 200]) {
            for _ in 0..50 {
                let xs: Vec<f32> = (0..len)
                    .map(|_| {
                        let r = next();
                        if r % 7 == 0 {
                            specials[(r >> 8) as usize % specials.len()]
                        } else {
                            (r as i32 as f32) / 1e7
                        }
                    })
                    .collect();
                let (a, b) = (min_max_with_zero(&xs), scalar(&xs));
                assert_eq!(
                    (a.0.to_bits(), a.1.to_bits()),
                    (b.0.to_bits(), b.1.to_bits()),
                    "{xs:?}"
                );
            }
        }
    }
}
