//! Vector transposes for the packing of k-contiguous matrices.

use std::arch::x86_64::*;

/// Narrower panels cost less as 4x4 tiles than as a 16x16 transpose with most rows empty.
const MIN_WIDTH: usize = 6;

/// Transpose one panel of 32-bit items: item `(x, k)`, at `src + x * src_stride + k`, goes to
/// `dst + k * r + x`, for `x < width <= r` and `k < k_len`. Nothing else is read or written.
/// Answers false, having done nothing, where the caller's portable loop is the better choice.
///
/// # Safety
///
/// Every item named above must be valid, for reads in `src` and for writes in `dst`.
#[inline]
pub unsafe fn transpose_panel_32(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    r: usize,
    k_len: usize,
    width: usize,
) -> bool {
    if width < MIN_WIDTH || !crate::isa::native().has(crate::isa::Isa::X86_64Avx512f) {
        return false;
    }
    unsafe { transpose_panel_32_avx512(src, src_stride, dst, r, k_len, width) }
    true
}

#[target_feature(enable = "avx512f")]
unsafe fn transpose_panel_32_avx512(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    r: usize,
    k_len: usize,
    width: usize,
) {
    for k in (0..k_len).step_by(16) {
        let ks = (k_len - k).min(16);
        for x in (0..width).step_by(16) {
            unsafe {
                transpose_16x16_avx512(
                    src.offset(x as isize * src_stride).add(k),
                    src_stride,
                    dst.add(k * r + x),
                    r,
                    ks,
                    (width - x).min(16),
                )
            }
        }
    }
}

/// Transpose `rows` rows of `cols` items, both 16 at most, into `cols` rows of `rows` items.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_16x16_avx512(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    dst_stride: usize,
    cols: usize,
    rows: usize,
) {
    let load = ((1u32 << cols) - 1) as __mmask16;
    let store = ((1u32 << rows) - 1) as __mmask16;
    let mut v = [_mm512_setzero_ps(); 16];
    for (i, v) in v.iter_mut().enumerate().take(rows) {
        *v = unsafe { _mm512_maskz_loadu_ps(load, src.offset(i as isize * src_stride)) };
    }
    let mut t = v;
    for i in (0..16).step_by(2) {
        t[i] = _mm512_unpacklo_ps(v[i], v[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(v[i], v[i + 1]);
    }
    for i in (0..16).step_by(4) {
        v[i] = _mm512_shuffle_ps::<0x44>(t[i], t[i + 2]);
        v[i + 1] = _mm512_shuffle_ps::<0xee>(t[i], t[i + 2]);
        v[i + 2] = _mm512_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
        v[i + 3] = _mm512_shuffle_ps::<0xee>(t[i + 1], t[i + 3]);
    }
    for i in 0..4 {
        t[i] = _mm512_shuffle_f32x4::<0x88>(v[i], v[i + 4]);
        t[i + 4] = _mm512_shuffle_f32x4::<0xdd>(v[i], v[i + 4]);
        t[i + 8] = _mm512_shuffle_f32x4::<0x88>(v[i + 8], v[i + 12]);
        t[i + 12] = _mm512_shuffle_f32x4::<0xdd>(v[i + 8], v[i + 12]);
    }
    for i in 0..4 {
        v[i] = _mm512_shuffle_f32x4::<0x88>(t[i], t[i + 8]);
        v[i + 4] = _mm512_shuffle_f32x4::<0x88>(t[i + 4], t[i + 12]);
        v[i + 8] = _mm512_shuffle_f32x4::<0xdd>(t[i], t[i + 8]);
        v[i + 12] = _mm512_shuffle_f32x4::<0xdd>(t[i + 4], t[i + 12]);
    }
    for (j, v) in v.iter().enumerate().take(cols) {
        unsafe { _mm512_mask_storeu_ps(dst.add(j * dst_stride), store, *v) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transposes_every_width_and_length_and_nothing_else() {
        for r in [6, 12, 16, 32, 40, 80] {
            for width in [1, 5, 6, 7, 12, 15, 16, 17, 33, 80].into_iter().filter(|w| *w <= r) {
                for k_len in [1, 3, 15, 16, 17, 40] {
                    let stride = k_len + 3;
                    let src: Vec<f32> = (0..stride * width).map(|i| i as f32).collect();
                    let mut dst = vec![-1f32; r * k_len];
                    let done = unsafe {
                        transpose_panel_32(
                            src.as_ptr(),
                            stride as isize,
                            dst.as_mut_ptr(),
                            r,
                            k_len,
                            width,
                        )
                    };
                    for k in 0..k_len {
                        for x in 0..r {
                            let moved = done && x < width;
                            let expected = if moved { src[x * stride + k] } else { -1.0 };
                            assert_eq!(dst[k * r + x], expected, "r{r} w{width} k{k_len}: {k},{x}");
                        }
                    }
                }
            }
        }
    }
}
