//! Q4_0 weights by activations in 8 bits, with SDOT.

use crate::block_quant::q4_0_dot::{F16, F32, run, with_packings};

#[cfg(target_arch = "aarch64")]
mod sdot {
    use crate::block_quant::q4_0_dot::{activation_block_bytes, weight_block_bytes};
    use std::arch::aarch64::*;

    /// `acc += codes . group`, by lanes of 4. The intrinsic is not in every rustc we support.
    #[inline(always)]
    unsafe fn dot(acc: int32x4_t, codes: int8x16_t, group: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        unsafe {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {codes:v}.16b, {group:v}.16b",
                acc = inout(vreg) acc, codes = in(vreg) codes, group = in(vreg) group,
                options(pure, nomem, nostack, preserves_flags)
            )
        }
        acc
    }

    /// `acc += codes . groups[LANE]`, by lanes of 4.
    #[inline(always)]
    unsafe fn dot_lane<const LANE: i32>(
        acc: int32x4_t,
        codes: int8x16_t,
        groups: int8x16_t,
    ) -> int32x4_t {
        let mut acc = acc;
        unsafe {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {codes:v}.16b, {groups:v}.4b[{lane}]",
                acc = inout(vreg) acc, codes = in(vreg) codes, groups = in(vreg) groups,
                lane = const LANE,
                options(pure, nomem, nostack, preserves_flags)
            )
        }
        acc
    }

    /// The codes of 16 rows by 4 values of `k`, in the order of the rows.
    #[inline(always)]
    unsafe fn codes(pa: *const u8) -> [int8x16_t; 4] {
        unsafe {
            let (a, b) = (vld1q_u8(pa), vld1q_u8(pa.add(16)));
            let low = vdupq_n_u8(0xf);
            [
                vreinterpretq_s8_u8(vandq_u8(a, low)),
                vreinterpretq_s8_u8(vandq_u8(b, low)),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(a)),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(b)),
            ]
        }
    }

    /// The scales of 16 rows. FCVTL from f16 is in the base instruction set.
    #[inline(always)]
    unsafe fn scales(pa: *const u8) -> [float32x4_t; 4] {
        let mut scales = [unsafe { vdupq_n_f32(0.) }; 4];
        for (i, s) in scales.iter_mut().enumerate() {
            unsafe {
                std::arch::asm!(
                    "ldr {s:d}, [{pa}]",
                    "fcvtl {s:v}.4s, {s:v}.4h",
                    s = out(vreg) *s, pa = in(reg) pa.add(i * 8),
                    options(pure, readonly, nostack, preserves_flags)
                )
            }
        }
        scales
    }

    pub unsafe fn add_blocks_16x1(
        mut pa: *const u8,
        mut pb: *const u8,
        blocks: usize,
        ab: &mut [[f32; 1]; 16],
    ) {
        unsafe {
            let ab = ab.as_mut_ptr() as *mut f32;
            let mut acc: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(ab.add(i * 4)));
            for _ in 0..blocks {
                // Two sums of each row, which wait for each other half as often.
                let mut sums = [[vdupq_n_s32(0); 4]; 2];
                for g in 0..4 {
                    for (half, sums) in sums.iter_mut().enumerate() {
                        let g = g * 2 + half;
                        let group =
                            vreinterpretq_s8_s32(vld1q_dup_s32(pb.add(8 + g * 4) as *const i32));
                        let codes = codes(pa.add(32 + g * 32));
                        for i in 0..4 {
                            sums[i] = dot(sums[i], codes[i], group);
                        }
                    }
                }
                let scale = *(pb as *const f32);
                let zero = vld1q_dup_s32(pb.add(4) as *const i32);
                let scales = scales(pa);
                for i in 0..4 {
                    let sum = vsubq_s32(vaddq_s32(sums[0][i], sums[1][i]), zero);
                    acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(sum), vmulq_n_f32(scales[i], scale));
                }
                pa = pa.add(weight_block_bytes(16));
                pb = pb.add(activation_block_bytes(1));
            }
            for i in 0..4 {
                vst1q_f32(ab.add(i * 4), acc[i]);
            }
        }
    }

    pub unsafe fn add_blocks_16x4(
        mut pa: *const u8,
        mut pb: *const u8,
        blocks: usize,
        ab: &mut [[f32; 4]; 16],
    ) {
        unsafe {
            // By columns, as the sums are.
            let mut acc = [[vdupq_n_f32(0.); 4]; 4];
            for _ in 0..blocks {
                let mut sums = [[vdupq_n_s32(0); 4]; 4];
                for g in 0..8 {
                    let groups = vld1q_s8(pb.add(32 + g * 16) as *const i8);
                    let codes = codes(pa.add(32 + g * 32));
                    for i in 0..4 {
                        sums[0][i] = dot_lane::<0>(sums[0][i], codes[i], groups);
                        sums[1][i] = dot_lane::<1>(sums[1][i], codes[i], groups);
                        sums[2][i] = dot_lane::<2>(sums[2][i], codes[i], groups);
                        sums[3][i] = dot_lane::<3>(sums[3][i], codes[i], groups);
                    }
                }
                let scales = scales(pa);
                for col in 0..4 {
                    let scale = *(pb as *const f32).add(col);
                    let zero = vld1q_dup_s32((pb as *const i32).add(4 + col));
                    for i in 0..4 {
                        let sum = vcvtq_f32_s32(vsubq_s32(sums[col][i], zero));
                        acc[col][i] = vfmaq_f32(acc[col][i], sum, vmulq_n_f32(scales[i], scale));
                    }
                }
                pa = pa.add(weight_block_bytes(16));
                pb = pb.add(activation_block_bytes(4));
            }
            let mut by_col = [[0f32; 16]; 4];
            for (col, acc) in by_col.iter_mut().zip(acc) {
                for i in 0..4 {
                    vst1q_f32(col.as_mut_ptr().add(i * 4), acc[i]);
                }
            }
            for (row, ab) in ab.iter_mut().enumerate() {
                for (col, ab) in ab.iter_mut().enumerate() {
                    *ab += by_col[col][row];
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod sdot {
    pub unsafe fn add_blocks_16x1(_: *const u8, _: *const u8, _: usize, _: &mut [[f32; 1]; 16]) {
        unreachable!()
    }
    pub unsafe fn add_blocks_16x4(_: *const u8, _: *const u8, _: usize, _: &mut [[f32; 4]; 16]) {
        unreachable!()
    }
}

unsafe fn kernel_16x1(op: *const crate::mmm::FusedKerSpec<f32>) -> isize {
    unsafe { run::<16, 1>(op, |_, pa, pb, k, _, ab| sdot::add_blocks_16x1(pa, pb, k, ab)) }
}

unsafe fn kernel_16x4(op: *const crate::mmm::FusedKerSpec<f32>) -> isize {
    unsafe { run::<16, 4>(op, |_, pa, pb, k, _, ab| sdot::add_blocks_16x4(pa, pb, k, ab)) }
}

// Above every kernel that reads these weights as floats, whatever its instruction set.
MMMRustKernel!(aarch64; kernel_16x1 => arm64dot_mmm_q40_16x1<f32>(16, 1) isa(Aarch64DotProd)
    packing[1] = q40f32 => |k| with_packings(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_packings(k, f16::datum_type());
    boost(|| 1000)
    store(f16)
);

MMMRustKernel!(aarch64; kernel_16x4 => arm64dot_mmm_q40_16x4<f32>(16, 4) isa(Aarch64DotProd)
    packing[1] = q40f32 => |k| with_packings(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_packings(k, f16::datum_type());
    boost(|| 1000)
    store(f16)
);

const _: () = assert!(F32 == 1 && F16 == 2);
