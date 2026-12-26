//! The few operations on vectors that the attention needs, for each instruction set.

use tract_nnef::prelude::{Datum, f16};

/// Lanes of the widest vector.
pub const MAX_LANES: usize = 16;

/// A vector of `LANES` f32. A method may only be called where its instructions are.
pub trait Vector: Copy {
    const LANES: usize;

    unsafe fn load(from: *const f32) -> Self;
    /// `LANES` numbers of 16 bits.
    unsafe fn load_half(from: *const f16) -> Self;
    unsafe fn store(self, to: *mut f32);
    unsafe fn splat(x: f32) -> Self;
    unsafe fn add(self, other: Self) -> Self;
    unsafe fn mul(self, other: Self) -> Self;
    /// `self * b + c`.
    unsafe fn mul_add(self, b: Self, c: Self) -> Self;
    /// The largest of each lane, that of `other` where `self` is a NaN.
    unsafe fn max(self, other: Self) -> Self;
    /// The high half added to the low one, and so on with the halves of the result.
    unsafe fn sum(self) -> f32;
    unsafe fn largest(self) -> f32;
    /// 2 to the power of the integer in the low bits of each lane.
    unsafe fn power_of_low_bits(self) -> Self;
    /// `self`, with 0 in the lanes where `x` is at most `limit`.
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self;

    #[inline(always)]
    unsafe fn zero() -> Self {
        unsafe { Self::splat(0.) }
    }
}

/// What keys and values are held in. They are computed with as f32.
pub trait Number: Datum + Copy {
    /// # Safety
    /// `V::LANES` numbers have to be there, and the processor has to have the instructions of `V`.
    unsafe fn load<V: Vector>(from: *const Self) -> V;
}

impl Number for f32 {
    #[inline(always)]
    unsafe fn load<V: Vector>(from: *const f32) -> V {
        unsafe { V::load(from) }
    }
}

impl Number for f16 {
    #[inline(always)]
    unsafe fn load<V: Vector>(from: *const f16) -> V {
        unsafe { V::load_half(from) }
    }
}

impl Vector for f32 {
    const LANES: usize = 1;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { *from }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        unsafe { (*from).to_f32() }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { *to = self }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        x
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        self + other
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        self * other
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        self * b + c
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        if self > other { self } else { other }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        self
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        f32::from_bits((self.to_bits() << 23).wrapping_add(127 << 23))
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        if x <= limit { 0. } else { self }
    }
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx512(__m512);

#[cfg(target_arch = "x86_64")]
impl Vector for Avx512 {
    const LANES: usize = 16;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { Avx512(_mm512_loadu_ps(from)) }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        unsafe { Avx512(_mm512_cvtph_ps(_mm256_loadu_si256(from.cast()))) }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { _mm512_storeu_ps(to, self.0) }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        unsafe { Avx512(_mm512_set1_ps(x)) }
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        unsafe { Avx512(_mm512_add_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        unsafe { Avx512(_mm512_mul_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Avx512(_mm512_fmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        unsafe { Avx512(_mm512_max_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        unsafe { _mm512_reduce_add_ps(self.0) }
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe { _mm512_reduce_max_ps(self.0) }
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        unsafe {
            let power = _mm512_slli_epi32::<23>(_mm512_castps_si512(self.0));
            let power = _mm512_add_epi32(power, _mm512_set1_epi32(127 << 23));
            Avx512(_mm512_castsi512_ps(power))
        }
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        unsafe {
            let small = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(x.0, _mm512_set1_ps(limit));
            Avx512(_mm512_mask_mov_ps(self.0, small, _mm512_setzero_ps()))
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx2(__m256);

#[cfg(target_arch = "x86_64")]
impl Vector for Avx2 {
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { Avx2(_mm256_loadu_ps(from)) }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        unsafe { Avx2(_mm256_cvtph_ps(_mm_loadu_si128(from.cast()))) }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { _mm256_storeu_ps(to, self.0) }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        unsafe { Avx2(_mm256_set1_ps(x)) }
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        unsafe { Avx2(_mm256_add_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        unsafe { Avx2(_mm256_mul_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Avx2(_mm256_fmadd_ps(self.0, b.0, c.0)) }
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        unsafe { Avx2(_mm256_max_ps(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        unsafe {
            let half =
                _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
            _mm_cvtss_f32(_mm_add_ss(half, _mm_movehdup_ps(half)))
        }
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe {
            let half =
                _mm_max_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let half = _mm_max_ps(half, _mm_movehl_ps(half, half));
            _mm_cvtss_f32(_mm_max_ss(half, _mm_movehdup_ps(half)))
        }
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        unsafe {
            let power = _mm256_slli_epi32::<23>(_mm256_castps_si256(self.0));
            let power = _mm256_add_epi32(power, _mm256_set1_epi32(127 << 23));
            Avx2(_mm256_castsi256_ps(power))
        }
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        unsafe {
            let small = _mm256_cmp_ps::<_CMP_LE_OQ>(x.0, _mm256_set1_ps(limit));
            Avx2(_mm256_andnot_ps(small, self.0))
        }
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub struct Neon(float32x4_t);

#[cfg(target_arch = "aarch64")]
impl Vector for Neon {
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        unsafe { Neon(vld1q_f32(from)) }
    }

    #[inline(always)]
    unsafe fn load_half(from: *const f16) -> Self {
        // In every processor of 64 bits, but its intrinsic asks for the arithmetic in 16 bits.
        unsafe {
            let wide: float32x4_t;
            std::arch::asm!(
                "ldr {x:d}, [{from}]",
                "fcvtl {x:v}.4s, {x:v}.4h",
                from = in(reg) from,
                x = out(vreg) wide,
                options(pure, readonly, nostack, preserves_flags),
            );
            Neon(wide)
        }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        unsafe { vst1q_f32(to, self.0) }
    }

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        unsafe { Neon(vdupq_n_f32(x)) }
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        unsafe { Neon(vaddq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        unsafe { Neon(vmulq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn mul_add(self, b: Self, c: Self) -> Self {
        unsafe { Neon(vfmaq_f32(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    unsafe fn max(self, other: Self) -> Self {
        unsafe { Neon(vmaxnmq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        unsafe { vaddv_f32(vadd_f32(vget_low_f32(self.0), vget_high_f32(self.0))) }
    }

    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        unsafe { vmaxnmvq_f32(self.0) }
    }

    #[inline(always)]
    unsafe fn power_of_low_bits(self) -> Self {
        unsafe {
            let power = vshlq_n_s32::<23>(vreinterpretq_s32_f32(self.0));
            Neon(vreinterpretq_f32_s32(vaddq_s32(power, vdupq_n_s32(127 << 23))))
        }
    }

    #[inline(always)]
    unsafe fn zero_if_at_most(self, x: Self, limit: f32) -> Self {
        unsafe {
            let small = vcleq_f32(x.0, vdupq_n_f32(limit));
            Neon(vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(self.0), small)))
        }
    }
}
