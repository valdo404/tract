//! Plain Rust loops, compiled for more than the base instruction set of the target.

/// Runs `f` compiled for AVX2 where the machine has it, as it is elsewhere.
///
/// For short loops the compiler vectorises by itself, over enough items to forget the call. What
/// `f` calls must be inlined in it to be compiled along. The results do not depend on the
/// machine: the compiler neither fuses nor reorders operations on floats.
#[inline]
pub fn vectorized<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn with_avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { with_avx2(f) };
        }
    }
    f()
}
