//! The inner loop of selective state-space models.

/// One step of one head of a Mamba-2 recurrence: `state = decay * state + x (x) b`, then
/// `output = state . c`, for a `[P, N]` state, `x` and `output` of P items, `b` and `c` of N.
///
/// The results do not depend on the machine, as no product is fused with a sum.
pub fn selective_step(
    state: &mut [f32],
    decay: f32,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    output: &mut [f32],
) {
    assert!(state.len() == x.len() * b.len() && b.len() == c.len() && x.len() == output.len());
    if b.is_empty() {
        output.fill(0.);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2(s: &mut [f32], decay: f32, x: &[f32], b: &[f32], c: &[f32], output: &mut [f32]) {
            portable(s, decay, x, b, c, output)
        }
        #[target_feature(enable = "avx512f")]
        fn avx512(s: &mut [f32], decay: f32, x: &[f32], b: &[f32], c: &[f32], output: &mut [f32]) {
            portable(s, decay, x, b, c, output)
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { avx512(state, decay, x, b, c, output) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { avx2(state, decay, x, b, c, output) };
        }
    }
    portable(state, decay, x, b, c, output)
}

#[inline(always)]
fn portable(state: &mut [f32], decay: f32, x: &[f32], b: &[f32], c: &[f32], output: &mut [f32]) {
    // As many partial sums, for the compiler to add vectors.
    const LANES: usize = 16;
    let (b_blocks, b_rest) = b.as_chunks::<LANES>();
    let (c_blocks, c_rest) = c.as_chunks::<LANES>();
    for ((row, &x), output) in state.chunks_exact_mut(b.len()).zip(x).zip(output) {
        let mut sums = [0f32; LANES];
        let (blocks, rest) = row.as_chunks_mut::<LANES>();
        for ((row, b), c) in blocks.iter_mut().zip(b_blocks).zip(c_blocks) {
            for i in 0..LANES {
                row[i] = row[i] * decay + x * b[i];
            }
            for i in 0..LANES {
                sums[i] += row[i] * c[i];
            }
        }
        let mut sum = sums.iter().sum::<f32>();
        for ((state, b), c) in rest.iter_mut().zip(b_rest).zip(c_rest) {
            *state = *state * decay + x * b;
            sum += *state * c;
        }
        *output = sum;
    }
}
