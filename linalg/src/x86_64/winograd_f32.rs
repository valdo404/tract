//! Winograd F(2,3) and F(4,3) convolutions of f32 images, transformed by vectors of 16 channels.
//!
//! Each tile of `t` x `t` output points is computed from `(t + 2)²` input points. Once
//! transformed, each of these points is independent of the others: the convolution becomes one
//! matrix product for each, between channels and tiles. It takes 2.25 times fewer multiplications
//! for tiles of 2, and 4 times fewer for tiles of 4.

use std::arch::x86_64::*;
use std::cell::RefCell;

use tract_data::internal::*;

use super::pack::transpose_16x16_avx512;
use crate::frame::mmm::{
    AsInputValue, FusedSpec, MMMInputValue, MatMatMul, MmmDispatch, OutputStore, Query,
};
use crate::multithread::{current_executor_threads, par_jobs};
use crate::winograd_f16::Geometry;

const LANES: usize = 16;
/// Side of the largest transformed tile.
const MAX_SIDE: usize = 6;
/// Items between the matrices of two points, for them not to fall in the same sets of the caches.
const GAP: usize = 80;
/// Vectors of channels that a job transforms at once.
const JOB_VECTORS: usize = 4;

/// Tiles of 4 interpolate at 0, ±NEAR, ±FAR and infinity. The usual 1 and 2 round off twice as
/// much.
const NEAR: f32 = 0.75;
const FAR: f32 = 1.5;
const NEAR_2: f32 = NEAR * NEAR;
const FAR_2: f32 = FAR * FAR;

/// The transform of a column of the kernel for tiles of `tile`: a row for each point.
fn kernel_transform(tile: usize) -> TractResult<Vec<[f64; 3]>> {
    match tile {
        2 => Ok(vec![[1., 0., 0.], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0., 0., 1.]]),
        4 => {
            let [near, far] = [NEAR as f64, FAR as f64];
            let row = |at: f64, over: f64| [1. / over, at / over, at * at / over];
            let near_over = 2. * near * near * (near * near - far * far);
            let far_over = 2. * far * far * (far * far - near * near);
            Ok(vec![
                row(0., near * near * far * far),
                row(near, near_over),
                row(-near, near_over),
                row(far, far_over),
                row(-far, far_over),
                [0., 0., 1.],
            ])
        }
        _ => bail!("No Winograd tiles of {tile}"),
    }
}

/// A convolution of an image `[ci, in_h, in_w]` by a constant 3x3 kernel and bias, of stride and
/// dilation 1.
#[derive(Debug)]
pub struct WinogradF32Conv {
    geo: Geometry,
    ci: usize,
    co: usize,
    tile: usize,
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    /// The transformed kernel, packed: a matrix `[co, ci]` for each point.
    kernels: Vec<Box<dyn MMMInputValue>>,
    /// Followed by zeros up to a whole vector.
    bias: Vec<f32>,
    block_bytes: usize,
}

/// A buffer that jobs write in, each at places of its own.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn at(self, offset: usize) -> *mut f32 {
        self.0.wrapping_add(offset)
    }
}

/// Where the transformed items of a block of tiles are: `[point][tile][channel]`.
#[derive(Clone, Copy)]
struct Points {
    channels: usize,
    point: usize,
}

impl Points {
    fn new(channels: usize, tiles: usize) -> Points {
        let channels = channels.next_multiple_of(LANES);
        Points { channels, point: tiles * channels + GAP }
    }
}

thread_local! {
    /// The transformed inputs and the products of the last convolution.
    static BUFFERS: RefCell<[Option<Tensor>; 2]> = const { RefCell::new([None, None]) };
}

/// A buffer of at least `len` items: `kept` if it is large enough.
fn at_least(kept: Option<Tensor>, len: usize) -> TractResult<Tensor> {
    match kept.filter(|kept| kept.len() >= len) {
        Some(kept) => Ok(kept),
        None => Tensor::zero_aligned::<f32>(&[len], 64),
    }
}

impl WinogradF32Conv {
    /// Whether this machine can run such a convolution.
    pub fn supported() -> bool {
        crate::isa::native().has(crate::isa::Isa::X86_64Avx512f)
    }

    /// A convolution by `kernel`, `[co, ci, 3, 3]`, plus `bias`, `[co]`, on tiles of `tile`, 2 or 4.
    /// It works by blocks of rows of tiles that take about `block_bytes` for each thread.
    pub fn new(
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: Geometry,
        tile: usize,
        block_bytes: usize,
    ) -> TractResult<WinogradF32Conv> {
        ensure!(Self::supported(), "No AVX-512");
        ensure!(kernel.len() == co * ci * 9 && bias.len() == co);
        ensure!(geo.out_h > 0 && geo.out_w > 0 && ci > 0 && co > 0);
        let g = kernel_transform(tile)?;
        let tiles = geo.out_h.div_ceil(tile) * geo.out_w.div_ceil(tile);
        let query = Query {
            allow_extractor: false,
            ..Query::plain(DatumType::F32, Some(co), Some(ci), Some(tiles))
        };
        let (mmm, packing, _) = MmmDispatch::native().pick(&query).context("No matmul found")?;
        let format = &mmm.packings()[packing].0;
        let mut kernels = Vec::with_capacity(g.len() * g.len());
        for down in &g {
            for across in &g {
                let point = kernel.as_chunks::<9>().0.iter().map(|taps| {
                    let row = |y: usize| -> f64 {
                        (0..3).map(|x| across[x] * taps[3 * y + x] as f64).sum()
                    };
                    (0..3).map(|y| down[y] * row(y)).sum::<f64>() as f32
                });
                let point = Tensor::from_shape(&[co, ci], &point.collect::<Vec<_>>())?;
                kernels.push(format.prepare_one(&point, 1, 0)?);
            }
        }
        let mut bias = bias.to_vec();
        bias.resize(co.next_multiple_of(LANES), 0.);
        Ok(WinogradF32Conv { geo, ci, co, tile, mmm, packing, kernels, bias, block_bytes })
    }

    /// Side of the output of a tile.
    pub fn tile(&self) -> usize {
        self.tile
    }

    /// The matrix kernel the products run on.
    pub fn kernel_name(&self) -> &str {
        self.mmm.name()
    }

    /// Multiplications and additions of the products.
    pub fn fmas(&self) -> usize {
        let tiles = self.geo.out_h.div_ceil(self.tile) * self.geo.out_w.div_ceil(self.tile);
        self.kernels.len() * self.co * self.ci * tiles
    }

    /// Convolves `input`, `[ci, in_h, in_w]`, into `output`, `[co, out_h, out_w]`.
    pub fn run(&self, input: &[f32], output: &mut [f32]) -> TractResult<()> {
        let geo = &self.geo;
        ensure!(input.len() == self.ci * geo.in_h * geo.in_w);
        ensure!(output.len() == self.co * geo.out_h * geo.out_w);
        let (rows, tiles_w) = (geo.out_h.div_ceil(self.tile), geo.out_w.div_ceil(self.tile));
        let row_bytes = self.kernels.len() * (self.ci + self.co) * tiles_w * size_of::<f32>();
        let block = (self.block_bytes * current_executor_threads() / row_bytes).clamp(1, rows);
        let block = rows.div_ceil(rows.div_ceil(block));
        let transformed = Points::new(self.ci, block * tiles_w);
        let products = Points::new(self.co, block * tiles_w);
        let points = self.kernels.len();
        let [v, u] = BUFFERS.take();
        let mut v = at_least(v, points * transformed.point)?;
        let mut u = at_least(u, points * products.point)?;
        let output = Shared(output.as_mut_ptr());
        for first in (0..rows).step_by(block) {
            let rows = block.min(rows - first);
            let tiles = rows * tiles_w;
            let v_items = Shared(v.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?.as_mut_ptr());
            let groups = self.ci.div_ceil(JOB_VECTORS * LANES);
            par_jobs(rows * groups, |job| {
                let (row, group) = (job / groups, job % groups);
                let to = v_items.at(row * tiles_w * transformed.channels);
                // SAFETY: AVX-512 was checked for at construction, and a job writes the items of
                // its own tiles and channels.
                unsafe { self.transform_input(input, first + row, group, to, transformed.point) };
                Ok(())
            })?;
            let stores: Vec<OutputStore> = (0..points)
                .map(|point| unsafe {
                    let channels = products.channels as isize;
                    let spec = self.mmm.c_from_data_and_strides(size_of::<f32>(), 1, channels);
                    spec.wrap_at(&mut u.view_mut(), point * products.point * size_of::<f32>())
                })
                .collect();
            par_jobs(points, |point| {
                let offset = point * transformed.point * size_of::<f32>();
                let shape = [self.ci, tiles];
                let strides = [1, transformed.channels as isize];
                let view = TensorView::from_bytes(&v, offset, &shape, &strides)?;
                let packed = self.mmm.packings()[self.packing].1.prepare_one_view(&view, 0, 1)?;
                let product = FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(&*self.kernels[point]),
                    b: AsInputValue::Borrowed(&*packed),
                    packing: self.packing,
                };
                // SAFETY: the operands are of these dimensions, and the store of the point its own.
                unsafe { self.mmm.run(self.co, tiles, &[product, FusedSpec::Store(stores[point])]) }
            })?;
            let u = u.try_as_plain_ram()?.as_slice::<f32>()?;
            let groups = self.co.div_ceil(JOB_VECTORS * LANES);
            par_jobs(rows * groups, |job| {
                let (row, group) = (job / groups, job % groups);
                let from = &u[row * tiles_w * products.channels..];
                // SAFETY: as above.
                unsafe { self.transform_output(from, products.point, first + row, group, output) };
                Ok(())
            })?;
        }
        BUFFERS.set([Some(v), Some(u)]);
        Ok(())
    }

    /// Transforms the input of a row of tiles, for a group of channels.
    #[target_feature(enable = "avx512f")]
    unsafe fn transform_input(
        &self,
        input: &[f32],
        row: usize,
        group: usize,
        to: *mut f32,
        point: usize,
    ) {
        let (geo, side) = (&self.geo, self.tile + 2);
        let tiles = geo.out_w.div_ceil(self.tile);
        let width = tiles * self.tile + 2;
        let plane = geo.in_h * geo.in_w;
        let used = geo.in_w.min(width - geo.pad_w.min(width));
        let channels = self.ci.next_multiple_of(LANES);
        let mut strip = vec![_mm512_setzero_ps(); side * width];
        let first = group * JOB_VECTORS * LANES;
        for c in (first..self.ci.min(first + JOB_VECTORS * LANES)).step_by(LANES) {
            for (y, items) in strip.chunks_exact_mut(width).enumerate() {
                let y = (row * self.tile + y).wrapping_sub(geo.pad_h);
                if y >= geo.in_h {
                    items.fill(_mm512_setzero_ps());
                    continue;
                }
                let from = input[c * plane + y * geo.in_w..].as_ptr();
                let items = items[geo.pad_w.min(width)..].as_mut_ptr() as *mut f32;
                for x in (0..used).step_by(LANES) {
                    let cols = LANES.min(used - x);
                    let lanes = LANES.min(self.ci - c);
                    unsafe {
                        let (from, items) = (from.add(x), items.add(x * LANES));
                        transpose_16x16_avx512(from, plane as isize, items, LANES, cols, lanes)
                    };
                }
            }
            for tile in 0..tiles {
                let from = strip[tile * self.tile..].as_ptr();
                let to = to.wrapping_add(tile * channels + c);
                unsafe {
                    match self.tile {
                        2 => transform::<4, 4>(from, width, to, point, input_2),
                        _ => transform::<6, 6>(from, width, to, point, input_4),
                    }
                }
            }
            debug_assert!(side <= MAX_SIDE);
        }
    }

    /// Makes the output of a row of tiles from their products, for a group of channels.
    #[target_feature(enable = "avx512f")]
    unsafe fn transform_output(
        &self,
        from: &[f32],
        point: usize,
        row: usize,
        group: usize,
        output: Shared,
    ) {
        let (geo, side) = (&self.geo, self.tile + 2);
        let tiles = geo.out_w.div_ceil(self.tile);
        let width = tiles * self.tile;
        let plane = geo.out_h * geo.out_w;
        let channels = self.co.next_multiple_of(LANES);
        let mut strip = vec![_mm512_setzero_ps(); self.tile * width];
        let first = group * JOB_VECTORS * LANES;
        for c in (first..self.co.min(first + JOB_VECTORS * LANES)).step_by(LANES) {
            let bias = unsafe { _mm512_loadu_ps(self.bias[c..][..LANES].as_ptr()) };
            for tile in 0..tiles {
                let from = &from[tile * channels + c..];
                assert!(from.len() >= (side * side - 1) * point + LANES);
                let items = |y: usize, x: usize| unsafe {
                    _mm512_loadu_ps(from.as_ptr().add((y * side + x) * point))
                };
                let to = strip[tile * self.tile..].as_mut_ptr();
                unsafe {
                    match self.tile {
                        2 => untransform::<4, 2>(items, bias, to, width, output_2),
                        _ => untransform::<6, 4>(items, bias, to, width, output_4),
                    }
                }
            }
            for (y, items) in strip.chunks_exact(width).enumerate() {
                let y = row * self.tile + y;
                if y >= geo.out_h {
                    break;
                }
                for x in (0..geo.out_w).step_by(LANES) {
                    let to = output.at(c * plane + y * geo.out_w + x);
                    let (lanes, cols) = (LANES.min(self.co - c), LANES.min(geo.out_w - x));
                    let items = items[x..].as_ptr() as *const f32;
                    unsafe { transpose_16x16_avx512(items, LANES as isize, to, plane, lanes, cols) }
                }
            }
        }
    }
}

/// Applies `f` along both axes of a tile, and scatters the result by points.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transform<const FROM: usize, const TO: usize>(
    from: *const __m512,
    stride: usize,
    to: *mut f32,
    point: usize,
    f: unsafe fn([__m512; FROM]) -> [__m512; TO],
) {
    unsafe {
        let mut rows = [[_mm512_setzero_ps(); TO]; FROM];
        for (y, row) in rows.iter_mut().enumerate() {
            *row = f(std::array::from_fn(|x| *from.add(y * stride + x)));
        }
        #[allow(clippy::needless_range_loop)]
        for x in 0..TO {
            let col = f(std::array::from_fn(|y| rows[y][x]));
            for (y, item) in col.iter().enumerate() {
                _mm512_storeu_ps(to.wrapping_add((y * TO + x) * point), *item);
            }
        }
    }
}

/// Applies `f` along both axes of the products of a tile.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn untransform<const FROM: usize, const TO: usize>(
    items: impl Fn(usize, usize) -> __m512,
    bias: __m512,
    to: *mut __m512,
    stride: usize,
    f: unsafe fn([__m512; FROM]) -> [__m512; TO],
) {
    unsafe {
        let mut rows = [[_mm512_setzero_ps(); TO]; FROM];
        for (y, row) in rows.iter_mut().enumerate() {
            *row = f(std::array::from_fn(|x| items(y, x)));
        }
        #[allow(clippy::needless_range_loop)]
        for x in 0..TO {
            let col = f(std::array::from_fn(|y| rows[y][x]));
            for (y, item) in col.iter().enumerate() {
                *to.add(y * stride + x) = _mm512_add_ps(*item, bias);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn input_2([a, b, c, d]: [__m512; 4]) -> [__m512; 4] {
    [_mm512_sub_ps(a, c), _mm512_add_ps(b, c), _mm512_sub_ps(c, b), _mm512_sub_ps(d, b)]
}

#[inline]
#[target_feature(enable = "avx512f")]
fn output_2([a, b, c, d]: [__m512; 4]) -> [__m512; 2] {
    [_mm512_add_ps(a, _mm512_add_ps(b, c)), _mm512_add_ps(_mm512_sub_ps(b, c), d)]
}

#[inline]
#[target_feature(enable = "avx512f")]
fn input_4([a, b, c, d, e, f]: [__m512; 6]) -> [__m512; 6] {
    let (near, far) = (_mm512_set1_ps(NEAR), _mm512_set1_ps(FAR));
    let (near_2, far_2) = (_mm512_set1_ps(NEAR_2), _mm512_set1_ps(FAR_2));
    let (sum, product) = (_mm512_set1_ps(NEAR_2 + FAR_2), _mm512_set1_ps(NEAR_2 * FAR_2));
    let (near_even, near_odd) = (_mm512_fnmadd_ps(far_2, c, e), _mm512_fnmadd_ps(far_2, b, d));
    let (far_even, far_odd) = (_mm512_fnmadd_ps(near_2, c, e), _mm512_fnmadd_ps(near_2, b, d));
    [
        _mm512_fmadd_ps(product, a, _mm512_fnmadd_ps(sum, c, e)),
        _mm512_fmadd_ps(near, near_odd, near_even),
        _mm512_fnmadd_ps(near, near_odd, near_even),
        _mm512_fmadd_ps(far, far_odd, far_even),
        _mm512_fnmadd_ps(far, far_odd, far_even),
        _mm512_fmadd_ps(product, b, _mm512_fnmadd_ps(sum, d, f)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
fn output_4([a, b, c, d, e, f]: [__m512; 6]) -> [__m512; 4] {
    let power = |of: f32, times: i32| _mm512_set1_ps(of.powi(times));
    let (near, far) = (_mm512_add_ps(b, c), _mm512_add_ps(d, e));
    let (near_odd, far_odd) = (_mm512_sub_ps(b, c), _mm512_sub_ps(d, e));
    let both = |times, near, far| {
        _mm512_fmadd_ps(power(FAR, times), far, _mm512_mul_ps(power(NEAR, times), near))
    };
    [
        _mm512_add_ps(a, _mm512_add_ps(near, far)),
        both(1, near_odd, far_odd),
        both(2, near, far),
        _mm512_add_ps(f, both(3, near_odd, far_odd)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(
        input: &[f32],
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: &Geometry,
    ) -> Vec<f64> {
        let mut output = vec![];
        for o in 0..co {
            for y in 0..geo.out_h {
                for x in 0..geo.out_w {
                    let mut sum = bias[o] as f64;
                    for (i, taps) in kernel[o * ci * 9..][..ci * 9].chunks_exact(9).enumerate() {
                        for (tap, weight) in taps.iter().enumerate() {
                            let y = (y + tap / 3).wrapping_sub(geo.pad_h);
                            let x = (x + tap % 3).wrapping_sub(geo.pad_w);
                            if y < geo.in_h && x < geo.in_w {
                                let item = input[(i * geo.in_h + y) * geo.in_w + x];
                                sum += *weight as f64 * item as f64;
                            }
                        }
                    }
                    output.push(sum);
                }
            }
        }
        output
    }

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1 << 23) as f32 - 1.
        };
        (0..len).map(|_| next()).collect()
    }

    #[test]
    fn winograd_is_the_convolution() -> TractResult<()> {
        if !WinogradF32Conv::supported() {
            return Ok(());
        }
        for (ci, co) in [(16, 32), (3, 5), (70, 33), (129, 64)] {
            for (in_h, in_w, pad_h, pad_w) in
                [(7, 7, 1, 1), (3, 3, 0, 0), (1, 1, 1, 1), (9, 22, 0, 1), (20, 35, 1, 2)]
            {
                let geo = Geometry {
                    in_h,
                    in_w,
                    pad_h,
                    pad_w,
                    out_h: in_h + 2 * pad_h - 2,
                    out_w: in_w + 2 * pad_w - 2,
                };
                let input = noise(ci * in_h * in_w, 1);
                let kernel = noise(ci * co * 9, 2);
                let bias = noise(co, 3);
                let expected = direct(&input, &kernel, &bias, (ci, co), &geo);
                for tile in [2, 4] {
                    for block_bytes in [1, 1 << 20] {
                        let conv =
                            WinogradF32Conv::new(&kernel, &bias, (ci, co), geo, tile, block_bytes)?;
                        let mut output = vec![f32::NAN; expected.len()];
                        conv.run(&input, &mut output)?;
                        let scale = (9. * ci as f64).sqrt();
                        let off = output.iter().zip(&expected).map(|(o, e)| (*o as f64 - e).abs());
                        let off = off.fold(0., f64::max) / scale;
                        ensure!(off < 5e-6, "off by {off:e} on {ci}x{co} {geo:?} by {tile}");
                    }
                }
            }
        }
        Ok(())
    }
}
