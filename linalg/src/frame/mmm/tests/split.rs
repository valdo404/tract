use crate::BinOp;
use crate::frame::mmm::*;
use crate::mmm_routines::MmmRoutine;
use tract_data::internal::*;

fn operand(shape: [usize; 2], seed: usize) -> Tensor {
    let items = (0..shape[0] * shape[1]).map(|i| ((i + seed) * 7919 % 613) as f32 / 97. - 3.);
    Tensor::from_shape(&shape, &items.collect::<Vec<_>>()).unwrap()
}

/// Checks that `run`, given the specs of a product then an offset, a floor and a store, gives what
/// the kernel does in one go. Not all shapes are whole tiles, nor whole blocks of k.
fn check(
    ker: &dyn MatMatMul,
    packing: usize,
    run: impl Fn(usize, usize, &[FusedSpec]) -> TractResult<()>,
) -> TractResult<()> {
    let (mr, nr) = (ker.mr(), ker.nr());
    for (m, n) in [(2 * mr, 2 * nr), (mr + 1, nr + 1), (2 * mr - 1, nr), (1, 1)] {
        for k in [70, 96] {
            let (pack_a, pack_b) = &ker.packings()[packing];
            let a = pack_a.prepare_one(&operand([k, m], 1), 0, 1)?;
            let b = pack_b.prepare_one(&operand([k, n], 5), 0, 1)?;
            let rows = operand([1, m], 3);
            for (m_axis, n_axis) in [(0, 1), (1, 0)] {
                let shape = if m_axis == 0 { [m, n] } else { [n, m] };
                let mut found = [Tensor::zero::<f32>(&shape)?, Tensor::zero::<f32>(&shape)?];
                for (split, c) in [false, true].into_iter().zip(&mut found) {
                    let c =
                        unsafe { ker.c_view(Some(m_axis), Some(n_axis)).wrap(&mut c.view_mut()) };
                    let specs = [
                        FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(&*a),
                            b: AsInputValue::Borrowed(&*b),
                            packing,
                        },
                        FusedSpec::BinPerRow(rows.view(), BinOp::Add),
                        FusedSpec::BinScalar(&Tensor::from(-40f32), BinOp::Max),
                        FusedSpec::Store(c),
                    ];
                    if split {
                        run(m, n, &specs)?;
                    } else {
                        unsafe { ker.run(m, n, &specs)? };
                    }
                }
                // Kernels of a single column keep several partial sums.
                let close = if nr > 1 { Approximation::Exact } else { Approximation::Approximate };
                found[0]
                    .close_enough(&found[1], close)
                    .with_context(|| format!("{} {m}x{k}x{n}", ker.name()))?;
            }
        }
    }
    Ok(())
}

#[test]
fn passes_along_k_change_no_result() -> TractResult<()> {
    let mut seen = 0;
    for ker in inventory::iter::<MmmRoutine>().map(|routine| (routine.make)()) {
        if !ker.runnable() || ker.internal_type() != f32::datum_type() {
            continue;
        }
        for (packing, (a, b)) in ker.packings().iter().enumerate() {
            let is_split = |format: &dyn MMMInputFormat| {
                format.k_stride_bytes().is_some()
                    && format.precursor() == crate::WeightType::Plain(f32::datum_type())
            };
            if !is_split(&**a) || !is_split(&**b) {
                continue;
            }
            seen += 1;
            check(&*ker, packing, |m, n, specs| {
                let passes = split_along_k(f32::datum_type(), 20, specs).unwrap();
                ensure!(passes.len() > 1);
                passes.iter().try_for_each(|specs| unsafe { ker.run(m, n, specs) })
            })?;
        }
    }
    ensure!(seen > 0);
    Ok(())
}

#[test]
fn passes_run_in_order_on_each_part_of_c() -> TractResult<()> {
    let ker = &*crate::generic::mmm::generic_f32_4x4;
    let run = |m: usize, n: usize, specs: &[FusedSpec]| {
        let passes = split_along_k(f32::datum_type(), 16, specs).unwrap();
        unsafe { run_split(ker, m, n, &passes) }
    };
    check(ker, 0, run)?;
    #[cfg(feature = "multithread-mm")]
    crate::multithread::multithread_tract_scope(
        crate::multithread::Executor::multithread(3),
        || check(ker, 0, run),
    )?;
    Ok(())
}

#[test]
fn sums_that_c_can_not_hold_are_not_split() -> TractResult<()> {
    let ker = &*crate::generic::mmm::generic_f32_4x4;
    let (pack_a, pack_b) = &MatMatMul::packings(ker)[0];
    let a = pack_a.prepare_one(&operand([64, 4], 1), 0, 1)?;
    let b = pack_b.prepare_one(&operand([64, 4], 1), 0, 1)?;
    let product = FusedSpec::AddMatMul {
        a: AsInputValue::Borrowed(&*a),
        b: AsInputValue::Borrowed(&*b),
        packing: 0,
    };
    let mut c = Tensor::zero::<f32>(&[4, 4])?;
    let c = unsafe { ker.c_view(Some(0), Some(1)).wrap(&mut c.view_mut()) };
    let store = FusedSpec::Store(c);
    let split = |acc: DatumType, specs: &[FusedSpec]| split_along_k(acc, 16, specs).is_some();
    let f32 = f32::datum_type();
    ensure!(split(f32, &[product.clone(), store.clone()]));
    ensure!(!split(i32::datum_type(), &[product.clone(), store.clone()]));
    ensure!(!split(f32, &[product.clone(), FusedSpec::AddUnicast(c), store.clone()]));
    ensure!(!split(f32, &[product.clone(), store.clone(), store.clone()]));
    ensure!(!split(f32, &[FusedSpec::AddUnicast(c), product, store]));
    Ok(())
}
