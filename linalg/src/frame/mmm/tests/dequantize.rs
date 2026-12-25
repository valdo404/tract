use crate::BinOp;
use crate::frame::mmm::*;
use crate::mmm_routines::MmmRoutine;
use tract_data::internal::*;

/// Every kernel that claims the spec against the plain formula, on whole and border tiles, with
/// C contiguous along either axis.
#[test]
fn kernels_dequantize_as_the_formula() -> TractResult<()> {
    let mut seen = 0;
    let all = Tensor::zero::<f32>(&[0])?;
    for ker in inventory::iter::<MmmRoutine>().map(|routine| (routine.make)()) {
        let probe = FusedSpec::Dequantize {
            scale: 1.,
            scales: Some(all.view()),
            offset: Some(all.view()),
            floor: None,
        };
        if !ker.runnable() || !ker.can_fuse(&probe) {
            continue;
        }
        seen += 1;
        let (mr, nr) = (ker.mr(), ker.nr());
        for (m, n) in [(mr, nr), (2 * mr, 2 * nr), (mr + 1, nr + 1), (1, 1), (2 * mr - 1, nr)] {
            let rows = tensor1(&(0..m).map(|r| 7 * r as i32 - 40).collect::<Vec<_>>());
            let offset = tensor1(&(0..n).map(|c| c as f32 * 0.75 - 9.).collect::<Vec<_>>());
            let scales = tensor1(&(0..n).map(|c| 0.1 + c as f32 * 0.01).collect::<Vec<_>>());
            for (scales, offset, floor) in [
                (None, None, None),
                (None, Some(&offset), None),
                (None, None, Some(0.)),
                (None, Some(&offset), Some(-2.)),
                (Some(&scales), None, None),
                (Some(&scales), Some(&offset), Some(-2.)),
            ] {
                for (m_axis, n_axis) in [(0, 1), (1, 0)] {
                    let shape = if m_axis == 0 { [m, n] } else { [n, m] };
                    let mut c = Tensor::zero::<f32>(&shape)?;
                    unsafe {
                        let store = ker.c_view(Some(m_axis), Some(n_axis)).wrap(&mut c.view_mut());
                        ker.run(
                            m,
                            n,
                            &[
                                FusedSpec::BinPerRow(rows.view(), BinOp::Add),
                                FusedSpec::Dequantize {
                                    scale: 0.3,
                                    scales: scales.map(|t| t.view()),
                                    offset: offset.map(|t| t.view()),
                                    floor,
                                },
                                FusedSpec::Store(store),
                            ],
                        )?;
                    }
                    let c = c.to_plain_array_view::<f32>()?;
                    for row in 0..m {
                        for col in 0..n {
                            let scale =
                                if scales.is_some() { 0.1 + col as f32 * 0.01 } else { 0.3 };
                            let mut expected = (7 * row as i32 - 40) as f32 * scale;
                            if offset.is_some() {
                                expected += col as f32 * 0.75 - 9.;
                            }
                            if let Some(floor) = floor {
                                expected = expected.max(floor);
                            }
                            let at = if m_axis == 0 { [row, col] } else { [col, row] };
                            ensure!(c[&at[..]] == expected, "{} {m}x{n} at {at:?}", ker.name());
                        }
                    }
                }
            }
        }
    }
    ensure!(seen > 0);
    Ok(())
}
