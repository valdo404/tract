//! Products whose A panels are extracted: the walk keeps several of them.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::frame::mmm::*;
use crate::generic::mmm::generic_f32_4x4;
use crate::multithread::{Executor, multithread_tract_scope};
use tract_data::internal::*;

const K: usize = 5;

static EXTRACTED: AtomicUsize = AtomicUsize::new(0);

unsafe fn copy(from: *const u8, to: *mut u8, k: usize) {
    EXTRACTED.fetch_add(1, Ordering::Relaxed);
    unsafe { to.copy_from_nonoverlapping(from, 4 * k * 4) };
}

/// More panels than are kept, a last one that is short, and as much for the columns.
#[test]
fn panels_are_extracted_once_and_for_the_right_rows() -> TractResult<()> {
    let ker = generic_f32_4x4.mmm();
    let (a_format, b_format) = &ker.packings()[0];
    let extractor = PanelExtractor {
        name: "copy".into(),
        from: a_format.clone(),
        to: a_format.clone(),
        kernel: PanelExtractKernel::Native(copy),
        built: true,
        isa: crate::isa::IsaReq::ANY,
    };
    for (m, n) in [(151, 13), (151, 4), (3, 13), (64, 8)] {
        let values = |len: usize| (0..len).map(|i| (i * 31 % 17) as f32 - 8.).collect::<Vec<_>>();
        let a = Tensor::from_shape(&[m, K], &values(m * K))?;
        let b = Tensor::from_shape(&[K, n], &values(K * n))?;
        let (a, b) = (a_format.prepare_one(&a, 1, 0)?, b_format.prepare_one(&b, 0, 1)?);
        let data = a.downcast_ref::<EagerPackedInput>().unwrap().clone();
        let extracted = PanelExtractInput { format: extractor.clone(), data };
        let run = |a: &dyn MMMInputValue| -> TractResult<Tensor> {
            let mut c = Tensor::zero::<f32>(&[m, n])?;
            let store = unsafe { ker.c_view(Some(0), Some(1)).wrap(&mut c.view_mut()) };
            let (a, b) = (AsInputValue::Borrowed(a), AsInputValue::Borrowed(&*b));
            let specs = [FusedSpec::AddMatMul { a, b, packing: 0 }, FusedSpec::Store(store)];
            unsafe { ker.run(m, n, &specs)? };
            Ok(c)
        };
        let expected = run(&*a)?;
        EXTRACTED.store(0, Ordering::Relaxed);
        let found = multithread_tract_scope(Executor::SingleThread, || run(&extracted))?;
        ensure!(found == expected, "{m} by {n}");
        ensure!(EXTRACTED.load(Ordering::Relaxed) == m.div_ceil(4), "{m} by {n}");
        #[cfg(all(feature = "multithread-mm", not(target_family = "wasm")))]
        ensure!(multithread_tract_scope(Executor::multithread(3), || run(&extracted))? == expected);
    }
    Ok(())
}
