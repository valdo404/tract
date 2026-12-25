use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::frame::mmm::*;
use crate::multithread::{Executor, multithread_tract_scope};
use tract_data::internal::*;

/// Panels copied to the buffer each time they are asked for, and counted.
#[derive(Clone, Debug)]
struct OnDemand {
    packed: Arc<dyn MMMInputValue>,
    made: Arc<AtomicUsize>,
}

impl std::fmt::Display for OnDemand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::hash::Hash for OnDemand {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.made).hash(state)
    }
}

impl PartialEq for OnDemand {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.made, &other.made)
    }
}

impl Eq for OnDemand {}

impl OnDemand {
    fn len(&self) -> usize {
        let format = self.format();
        self.k().div_ceil(format.k_alignment()) * format.k_stride_bytes().unwrap()
    }
}

impl MMMInputValue for OnDemand {
    fn format(&self) -> &dyn MMMInputFormat {
        self.packed.format()
    }
    fn scratch_panel_buffer_layout(&self) -> Option<std::alloc::Layout> {
        Some(std::alloc::Layout::from_size_align(self.len(), 64).unwrap())
    }
    fn panel_bytes(&self, i: usize, buffer: Option<*mut u8>) -> TractResult<*const u8> {
        self.made.fetch_add(1, Ordering::Relaxed);
        let buffer = buffer.unwrap();
        unsafe { buffer.copy_from(self.packed.panel_bytes(i, None)?, self.len()) };
        Ok(buffer)
    }
    fn mn(&self) -> usize {
        self.packed.mn()
    }
    fn k(&self) -> usize {
        self.packed.k()
    }
    fn exotic_fact(&self) -> &dyn ExoticFact {
        self.packed.exotic_fact()
    }
    fn k_part(&self, k: Range<usize>) -> Option<Box<dyn MMMInputValue>> {
        let packed = self.packed.k_part(k)?.into();
        Some(Box::new(OnDemand { packed, made: self.made.clone() }))
    }
    fn extract_at_mn_f16(&self, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("not extracted")
    }
    fn extract_at_mn_f32(&self, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("not extracted")
    }
}

/// Chunks of a product that share a panel made on demand do not make it again.
#[test]
fn panels_made_on_demand_are_made_once() -> TractResult<()> {
    let ker = &*crate::generic::mmm::generic_f32_4x4;
    let operand = |mn: usize| {
        let items = (0..1100 * mn).map(|i| (i * 7919 % 613) as f32 / 97. - 3.);
        Tensor::from_shape(&[1100, mn], &items.collect::<Vec<_>>())
    };
    let (pack_a, pack_b) = &MatMatMul::packings(ker)[0];
    for (m, n) in [(7, 200), (200, 7), (30, 30)] {
        let [a, b] = [(pack_a, m), (pack_b, n)].map(|(pack, mn)| {
            let packed = pack.prepare_one(&operand(mn).unwrap(), 0, 1).unwrap().into();
            OnDemand { packed, made: Arc::default() }
        });
        let run = |a: &dyn MMMInputValue, b: &dyn MMMInputValue| {
            let mut c = Tensor::zero::<f32>(&[m, n])?;
            let store = unsafe { ker.c_view(Some(0), Some(1)).wrap(&mut c.view_mut()) };
            let (a, b) = (AsInputValue::Borrowed(a), AsInputValue::Borrowed(b));
            let product = FusedSpec::AddMatMul { a, b, packing: 0 };
            unsafe { ker.run(m, n, &[product, FusedSpec::Store(store)])? };
            TractResult::Ok(c)
        };
        let expected = run(&*a.packed, &*b.packed)?;
        ensure!(expected == multithread_tract_scope(Executor::multithread(4), || run(&a, &b))?);
        // Whole by the only chunk that reads them, or beforehand, with k cut in three.
        for value in [&a, &b] {
            let (made, panels) = (value.made.load(Ordering::Relaxed), value.panels_count());
            ensure!(made == panels || made == 3 * panels, "{made} for {panels} panels");
        }
    }
    Ok(())
}
