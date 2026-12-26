use num_traits::Zero;

use crate::buffer_cache;
use crate::region::{self, Region};
use crate::{TractError, TractResult};
use std::alloc::*;
use std::collections::VecDeque;
use std::fmt::Display;
use std::hash::Hash;
use std::ptr::NonNull;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

crate::declare_knob!(
    global TRACT_BLOB_CACHE_BYTES,
    usize,
    128 << 20,
    "Bytes of freed large tensor buffers kept for reuse by a later allocation of the same layout, sparing the page faults of fresh memory on every run at the cost of keeping that memory resident; 0 frees them at once."
);

/// The smallest buffer kept by the freed-buffer cache: below it the allocator recycles memory
/// without returning it to the system.
const MIN_CACHED_BLOB_BYTES: usize = 256 << 10;

struct FreeBlocks {
    blocks: VecDeque<(Layout, usize)>,
    bytes: usize,
}

static FREE_BLOCKS: Mutex<FreeBlocks> =
    Mutex::new(FreeBlocks { blocks: VecDeque::new(), bytes: 0 });

fn take_cached(layout: Layout) -> Option<*mut u8> {
    if layout.size() < MIN_CACHED_BLOB_BYTES || TRACT_BLOB_CACHE_BYTES.get() == 0 {
        return None;
    }
    let mut free = FREE_BLOCKS.lock().ok()?;
    let ix = free.blocks.iter().rposition(|(l, _)| *l == layout)?;
    let (_, addr) = free.blocks.remove(ix)?;
    free.bytes -= layout.size();
    Some(addr as *mut u8)
}

/// A block for `layout` and its size: a kept large buffer of the same layout if there is one,
/// else one from the thread's [`buffer_cache`].
unsafe fn allocate_block(layout: Layout) -> (*mut u8, usize) {
    match take_cached(layout) {
        Some(data) => (data, layout.size()),
        None => unsafe { buffer_cache::allocate(layout) },
    }
}

/// Gives a block back: large ones to the freed-buffer cache, the rest to the thread's
/// [`buffer_cache`].
unsafe fn free_block(data: NonNull<u8>, layout: Layout) {
    if layout.size() < MIN_CACHED_BLOB_BYTES {
        unsafe { buffer_cache::release(data, layout) }
    } else {
        unsafe { release(data.as_ptr(), layout) }
    }
}

/// Keeps `data` for reuse, or frees it, along with the oldest kept buffers past the cache size.
unsafe fn release(data: *mut u8, layout: Layout) {
    let cap = if layout.size() < MIN_CACHED_BLOB_BYTES { 0 } else { TRACT_BLOB_CACHE_BYTES.get() };
    if layout.size() > cap {
        unsafe { dealloc(data, layout) };
        return;
    }
    let mut evicted = vec![];
    if let Ok(mut free) = FREE_BLOCKS.lock() {
        free.blocks.push_back((layout, data as usize));
        free.bytes += layout.size();
        while free.bytes > cap {
            let Some(oldest) = free.blocks.pop_front() else { break };
            free.bytes -= oldest.0.size();
            evicted.push(oldest);
        }
    } else {
        evicted.push((layout, data as usize));
    }
    for (layout, addr) in evicted {
        unsafe { dealloc(addr as *mut u8, layout) };
    }
}

pub struct Blob {
    layout: std::alloc::Layout,
    block: usize,
    data: *mut u8,
    /// Where the data is, if it is not a block of its own.
    region: Option<Arc<Region>>,
}

impl Default for Blob {
    #[inline]
    fn default() -> Blob {
        Blob::from_bytes(&[]).unwrap()
    }
}

impl Clone for Blob {
    #[inline]
    fn clone(&self) -> Self {
        Blob::from_bytes_alignment(self, self.layout.align()).unwrap()
    }
}

impl Drop for Blob {
    #[inline]
    fn drop(&mut self) {
        self.free();
    }
}

impl Eq for Blob {}

impl PartialEq for Blob {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.as_bytes() == other.as_bytes()
    }
}

impl Hash for Blob {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.layout.align().hash(state);
        self.as_bytes().hash(state);
    }
}

impl Blob {
    #[inline]
    pub unsafe fn new_for_size_and_align(size: usize, align: usize) -> Blob {
        unsafe { Self::for_layout(Layout::from_size_align_unchecked(size, align)) }
    }

    #[inline]
    pub unsafe fn ensure_size_and_align(&mut self, size: usize, align: usize) {
        if size > self.layout.size() || align > self.layout.align() {
            self.free();
            self.layout = unsafe { Layout::from_size_align_unchecked(size, align) };
            (self.data, self.block) = unsafe { allocate_block(self.layout) };
            assert!(!self.data.is_null());
        }
    }

    #[inline]
    pub unsafe fn for_layout(layout: Layout) -> Blob {
        let (mut data, mut block) = (null_mut(), 0);
        if layout.size() > 0 {
            (data, block) = unsafe { allocate_block(layout) };
            assert!(!data.is_null(), "failed to allocate {layout:?}");
        }
        Blob { layout, block, data, region: None }
    }

    #[inline]
    fn free(&mut self) {
        // The region goes with the last blob in it.
        if self.region.take().is_none()
            && let Some(data) = NonNull::new(self.data)
        {
            unsafe { free_block(data, self.block_layout()) }
        }
    }

    /// A blob for the weights of a model, which are read again and again as long as it lives. Many
    /// of them share the same memory: see `TRACT_HUGE_PAGES`. The bytes are not initialized.
    pub unsafe fn for_weights(layout: Layout) -> Blob {
        unsafe { Self::in_region(layout, region::allocate(layout)) }
    }

    /// A blob for weights as a file has them, about to be packed: its memory goes back to the
    /// system as soon as it is dropped, for the packed ones. The bytes are not initialized.
    pub unsafe fn for_raw_weights(layout: Layout) -> Blob {
        unsafe { Self::in_region(layout, region::alone(layout)) }
    }

    unsafe fn in_region(layout: Layout, found: Option<(*mut u8, Arc<Region>)>) -> Blob {
        match found {
            Some((data, region)) => {
                Blob { layout, block: layout.size(), data, region: Some(region) }
            }
            None => unsafe { Self::for_layout(layout) },
        }
    }

    fn block_layout(&self) -> Layout {
        unsafe { Layout::from_size_align_unchecked(self.block, self.layout.align()) }
    }

    #[inline]
    pub fn from_bytes(s: &[u8]) -> TractResult<Blob> {
        Self::from_bytes_alignment(s, 128)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.data.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.data.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn from_bytes_alignment(s: &[u8], alignment: usize) -> TractResult<Blob> {
        unsafe {
            let layout = Layout::from_size_align(s.len(), alignment)?;
            let blob = Self::for_layout(layout);
            if s.len() > 0 {
                std::ptr::copy_nonoverlapping(s.as_ptr(), blob.data, s.len());
            }
            Ok(blob)
        }
    }

    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl std::ops::DerefMut for Blob {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_bytes_mut()
    }
}

impl std::fmt::Display for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        assert!(self.data.is_null() == self.layout.size().is_zero());
        write!(
            fmt,
            "Blob of {} bytes (align @{}): {} {}",
            self.len(),
            self.layout.align(),
            String::from_utf8(
                self.iter()
                    .take(20)
                    .copied()
                    .flat_map(std::ascii::escape_default)
                    .collect::<Vec<u8>>()
            )
            .unwrap(),
            if self.len() >= 20 { "[...]" } else { "" }
        )
    }
}

impl std::fmt::Debug for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        <Self as Display>::fmt(self, fmt)
    }
}

impl TryFrom<&[u8]> for Blob {
    type Error = TractError;
    #[inline]
    fn try_from(s: &[u8]) -> Result<Blob, Self::Error> {
        Blob::from_bytes(s)
    }
}

unsafe impl Send for Blob {}
unsafe impl Sync for Blob {}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(len: usize, seed: usize) -> Blob {
        Blob::from_bytes(&(0..len).map(|i| (i * 7 + seed) as u8).collect::<Vec<_>>()).unwrap()
    }

    fn weights(size: usize, seed: usize) -> Blob {
        let layout = Layout::from_size_align(size, 128).unwrap();
        let mut weights = match seed % 3 {
            2 => unsafe { Blob::for_raw_weights(layout) },
            _ => unsafe { Blob::for_weights(layout) },
        };
        weights.copy_from_slice(&blob(size, seed));
        weights
    }

    #[test]
    fn weights_do_not_overlap() {
        let sizes = [0, 100, 70_000, 65_536, 3 << 20, 70 << 20, 100_001, 30 << 20, 40 << 20];
        let kept: Vec<Blob> = sizes.iter().enumerate().map(|(i, n)| weights(*n, i)).collect();
        for (ix, (size, kept)) in sizes.iter().zip(&kept).enumerate() {
            assert!(*kept == blob(*size, ix), "{size}");
            assert!(kept.is_empty() || (kept.as_ptr() as usize).is_multiple_of(128));
            assert_eq!(kept.region.is_some(), cfg!(target_os = "linux") && *size >= 65_536);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_region_lives_as_long_as_its_last_blob() {
        // Fills a region of its own: no other test puts anything there.
        let mut kept = weights(66 << 20, 1);
        let region = Arc::downgrade(kept.region.as_ref().unwrap());
        let copy = kept.clone();
        assert!(copy.region.is_none());
        unsafe { kept.ensure_size_and_align(68 << 20, 128) };
        assert!(kept.region.is_none() && region.upgrade().is_none());
        assert!(copy == blob(66 << 20, 1));
    }
}
