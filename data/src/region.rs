//! Memory for what a model keeps as long as it lives: its weights, one after the other in large
//! regions, on huge pages where the system has them.
//!
//! A processor reads the memory ahead of a program, but stops at the end of each page, and has to
//! look up where the next one is. A language model reads all of its weights for each token: with
//! pages of 4 KiB, it waits for that more than for the memory itself. Huge pages have to be
//! aligned, so weights allocated one by one leave out a part of each: hence the regions.
use std::alloc::Layout;
#[cfg(not(target_os = "linux"))]
use std::alloc::{alloc, dealloc};
use std::sync::{Arc, Mutex, Weak};

crate::declare_knob!(
    global TRACT_HUGE_PAGES,
    bool,
    true,
    "Gather the quantized weights of the models in regions of memory for which huge pages are asked, on Linux."
);

/// The size of a huge page on most processors with pages of 4 KiB.
const HUGE_PAGE: usize = 2 << 20;
/// The memory asked at once. Only what is written takes room.
const REGION: usize = 32 * HUGE_PAGE;
/// Smaller blocks are not worth keeping a region alive.
const MIN_BLOCK: usize = 64 << 10;

pub(crate) struct Region {
    data: *mut u8,
    layout: Layout,
}

unsafe impl Send for Region {}
unsafe impl Sync for Region {}

impl Drop for Region {
    fn drop(&mut self) {
        unsafe { give_back(self.data, self.layout) }
    }
}

impl Region {
    fn new(size: usize, huge_pages: bool) -> Option<Region> {
        let layout = Layout::from_size_align(size, HUGE_PAGE).ok()?.pad_to_align();
        let data = unsafe { ask(layout, huge_pages) }?;
        Some(Region { data, layout })
    }
}

/// Memory straight from the system: the allocator keeps what is freed, in the middle of what is
/// not, and the weights of a model are many times larger than anything else.
#[cfg(target_os = "linux")]
unsafe fn ask(layout: Layout, huge_pages: bool) -> Option<*mut u8> {
    use std::ptr::null_mut;
    let (size, align) = (layout.size(), layout.align());
    unsafe {
        let (access, flags) =
            (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS);
        let data = libc::mmap(null_mut(), size + align, access, flags, -1, 0);
        if data == libc::MAP_FAILED {
            return None;
        }
        // The system aligns on its own pages: cut what is before and after.
        let before = data.align_offset(align);
        let start = data.byte_add(before);
        if before > 0 {
            libc::munmap(data, before);
        }
        if align > before {
            libc::munmap(start.byte_add(size), align - before);
        }
        if huge_pages {
            // A refusal changes nothing but the speed.
            libc::madvise(start, size, libc::MADV_HUGEPAGE);
        }
        Some(start as *mut u8)
    }
}

#[cfg(target_os = "linux")]
unsafe fn give_back(data: *mut u8, layout: Layout) {
    unsafe { libc::munmap(data as *mut libc::c_void, layout.size()) };
}

#[cfg(not(target_os = "linux"))]
unsafe fn ask(layout: Layout, _huge_pages: bool) -> Option<*mut u8> {
    let data = unsafe { alloc(layout) };
    (!data.is_null()).then_some(data)
}

#[cfg(not(target_os = "linux"))]
unsafe fn give_back(data: *mut u8, layout: Layout) {
    unsafe { dealloc(data, layout) }
}

/// The region being filled, for as long as something in it is alive, and how much of it is taken.
static CURRENT: Mutex<(Weak<Region>, usize)> = Mutex::new((Weak::new(), 0));

fn is_worth_it(layout: Layout) -> bool {
    cfg!(target_os = "linux")
        && layout.size() >= MIN_BLOCK
        && layout.align() <= HUGE_PAGE
        && TRACT_HUGE_PAGES.get()
}

/// A region for one block, which goes back to the system with it.
pub(crate) fn alone(layout: Layout) -> Option<(*mut u8, Arc<Region>)> {
    if !is_worth_it(layout) {
        return None;
    }
    let region = Region::new(layout.size(), false)?;
    Some((region.data, Arc::new(region)))
}

/// Room for `layout` in a region, which lives as long as one of its blocks does. None if it is
/// not worth it, or if there is no memory left.
pub(crate) fn allocate(layout: Layout) -> Option<(*mut u8, Arc<Region>)> {
    if !is_worth_it(layout) {
        return None;
    }
    let mut current = CURRENT.lock().ok()?;
    if let Some(region) = current.0.upgrade() {
        let start = current.1.next_multiple_of(layout.align());
        if start + layout.size() <= region.layout.size() {
            current.1 = start + layout.size();
            return Some((unsafe { region.data.add(start) }, region));
        }
    }
    let region = Arc::new(Region::new(layout.size().max(REGION), true)?);
    *current = (Arc::downgrade(&region), layout.size());
    Some((region.data, region))
}
