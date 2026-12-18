// SPDX-License-Identifier: Apache-2.0
//! The heap allocations a piece of code makes, counted, so a test can state what a steady decode
//! step costs (#1269): a test binary installs [`Counting`] as its global allocator with
//! [`install!`], which counts every allocation and reallocation on the thread making it, and
//! reads a count only through the function that macro defines beside it.
//!
//! A count is read off the allocator the binary installed, never off a counter nothing feeds:
//! [`Counting`] is made only by [`install!`], which makes it the binary's `#[global_allocator]` in
//! the same item, so a test that reads a count runs on the allocator that counts.
//!
//! What it cannot see: allocations another thread makes, and those a system library makes through
//! libmalloc directly (Objective-C objects, the Metal driver's), which never reach Rust's global
//! allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// This thread's allocations so far: `const`, with no destructor, so counting never allocates.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// The system allocator, counting each allocation and reallocation on the thread that makes it.
/// Made only by [`install!`], as the binary's global allocator.
pub struct Counting(());

impl Counting {
    /// The allocator [`install!`] installs. Not for any other caller: a `Counting` that is not
    /// the binary's global allocator counts nothing, and its counts would read zero.
    #[doc(hidden)]
    pub const fn installed_by_the_macro() -> Self {
        Self(())
    }

    /// `f`'s result, and the allocations it made on this thread.
    pub fn allocations<R>(&'static self, f: impl FnOnce() -> R) -> (R, u64) {
        let before = ALLOCATIONS.with(Cell::get);
        let r = f();
        (r, ALLOCATIONS.with(Cell::get) - before)
    }
}

fn count() {
    // A thread past its thread-locals' teardown has no count to add to.
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: every method is `System`'s, called with the caller's own arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller upholds `alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: the caller upholds `realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds `dealloc`'s contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Installs [`Counting`] as this binary's global allocator and defines `$name`, of visibility
/// `$vis`: `fn $name<R>(f: impl FnOnce() -> R) -> (R, u64)`, `f`'s result and the allocations it
/// made on this thread.
///
/// ```ignore
/// scratchy_alloc_count::install!(pub(crate) fn allocations);
/// let ((), n) = allocations(|| step());
/// ```
#[macro_export]
macro_rules! install {
    ($vis:vis fn $name:ident) => {
        #[global_allocator]
        static COUNTING: $crate::Counting = $crate::Counting::installed_by_the_macro();

        /// `f`'s result, and the allocations it made on this thread.
        $vis fn $name<R>(f: impl FnOnce() -> R) -> (R, u64) {
            COUNTING.allocations(f)
        }
    };
}
