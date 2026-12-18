// SPDX-License-Identifier: Apache-2.0
//! The heap allocations a piece of code makes, counted, so a test can state what a steady decode
//! step costs (#1269). [`install!`] is this crate's one item: it expands, inside the binary that
//! names it and in a module of its own, a counter, a private allocator over
//! [`std::alloc::System`] that feeds it, that allocator as the binary's `#[global_allocator]`, and
//! the one function that reads the counter — the only name the module exports. Nothing else can
//! name the counter or the allocator, so a count is only ever read off the allocator that feeds
//! it: no test can hold a counter nothing feeds and read zero.
//!
//! The counter's scope is the macro's first word:
//! - `thread`: the allocations of the thread calling the count function — for a test binary whose
//!   tests run side by side on libtest's threads, each reading its own;
//! - `process`: every thread's, so a count includes the threads the counted code spawns (a scoped
//!   thread a step runs and joins) — for a binary that owns its process (`harness = false`), in
//!   which no other thread allocates while it counts.
//!
//! What it cannot see: allocations a system library makes through libmalloc directly
//! (Objective-C objects, the Metal driver's), which never reach Rust's global allocator.

/// Installs a counting allocator as this binary's global allocator and defines `$name`, of
/// visibility `$vis`: `fn $name<R>(f: impl FnOnce() -> R) -> (R, u64)`, `f`'s result and the
/// allocations and reallocations made while it ran — on the calling thread (`thread`), or on
/// every thread of the process (`process`).
///
/// ```ignore
/// scratchy_alloc_count::install!(thread pub(crate) fn allocations);
/// let ((), n) = allocations(|| step());
/// ```
#[macro_export]
macro_rules! install {
    (thread $vis:vis fn $name:ident) => {
        mod counting_allocator {
            ::std::thread_local! {
                /// This thread's allocations so far: `const`, with no destructor, so counting
                /// never allocates.
                static ALLOCATIONS: ::std::cell::Cell<u64> = const { ::std::cell::Cell::new(0) };
            }

            /// One more allocation, on this thread.
            fn count() {
                // A thread past its thread-locals' teardown has no count to add to.
                let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
            }

            /// `f`'s result, and the allocations it made on this thread.
            pub fn $name<R>(f: impl FnOnce() -> R) -> (R, u64) {
                let before = ALLOCATIONS.with(::std::cell::Cell::get);
                let r = f();
                (r, ALLOCATIONS.with(::std::cell::Cell::get) - before)
            }

            $crate::install!(@allocator count);
        }
        $vis use counting_allocator::$name;
    };
    (process $vis:vis fn $name:ident) => {
        mod counting_allocator {
            /// Every thread's allocations so far.
            static ALLOCATIONS: ::std::sync::atomic::AtomicU64 =
                ::std::sync::atomic::AtomicU64::new(0);

            /// One more allocation, on any thread.
            fn count() {
                ALLOCATIONS.fetch_add(1, ::std::sync::atomic::Ordering::Relaxed);
            }

            /// `f`'s result, and the allocations every thread made while it ran: a thread it
            /// spawned and joined made its own before `f` returned.
            pub fn $name<R>(f: impl FnOnce() -> R) -> (R, u64) {
                let before = ALLOCATIONS.load(::std::sync::atomic::Ordering::Acquire);
                let r = f();
                (r, ALLOCATIONS.load(::std::sync::atomic::Ordering::Acquire) - before)
            }

            $crate::install!(@allocator count);
        }
        $vis use counting_allocator::$name;
    };
    (@allocator $count:ident) => {
        /// The system allocator, counting each allocation and reallocation.
        struct Counting;

        // SAFETY: every method is `System`'s, called with the caller's own arguments.
        unsafe impl ::std::alloc::GlobalAlloc for Counting {
            unsafe fn alloc(&self, layout: ::std::alloc::Layout) -> *mut u8 {
                $count();
                // SAFETY: the caller upholds `alloc`'s contract.
                unsafe { ::std::alloc::GlobalAlloc::alloc(&::std::alloc::System, layout) }
            }

            unsafe fn alloc_zeroed(&self, layout: ::std::alloc::Layout) -> *mut u8 {
                $count();
                // SAFETY: the caller upholds `alloc_zeroed`'s contract.
                unsafe { ::std::alloc::GlobalAlloc::alloc_zeroed(&::std::alloc::System, layout) }
            }

            unsafe fn realloc(
                &self,
                ptr: *mut u8,
                layout: ::std::alloc::Layout,
                new_size: usize,
            ) -> *mut u8 {
                $count();
                // SAFETY: the caller upholds `realloc`'s contract.
                unsafe {
                    ::std::alloc::GlobalAlloc::realloc(&::std::alloc::System, ptr, layout, new_size)
                }
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: ::std::alloc::Layout) {
                // SAFETY: the caller upholds `dealloc`'s contract.
                unsafe { ::std::alloc::GlobalAlloc::dealloc(&::std::alloc::System, ptr, layout) }
            }
        }

        #[global_allocator]
        static COUNTING: Counting = Counting;
    };
}
