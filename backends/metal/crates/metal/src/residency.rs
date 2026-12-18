// SPDX-License-Identifier: Apache-2.0
//
// Wrapper around `MTLResidencySet` (macOS 15+ / iOS 18+).
// Pins MTL allocations as resident across command buffers so Apple's
// lazy paging doesn't inject non-deterministic stale-page reads when
// the working set is large enough to push the implicit-residency
// tracker over its threshold.
//
// Mirrors `mlx/backend/metal/resident.{h,cpp}` from the MLX repo —
// same API shape (`new`, `insert`, `commit`),
// adapted to objc2. On older macOS the wrapper is a no-op (the
// objc2-metal `Device` and `CommandQueue` paths still work; just no
// pinning).

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{Message, class, msg_send, sel};
use objc2_metal::{MTL4CommandQueue, MTLBuffer, MTLCommandQueue, MTLDevice};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;

#[derive(Clone)]
pub struct MetalResidencySet {
    inner: Arc<Mutex<Inner>>,
}

struct Inner {
    /// `MTLResidencySet*` (or null on macOS < 15 / unsupported devices).
    set_ptr: *mut AnyObject,
    /// Whether `requestResidency` was issued at construction. When false
    /// (an *un-wired* set, see [`MetalResidencySet::new_unwired`]) the set
    /// never persistently pins its allocations — members are made resident
    /// only while a command buffer of a queue holding it runs ([`ResidentQueue`]). Teardown then skips
    /// the `endResidency` half of the pair (unbalanced `endResidency` is
    /// undefined when no request was ever made).
    requested: bool,
    /// Whether `endResidency` has already been issued (via [`MetalResidencySet::shutdown`]).
    /// Guards against ending the residency request twice (request was made once).
    ended: bool,
    /// Live [`Pinned`] count per member buffer (keyed by its address).
    pins: HashMap<usize, usize>,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Inner {
    /// Drop every allocation and end the residency request (an un-wired set,
    /// never `requestResidency`'d, has none to end). Idempotent.
    fn end(&mut self) {
        if self.set_ptr.is_null() || self.ended {
            return;
        }
        unsafe {
            let _: () = msg_send![self.set_ptr, removeAllAllocations];
            let _: () = msg_send![self.set_ptr, commit];
            if self.requested {
                let _: () = msg_send![self.set_ptr, endResidency];
            }
        }
        self.ended = true;
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // End residency BEFORE releasing the set, so the GPU driver reclaims
        // the wired pages deterministically. A bare `release` can leave the
        // residency request dangling if the set is retained anywhere (e.g.
        // still attached to a command queue), stranding wired GPU memory
        // after the process exits.
        self.end();
        if !self.set_ptr.is_null() {
            unsafe {
                let _: () = msg_send![self.set_ptr, release];
            }
        }
    }
}

impl MetalResidencySet {
    /// Build a **wired** residency set: after construction the set issues
    /// `requestResidency`, so every inserted allocation is pinned resident
    /// (non-pageable) until teardown. Correct for the transient working set
    /// (activation arenas, KV cache) that the GPU touches every forward and
    /// that must not be paged out mid-decode.
    pub fn new(device: &Device) -> Self {
        Self::build(device, true)
    }

    /// Build an **un-wired** residency set: the set is created and its
    /// allocations can be inserted/committed, but `requestResidency` is
    /// NOT issued. Members are therefore made resident only for the
    /// lifetime of a command buffer committed to a queue that holds the set
    /// ([`ResidentQueue`]) — resident *while a forward executes*, pageable
    /// between forwards. Correct for immutable, mmap-backed weights: MTL4
    /// still needs them declared (no implicit residency tracking), but
    /// pinning multi-GB of read-only weights permanently is what drives
    /// the machine into wired-memory pressure / OOM.
    pub fn new_unwired(device: &Device) -> Self {
        Self::build(device, false)
    }

    fn build(device: &Device, wire: bool) -> Self {
        let set_ptr = unsafe { try_create_residency_set(device) };
        if !set_ptr.is_null() && wire {
            unsafe {
                let _: () = msg_send![set_ptr, requestResidency];
            }
        }
        Self {
            inner: Arc::new(Mutex::new(Inner {
                set_ptr,
                requested: wire && !set_ptr.is_null(),
                ended: false,
                pins: HashMap::new(),
            })),
        }
    }

    /// Deterministically end the residency request and drop every pinned
    /// allocation. Call on graceful shutdown (SIGTERM/Ctrl-C → worker
    /// teardown) BEFORE dropping the device, so the GPU driver reclaims the
    /// system-wired pages immediately rather than leaving them for the
    /// kernel's process-teardown reclaim — which is intermittent when GPU
    /// work was in flight and orphans wired GPU memory (esp. on `kill -9`
    /// mid-decode, which can't reach this at all). Idempotent.
    pub fn shutdown(&self) {
        self.inner.lock().expect("residency set mutex").end();
    }

    pub fn is_active(&self) -> bool {
        let inner = self.inner.lock().expect("residency set mutex");
        !inner.set_ptr.is_null()
    }

    /// Hold `buffer` in this set until the returned [`Pinned`] drops. The only
    /// way into a set, so no member can outlive its owner. Commit the set
    /// before the command buffer that reads it is committed.
    pub fn pin<A: Message>(&self, buffer: Retained<A>) -> Pinned<A> {
        self.update(&*buffer, true);
        Pinned {
            buffer,
            set: self.clone(),
        }
    }

    /// Count one pin of `buffer` in or out; the set holds it while any are live.
    fn update<A: Message>(&self, buffer: &A, add: bool) {
        let mut inner = self.inner.lock().expect("residency set mutex");
        if inner.set_ptr.is_null() || inner.ended {
            return;
        }
        let buf_ptr: *mut AnyObject = buffer as *const A as *const AnyObject as *mut AnyObject;
        let pins = inner.pins.entry(buf_ptr as usize).or_default();
        *pins = if add { *pins + 1 } else { *pins - 1 };
        match (add, *pins) {
            (true, 1) => unsafe {
                let _: () = msg_send![inner.set_ptr, addAllocation: buf_ptr];
            },
            (false, 0) => {
                inner.pins.remove(&(buf_ptr as usize));
                unsafe {
                    let _: () = msg_send![inner.set_ptr, removeAllocation: buf_ptr];
                }
            }
            _ => {}
        }
    }

    /// Whether the set holds `buffer` (`containsAllocation:`): what a command buffer declaring the
    /// set has resident.
    #[cfg(test)]
    pub(crate) fn holds<A: Message>(&self, buffer: &A) -> bool {
        let inner = self.inner.lock().expect("residency set mutex");
        if inner.set_ptr.is_null() {
            return false;
        }
        let buf_ptr: *mut AnyObject = buffer as *const A as *const AnyObject as *mut AnyObject;
        let held: Bool = unsafe { msg_send![inner.set_ptr, containsAllocation: buf_ptr] };
        held.as_bool()
    }

    pub fn commit(&self) {
        let inner = self.inner.lock().expect("residency set mutex");
        if inner.set_ptr.is_null() {
            return;
        }
        unsafe {
            let _: () = msg_send![inner.set_ptr, commit];
        }
    }

    /// The set's `MTLResidencySet*`: null on a host without one.
    fn set_ptr(&self) -> *mut AnyObject {
        self.inner.lock().expect("residency set mutex").set_ptr
    }
}

/// An MTL4 command queue that keeps its residency sets resident while every command buffer
/// committed to it runs (`addResidencySet:`), declared once, when the queue is made. Residency is
/// never declared per command buffer: `useResidencySet:` on one grows the driver's table of its
/// sets on every commit, and a command buffer begun again forgets the sets it declared. A set
/// changes what it holds through its own [`MetalResidencySet::commit`], as before; the queue holds
/// each set it was given until it drops, then takes it back out (`removeResidencySet:`). A set
/// [`MetalResidencySet::shutdown`] ended (the worker's panic guard) holds nothing, so the queue
/// holding it until then keeps nothing resident.
pub struct ResidentQueue {
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    /// The distinct sets the queue holds, each once.
    sets: Vec<MetalResidencySet>,
}

// SAFETY: as for the pool that holds one: an MTL4 queue is made to be committed to from any thread
// (every commit here is under its owner's lock), and a set is a mutex.
unsafe impl Send for ResidentQueue {}
unsafe impl Sync for ResidentQueue {}

impl ResidentQueue {
    /// `queue`, holding each of `sets` resident for its command buffers.
    pub fn new(
        queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
        sets: &[&MetalResidencySet],
    ) -> Self {
        let mut resident = Self {
            queue,
            sets: Vec::with_capacity(sets.len()),
        };
        for set in sets {
            resident.declare(set);
        }
        resident
    }

    /// Hold `set` resident for the queue's command buffers too. A set it holds already — one
    /// object under two names, as a wired allocator's weights and working sets are — is held once.
    pub fn declare(&mut self, set: &MetalResidencySet) {
        let ptr = set.set_ptr();
        if ptr.is_null() || self.sets.iter().any(|held| held.set_ptr() == ptr) {
            return;
        }
        // SAFETY: `ptr` is a live `MTLResidencySet`, kept alive by the clone held below until the
        // queue gives it back.
        unsafe {
            let _: () = msg_send![&*self.queue, addResidencySet: ptr];
        }
        self.sets.push(set.clone());
    }
}

impl std::ops::Deref for ResidentQueue {
    type Target = ProtocolObject<dyn MTL4CommandQueue>;
    fn deref(&self) -> &Self::Target {
        &self.queue
    }
}

impl Drop for ResidentQueue {
    fn drop(&mut self) {
        for set in &self.sets {
            // SAFETY: a set `declare` added, alive through `self.sets`.
            unsafe {
                let _: () = msg_send![&*self.queue, removeResidencySet: set.set_ptr()];
            }
        }
    }
}

/// An allocation (a buffer unless named — a sparse buffer's backing heap is the
/// other) held in a [`MetalResidencySet`] for exactly as long as this value
/// lives: dropping it takes it back out (applied at the set's next commit).
/// MTL4 keeps resident only what a command buffer's sets hold, so memory the
/// GPU reaches by address must be owned through one of these by something that
/// outlives the command buffer.
#[must_use = "dropping a Pinned unpins its allocation"]
pub struct Pinned<A: Message = ProtocolObject<dyn MTLBuffer>> {
    buffer: Retained<A>,
    set: MetalResidencySet,
}

impl<A: Message> std::ops::Deref for Pinned<A> {
    type Target = Retained<A>;
    fn deref(&self) -> &Retained<A> {
        &self.buffer
    }
}

impl<A: Message> Drop for Pinned<A> {
    fn drop(&mut self) {
        self.set.update(&*self.buffer, false);
    }
}

/// Build a residency set on `device`. Returns null on macOS < 15 or
/// on any failure (device family check fails, descriptor alloc
/// fails, `newResidencySet:error:` returns nil).
unsafe fn try_create_residency_set(device: &Device) -> *mut AnyObject {
    let device_ptr: *mut AnyObject = Retained::as_ptr(device) as *const AnyObject as *mut AnyObject;

    // Probe for `newResidencySetWithDescriptor:error:` selector. The
    // selector exists on macOS 15+ runtimes; on older systems
    // `respondsToSelector:` returns NO and we bail out cleanly rather
    // than triggering an unrecognized-selector exception.
    let sel_check = sel!(newResidencySetWithDescriptor:error:);
    let responds: Bool = msg_send![device_ptr, respondsToSelector: sel_check];
    if !responds.as_bool() {
        return std::ptr::null_mut();
    }

    // Build a default `MTLResidencySetDescriptor` (no label, no
    // initialCapacity hints). MLX uses the same path.
    let desc_class = class!(MTLResidencySetDescriptor);
    let desc: *mut AnyObject = msg_send![desc_class, alloc];
    let desc: *mut AnyObject = msg_send![desc, init];
    if desc.is_null() {
        return std::ptr::null_mut();
    }
    let _: *mut AnyObject = msg_send![desc, autorelease];

    let mut error: *mut AnyObject = std::ptr::null_mut();
    let set: *mut AnyObject = msg_send![
        device_ptr,
        newResidencySetWithDescriptor: desc,
        error: &mut error
    ];
    if set.is_null() {
        return std::ptr::null_mut();
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLResourceOptions;

    #[test]
    fn construction_does_not_panic() {
        let Some(device_info) = crate::detect_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let set = MetalResidencySet::new(&device_info.device);
        let _ = set.is_active();
        set.commit();
    }

    #[test]
    fn dropping_a_pin_takes_the_buffer_out_of_the_set() {
        let Some(device_info) = crate::detect_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();
        let set = MetalResidencySet::new(&device);
        if !set.is_active() {
            eprintln!("skipping: no MTLResidencySet on this OS");
            return;
        }
        let members = || -> usize {
            let inner = set.inner.lock().expect("residency set mutex");
            unsafe { msg_send![inner.set_ptr, allocationCount] }
        };

        let buf = device
            .newBufferWithLength_options(1024, MTLResourceOptions::StorageModeShared)
            .expect("newBufferWithLength");
        let pinned = set.pin(buf.clone());
        let pinned_again = set.pin(buf);
        set.commit();
        assert_eq!(members(), 1);
        drop(pinned);
        set.commit();
        assert_eq!(members(), 1, "the other pin still holds it");
        drop(pinned_again);
        set.commit();
        assert_eq!(members(), 0);
    }

    /// A queue holds each distinct set once — a wired allocator's weights and working sets are one
    /// object — and gives them back when it drops; a set its owner's panic guard ended first
    /// (`shutdown`) is given back the same way.
    #[test]
    fn a_queue_holds_each_set_once_and_gives_them_back() {
        let Some(device_info) = crate::detect_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = device_info.device.clone();
        let Some(queue) = device.newMTL4CommandQueue() else {
            eprintln!("skipping: no MTL4 queue");
            return;
        };
        let (wired, unwired) = (
            MetalResidencySet::new(&device),
            MetalResidencySet::new_unwired(&device),
        );
        if !wired.is_active() {
            eprintln!("skipping: no MTLResidencySet on this OS");
            return;
        }
        let resident = ResidentQueue::new(queue.clone(), &[&wired, &wired]);
        assert_eq!(resident.sets.len(), 1, "one object, held once");
        drop(resident);
        let mut resident = ResidentQueue::new(queue, &[&wired]);
        resident.declare(&unwired);
        resident.declare(&wired);
        assert_eq!(resident.sets.len(), 2);
        wired.shutdown();
        drop(resident);
    }
}
