// SPDX-License-Identifier: Apache-2.0
//! Metal implementation of the [`DeviceAllocator`] trait.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Context, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::residency::Pinned;
use crate::tape::kernel_constants::{AffineCodes, AffineCodesTarget};
use scratchy_tensors::DeviceAllocator;

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;

const DEFAULT_CHUNK_BYTES: usize = 256 * 1024 * 1024;

struct MetalArena {
    buffer: Pinned,
    base: *mut u8,
    capacity: usize,
    used: usize,
}

unsafe impl Send for MetalArena {}
unsafe impl Sync for MetalArena {}

/// How a region's 4-bit code range is stored, past as written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoredCodes {
    /// XOR 0x88 ([`AffineCodes::Offset8`]).
    Offset8,
    /// XOR 0x88 and regrouped into planes of rows of `k` inputs ([`AffineCodes::Planes`]).
    Planes { k: u32 },
}

impl StoredCodes {
    /// What a command reading `codes` needs a range stored as (`None`: as written).
    fn of(codes: AffineCodes) -> Option<Self> {
        match codes {
            AffineCodes::AsWritten => None,
            AffineCodes::Offset8 => Some(Self::Offset8),
            AffineCodes::Planes { k } => Some(Self::Planes { k }),
        }
    }
}

/// A region's 4-bit code ranges not stored as written (aligned-buffer offset →
/// (length, how)) — the in-launch record of which ranges were already stored
/// in place, so a second bind reads them instead of re-storing.
type StoredRanges = std::collections::BTreeMap<usize, (usize, StoredCodes)>;
type Offset8Ranges = Arc<Mutex<StoredRanges>>;

/// Store `len` bytes of as-written codes at `ptr` the way `how` says, in place: XOR 0x88, and
/// for planes regroup them a 64-input chunk at a time (`affine_codes.h`) through a scratch of
/// `len` bytes.
///
/// # Safety
/// `ptr..ptr + len` must be writable and not concurrently accessed.
unsafe fn store_codes(ptr: *mut u8, len: usize, how: StoredCodes) {
    unsafe { xor_codes_0x88(ptr, len) };
    if let StoredCodes::Planes { k } = how {
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        let planes = codes_to_planes(bytes, k as usize);
        bytes.copy_from_slice(&planes);
    }
}

/// Rows of `k` inputs' 4-bit codes (`k / 2` bytes a row, as written) regrouped into planes:
/// chunk `c`'s 32 bytes of every row, row after row (`affine_codes.h`).
fn codes_to_planes(rows: &[u8], k: usize) -> Vec<u8> {
    use crate::tape::kernel_constants::AFFINE_PLANE_ROW_BYTES as P;
    let row = k / 2;
    assert!(
        k.is_multiple_of(64) && rows.len().is_multiple_of(row),
        "whole 64-input chunks"
    );
    let (n, chunks) = (rows.len() / row, k / 64);
    let mut out = vec![0u8; rows.len()];
    for r in 0..n {
        for c in 0..chunks {
            out[(c * n + r) * P..][..P].copy_from_slice(&rows[r * row + c * P..][..P]);
        }
    }
    out
}

/// XOR 0x88 into every byte of `len` bytes at `ptr`: stores MLX-affine
/// 4-bit codes as signed q - 8 (and back).
///
/// # Safety
/// `ptr..ptr + len` must be writable and not concurrently accessed.
unsafe fn xor_codes_0x88(ptr: *mut u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
    let (head, words, tail) = unsafe { bytes.align_to_mut::<u64>() };
    for b in head.iter_mut().chain(tail.iter_mut()) {
        *b ^= 0x88;
    }
    for w in words {
        *w ^= 0x8888_8888_8888_8888;
    }
}

/// The MLX-affine codes ranges a [`MetalAllocator`] has bound, keyed by
/// source address.
#[derive(Default)]
struct BoundAffineCodes {
    /// (length, how every reader reads it) — two readers can never disagree.
    reads: std::collections::BTreeMap<usize, (usize, AffineCodes)>,
    /// Ranges of a sidecar-served region its blob lacks offset-8: source
    /// address → the stored copy's address.
    copies: std::collections::HashMap<usize, usize>,
}

/// Why [`MetalAllocator::bind_affine_codes`] refused a codes range.
#[derive(Debug)]
pub enum AffineCodesBindError {
    /// The range lies in none of this allocator's buffers.
    NotAllocated { addr: usize },
    /// Two commands read one range differently.
    ReadersDisagree {
        addr: usize,
        first: AffineCodes,
        then: AffineCodes,
    },
    /// The range partially overlaps one bound before it.
    Overlap {
        addr: usize,
        len: usize,
        bound: usize,
        bound_len: usize,
    },
    /// A sidecar-served range is stored offset-8, but this command reads
    /// it as written.
    StoredOffset8 { addr: usize },
    /// Allocating the stored copy of a stale sidecar's range failed.
    Copy(anyhow::Error),
}

impl std::fmt::Display for AffineCodesBindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAllocated { addr } => write!(f, "affine codes {addr:#x} are in no arena"),
            Self::ReadersDisagree { addr, first, then } => {
                write!(
                    f,
                    "affine codes {addr:#x}: one command reads them {first:?}, another {then:?}"
                )
            }
            Self::Overlap {
                addr,
                len,
                bound,
                bound_len,
            } => {
                write!(
                    f,
                    "affine codes {addr:#x}+{len} overlap bound range {bound:#x}+{bound_len}"
                )
            }
            Self::StoredOffset8 { addr } => {
                write!(
                    f,
                    "affine codes {addr:#x} are stored offset-8 but read as written"
                )
            }
            Self::Copy(e) => write!(f, "storing a copy of affine codes: {e}"),
        }
    }
}

impl std::error::Error for AffineCodesBindError {}

/// Per-tensor record stored in the parent `MmapRegion`. Each tensor's
/// bytes live at `aligned_buffer.contents() + dst_offset` (the
/// `dst_offset` is 16-aligned by construction so kernel bindings
/// pass the strict alignment gate). `ready` is signalled by the
/// background loader thread that ran the `pread` for this tensor;
/// `alloc_and_copy_host` joins on it before handing the pointer out.
struct MmapTensor {
    /// Byte offset within the mmap (i.e. file) where the tensor
    /// starts. Used as the binary-search key when classifying an
    /// incoming `src` pointer.
    src_offset: usize,
    len: usize,
    /// 16-aligned offset within `aligned_buffer.contents()`.
    dst_offset: usize,
    ready: Arc<TensorReady>,
}

/// One-shot ready signal. Set by the background pread worker(s) for
/// the tensor; `take()` waits on it before returning the
/// destination pointer. Multiple chunks may share a single tensor's
/// `TensorReady` via `chunks_remaining`.
struct TensorReady {
    done: AtomicBool,
    chunks_remaining: AtomicUsize,
    waiter: Mutex<()>,
    cv: Condvar,
}

impl TensorReady {
    fn new(n_chunks: usize) -> Self {
        Self {
            done: AtomicBool::new(n_chunks == 0),
            chunks_remaining: AtomicUsize::new(n_chunks),
            waiter: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// Mark one chunk as done. The last chunk to complete flips
    /// `done` and notifies any waiters.
    fn signal_chunk(&self) {
        if self.chunks_remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.waiter.lock().expect("TensorReady waiter mutex");
            self.done.store(true, Ordering::Release);
            self.cv.notify_all();
        }
    }

    fn wait(&self) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let mut g = self.waiter.lock().expect("TensorReady waiter mutex");
        while !self.done.load(Ordering::Acquire) {
            g = self.cv.wait(g).expect("TensorReady cv");
        }
    }
}

struct MmapRegion {
    /// Original mmap base pointer + length. The mmap is kept alive
    /// for **pointer identity only** — callers compute
    /// `src = mmap.as_ptr() + data_offset` from the safetensors
    /// header parse and we look up which `MmapTensor` corresponds
    /// to that address. Tensor *data* pages of the mmap are never
    /// touched after construction; the bytes live in
    /// `aligned_buffer` after a background `pread` from the file.
    base: *const u8,
    len: usize,
    /// **Pre-aligned destination buffer.** One `MTLBuffer`
    /// (storageModeShared) sized to fit every tensor in the shard
    /// laid out at 16-aligned offsets. The CPU-mappable
    /// `.contents()` pointer is what the loader threads `pread`
    /// into. All `alloc_and_copy_host{,_aligned}` zero-copy returns
    /// and `buffer_for` lookups resolve into this buffer.
    aligned_buffer: Pinned,
    aligned_base: *mut u8,
    aligned_capacity: usize,
    /// Per-tensor records, sorted by `src_offset` for binary-search
    /// lookup from the `src` pointer the caller passes to
    /// `alloc_and_copy_host`.
    tensors: Vec<MmapTensor>,
    _mmap: Arc<memmap2::Mmap>,
    /// Code ranges stored past as written in `aligned_buffer` (offset-8, or planes).
    offset8: Offset8Ranges,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

#[derive(Clone, Copy)]
enum MmapClassify {
    /// Source `src` lies within a registered mmap and its shifted
    /// offset (`mmap_offset + region.shift`) is `min_align`-aligned.
    /// `aligned_ptr` is the address inside the per-region pre-aligned
    /// destination buffer where the bulk-copied bytes live — i.e.
    /// what `alloc_and_copy_host{,_aligned}` returns to the caller.
    Aligned { aligned_ptr: *mut u8 },
    /// Source `src` is in a registered mmap but the shifted offset
    /// isn't `min_align`-aligned — falls through to the arena memcpy
    /// path.
    Unaligned,
    /// Source `src` is outside every registered mmap (e.g. the bytes
    /// were heap-allocated by `maybe_cast_cpu` after a CPU cast).
    Outside,
}

pub type ArenaHook = Arc<dyn Fn(&Buffer) + Send + Sync>;

pub struct MetalAllocator {
    device: Device,
    /// Scratch / activation arenas — the mutable per-forward working set.
    /// Inserted into the wired `residency` set.
    arenas: Arc<Mutex<Vec<MetalArena>>>,
    /// Weight-memcpy arenas: the fraction of weights that miss the zero-copy
    /// mmap path (unaligned / outside a registered mmap) and get copied by
    /// `alloc_and_copy_host`. Immutable once written, so — like the big
    /// mmap/copy weight buffers — inserted into `weights_residency` and left
    /// pageable by default. Kept in a separate pool from `arenas` because a
    /// shared arena buffer holds interleaved scratch + weight bytes and can't
    /// be un-wired per-allocation.
    weight_arenas: Arc<Mutex<Vec<MetalArena>>>,
    chunk_bytes: usize,
    on_new_arena: Arc<Mutex<Option<ArenaHook>>>,
    /// Wired set: activation arenas + KV cache. `requestResidency`'d, so
    /// the transient working set stays pinned across command buffers.
    residency: crate::residency::MetalResidencySet,
    /// Weights set. By default ([`WeightResidency::Unwired`]) a distinct
    /// *un-wired* set: weights are declared to each command buffer (MTL4
    /// requires it) but never `requestResidency`'d, so the OS can page the
    /// immutable, mmap-backed weight pages under memory pressure instead of
    /// OOMing. Under [`WeightResidency::Wired`] it is instead a CLONE of
    /// `residency` (weights pinned alongside the working set — legacy).
    weights_residency: crate::residency::MetalResidencySet,
    mmaps: Arc<Mutex<Vec<MmapRegion>>>,
    /// Every MLX-affine codes range bound so far; see
    /// [`Self::bind_affine_codes`].
    affine_codes: Arc<Mutex<BoundAffineCodes>>,
    /// Diagnostic counters for `alloc_and_copy_host` routing. Bumped
    /// once per call so the worker can print a one-shot "zero-copy
    /// vs memcpy" breakdown after `try_load` completes. Atomics are
    /// `Relaxed` — these aren't synchronization, just stats.
    load_stats: Arc<LoadStats>,
    /// The sparse stores the KV pool's growth maps as its blocks are reached (the int8).
    pub sparse_kv: Arc<Mutex<crate::sparse_kv::SparseRegistry>>,
}

/// Histogram of tensor-offset trailing-zero counts. Index `i` counts
/// tensors whose offset within their mmap has exactly `i` trailing
/// zero bits (i.e. is aligned to `2^i` but not `2^(i+1)`). Capped at
/// 16; anything ≥ 16 lands in bucket 16. Wired through `LoadStats`.
pub const ALIGNMENT_HISTOGRAM_BUCKETS: usize = 17;

#[derive(Default)]
pub struct LoadStats {
    /// `alloc_and_copy_host` call returned an mmap-aliased pointer
    /// (no copy, ≤ a few hundred ns).
    pub zero_copy_calls: AtomicU64,
    pub zero_copy_bytes: AtomicU64,
    /// Subset of `zero_copy_calls` that only succeeded because the
    /// caller passed `min_align < MIN_BIND_ALIGN` via
    /// `alloc_and_copy_host_aligned` (e.g. F16 scales/biases at
    /// `mod 4 == 2` taking the 2-byte-aligned fast path). Bumps
    /// only when the offset would have FAILED the strict 16-byte
    /// gate but PASSED the relaxed gate — pure visibility into how
    /// much the dtype-aware relaxation actually saves.
    pub zero_copy_relaxed_calls: AtomicU64,
    pub zero_copy_relaxed_bytes: AtomicU64,
    /// `alloc_and_copy_host` call fell through to arena memcpy
    /// (~5 GB/s on Apple Silicon). High-volume miss here is the
    /// startup-time bottleneck.
    pub memcpy_calls: AtomicU64,
    pub memcpy_bytes: AtomicU64,
    /// Per-prefix breakdown: keyed by a coarse category derived
    /// from the byte count (so we can tell scales/biases apart
    /// from packed weight blobs without threading prefix strings
    /// down to the allocator).
    pub memcpy_small_calls: AtomicU64, // < 1 MiB
    pub memcpy_med_calls: AtomicU64,   // 1 MiB ≤ ... < 16 MiB
    pub memcpy_large_calls: AtomicU64, // ≥ 16 MiB
    /// Why zero-copy failed: source pointer wasn't in any
    /// registered mmap region (e.g. tensor was already heap-copied
    /// upstream, or mmap was never registered).
    pub memcpy_outside_mmap: AtomicU64,
    /// Why zero-copy failed: pointer was inside a registered mmap,
    /// but the offset wasn't 16-byte aligned. This is the
    /// safetensors-data-section-base alignment problem.
    pub memcpy_unaligned: AtomicU64,
    /// Histogram of observed offset trailing-zero counts (0..=16).
    pub alignment_hist: [AtomicU64; ALIGNMENT_HISTOGRAM_BUCKETS],
}

impl LoadStats {
    fn observe_offset_alignment(&self, tz: u32) {
        let idx = (tz as usize).min(ALIGNMENT_HISTOGRAM_BUCKETS - 1);
        self.alignment_hist[idx].fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl Send for MetalAllocator {}
unsafe impl Sync for MetalAllocator {}

impl Clone for MetalAllocator {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            arenas: Arc::clone(&self.arenas),
            weight_arenas: Arc::clone(&self.weight_arenas),
            chunk_bytes: self.chunk_bytes,
            on_new_arena: Arc::clone(&self.on_new_arena),
            residency: self.residency.clone(),
            weights_residency: self.weights_residency.clone(),
            mmaps: Arc::clone(&self.mmaps),
            affine_codes: Arc::clone(&self.affine_codes),
            load_stats: Arc::clone(&self.load_stats),
            sparse_kv: Arc::clone(&self.sparse_kv),
        }
    }
}

/// Whether weight buffers are permanently wired or only declared resident
/// per command buffer.
///
/// [`WeightResidency::Unwired`] is the default: weights are immutable and
/// mmap-backed, so pinning multi-GB of them for the whole process lifetime
/// (`requestResidency`) is what drives Apple-Silicon wired-memory pressure
/// and the OOM / beachball on large models. Un-wired weights are still
/// declared to every command buffer via `useResidencySet:` — resident while
/// a forward executes, pageable between forwards — which satisfies MTL4's
/// explicit-residency requirement without pinning them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightResidency {
    /// Weights declared per-command-buffer but never `requestResidency`-
    /// pinned → reclaimable under memory pressure. The default.
    #[default]
    Unwired,
    /// Weights pinned alongside the working set (the historical behavior).
    /// Escape hatch for regression isolation / debugging.
    Wired,
}

/// Build the weights residency set for a device. [`WeightResidency::Unwired`]
/// yields a distinct set that is never `requestResidency`'d; [`Wired`] clones
/// the working-set residency so weights are pinned alongside it.
///
/// [`Wired`]: WeightResidency::Wired
fn make_weights_residency(
    device: &Device,
    wired: &crate::residency::MetalResidencySet,
    mode: WeightResidency,
) -> crate::residency::MetalResidencySet {
    match mode {
        WeightResidency::Unwired => crate::residency::MetalResidencySet::new_unwired(device),
        WeightResidency::Wired => wired.clone(),
    }
}

impl MetalAllocator {
    pub fn new(device: Device) -> Self {
        Self::build(device, DEFAULT_CHUNK_BYTES, WeightResidency::default())
    }

    pub fn with_chunk_bytes(device: Device, chunk_bytes: usize) -> Self {
        Self::build(device, chunk_bytes, WeightResidency::default())
    }

    /// Construct with an explicit weight-residency mode. Prefer [`Self::new`]
    /// (defaults to [`WeightResidency::Unwired`]); use this only to force
    /// [`WeightResidency::Wired`] for regression isolation.
    pub fn with_weight_residency(device: Device, mode: WeightResidency) -> Self {
        Self::build(device, DEFAULT_CHUNK_BYTES, mode)
    }

    fn build(device: Device, chunk_bytes: usize, weight_mode: WeightResidency) -> Self {
        let residency = crate::residency::MetalResidencySet::new(&device);
        let weights_residency = make_weights_residency(&device, &residency, weight_mode);
        Self {
            device,
            arenas: Arc::new(Mutex::new(Vec::new())),
            weight_arenas: Arc::new(Mutex::new(Vec::new())),
            chunk_bytes,
            on_new_arena: Arc::new(Mutex::new(None)),
            residency,
            weights_residency,
            mmaps: Arc::new(Mutex::new(Vec::new())),
            affine_codes: Arc::default(),
            load_stats: Arc::new(LoadStats::default()),
            sparse_kv: Arc::default(),
        }
    }

    /// Snapshot the load-time routing counters. Caller is expected
    /// to log them once (after `try_load` completes) — the atomics
    /// are not reset.
    pub fn load_stats(&self) -> &LoadStats {
        &self.load_stats
    }

    pub fn residency(&self) -> &crate::residency::MetalResidencySet {
        &self.residency
    }

    /// The residency set covering weight buffers. A distinct un-wired set
    /// by default ([`WeightResidency::Unwired`]); equal to [`Self::residency`]
    /// under [`WeightResidency::Wired`]. Command buffers must declare this
    /// set (via `useResidencySet:`) in addition to [`Self::residency`] so
    /// weights are resident while a forward executes.
    pub fn weights_residency(&self) -> &crate::residency::MetalResidencySet {
        &self.weights_residency
    }

    /// Make each mapped weights region (a shard's buffer) resident: one command buffer a region,
    /// each on a queue and thread of its own ([`crate::mtl4_dispatch::make_resident`]), all at
    /// once; returns once the GPU has run them all. In parallel the driver makes gemma-4-26b's
    /// three shards resident in ~90 ms, where one command buffer for the whole weights set takes
    /// ~150 ms on a base M5. But command buffers submitted meanwhile wait for them (the KV pool's
    /// first chunk delayed engine init 50 ms), so this is for when all that is left to run is a
    /// forward that needs the weights anyway.
    pub fn make_regions_resident(&self) {
        struct Region(Buffer);
        // SAFETY: a Metal buffer is safe to use from any thread.
        unsafe impl Send for Region {}
        impl Region {
            // Taken by a method so a closure captures the whole (sendable) region, not its field.
            fn into_buffer(self) -> Buffer {
                self.0
            }
        }
        let regions: Vec<Region> = (self.mmaps.lock().expect("MetalAllocator mmaps Mutex"))
            .iter()
            .map(|r| Region((*r.aligned_buffer).clone()))
            .collect();
        std::thread::scope(|s| {
            for region in regions {
                s.spawn(move || {
                    let set = crate::residency::MetalResidencySet::new_unwired(&self.device);
                    let _region = set.pin(region.into_buffer());
                    set.commit();
                    crate::mtl4_dispatch::make_resident(&self.device, &set);
                });
            }
        });
    }

    /// Allocation breakdown for budget diagnostics: (mmap regions
    /// total bytes, arena capacity bytes, arena used bytes).
    pub fn allocation_breakdown(&self) -> (usize, usize, usize) {
        let regions: usize = self
            .mmaps
            .lock()
            .expect("MetalAllocator mmaps Mutex")
            .iter()
            .map(|r| r.aligned_capacity)
            .sum();
        // Both scratch and weight-memcpy arenas count toward the arena
        // budget, but they are NOT the same thing and a caller that
        // prints their sum invites the reading that weights were
        // copied when the copy was scratch. `weight_arena_bytes`
        // below splits them for exactly that reason.
        let (cap, used) = {
            let mut cap = 0usize;
            let mut used = 0usize;
            for pool in [&self.arenas, &self.weight_arenas] {
                let arenas = pool.lock().expect("MetalAllocator arenas Mutex");
                cap += arenas.iter().map(|a| a.capacity).sum::<usize>();
                used += arenas.iter().map(|a| a.used).sum::<usize>();
            }
            (cap, used)
        };
        (regions, cap, used)
    }

    /// `(scratch_cap, scratch_used, weight_cap, weight_used)` — the
    /// two arena pools SEPARATELY.
    ///
    /// [`Self::allocation_breakdown`] sums them, which reads as "the
    /// loader copied this much" when most of it can be the activation
    /// arena. On mixtral the summed figure said 23.63 GiB used while
    /// the loader's own routing counters said it memcpy'd 10 MiB; the
    /// number was not wrong, the LABEL was.
    pub fn arena_breakdown_by_pool(&self) -> (usize, usize, usize, usize) {
        let sum = |pool: &Arc<Mutex<Vec<MetalArena>>>| {
            let arenas = pool.lock().expect("MetalAllocator arenas Mutex");
            (
                arenas.iter().map(|a| a.capacity).sum::<usize>(),
                arenas.iter().map(|a| a.used).sum::<usize>(),
            )
        };
        let (sc, su) = sum(&self.arenas);
        let (wc, wu) = sum(&self.weight_arenas);
        (sc, su, wc, wu)
    }

    pub fn set_arena_hook(&self, hook: ArenaHook) {
        for pool in [&self.arenas, &self.weight_arenas] {
            let arenas = pool.lock().expect("MetalAllocator arenas Mutex");
            for arena in arenas.iter() {
                (hook)(&arena.buffer);
            }
        }
        *self.on_new_arena.lock().expect("arena hook mutex") = Some(hook);
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn buffer_for(&self, ptr: *const u8) -> Option<(Buffer, u64)> {
        let p = ptr as usize;
        {
            let mmaps = self.mmaps.lock().expect("MetalAllocator mmaps Mutex");
            for region in mmaps.iter() {
                // Zero-copy returns from `alloc_and_copy_host_aligned`
                // point into the per-region pre-aligned MTLBuffer that
                // covers the packed-aligned tensor layout, valid range
                // `[aligned_base, aligned_base + aligned_capacity)`.
                let a_start = region.aligned_base as usize;
                let a_end = a_start + region.aligned_capacity;
                if p >= a_start && p < a_end {
                    return Some((region.aligned_buffer.clone(), (p - a_start) as u64));
                }
            }
        }
        // A returned pointer lives in either the scratch arenas (alloc_uninit)
        // or the weight-memcpy arenas (alloc_and_copy_host) — search both.
        for pool in [&self.arenas, &self.weight_arenas] {
            let arenas = pool.lock().expect("MetalAllocator arenas Mutex");
            for arena in arenas.iter() {
                let start = arena.base as usize;
                let end = start + arena.used;
                if p >= start && p < end {
                    return Some((arena.buffer.clone(), (p - start) as u64));
                }
            }
        }
        None
    }

    /// How this device's kernels read MLX-affine codes.
    fn affine_codes_target(&self) -> AffineCodesTarget {
        AffineCodesTarget::of(Some(&crate::device::profile_for_device(&self.device)))
    }

    /// How this device's kernels read `bits`-bit MLX-affine codes: what a command binding them
    /// by [`Self::bind_affine_codes`] reads them as.
    pub fn affine_codes(&self, bits: crate::tape::ids::AffineBits) -> AffineCodes {
        self.affine_codes_target().for_bits(bits.get())
    }

    /// The buffer binding for the MLX-affine codes `ptr..ptr + len`,
    /// stored the way the reading command's kernel reads them (`codes`,
    /// from its constants). On `Offset8` they are stored XOR 0x88 — signed
    /// q - 8 — once, in place: in a copied region (whose sidecar writer
    /// persists them that way and lists the range) or a weight arena. A
    /// region served from a sidecar that already stores the range binds it
    /// as is; one whose sidecar lacks it binds a stored copy and drops the
    /// sidecar, so the next launch rebuilds it.
    ///
    pub fn bind_affine_codes(
        &self,
        ptr: *const u8,
        len: usize,
        codes: AffineCodes,
    ) -> std::result::Result<(Buffer, u64), AffineCodesBindError> {
        let p = ptr as usize;
        let mut bound = self.affine_codes.lock().expect("affine codes Mutex");
        let prev = bound
            .reads
            .range(..p + len.max(1))
            .next_back()
            .map(|(&a, &r)| (a, r));
        let first = match prev {
            Some((a, (l, first))) if a == p && l == len => {
                if first != codes {
                    return Err(AffineCodesBindError::ReadersDisagree {
                        addr: p,
                        first,
                        then: codes,
                    });
                }
                false
            }
            Some((a, (l, _))) if a + l > p => {
                return Err(AffineCodesBindError::Overlap {
                    addr: p,
                    len,
                    bound: a,
                    bound_len: l,
                });
            }
            _ => {
                bound.reads.insert(p, (len, codes));
                true
            }
        };
        if let Some(&copy) = bound.copies.get(&p) {
            return self
                .buffer_for(copy as *const u8)
                .ok_or(AffineCodesBindError::NotAllocated { addr: copy });
        }
        // In a region: bind in place, storing on first bind. Every write
        // goes through the allocator's own mapping of the range, never
        // the caller's pointer.
        let in_region = {
            let mmaps = self.mmaps.lock().expect("MetalAllocator mmaps Mutex");
            mmaps.iter().find_map(|r| {
                let off = p
                    .checked_sub(r.aligned_base as usize)
                    .filter(|&o| o + len <= r.aligned_capacity)?;
                let mut stored = r.offset8.lock().expect("offset8 ranges Mutex");
                let has = stored
                    .get(&off)
                    .filter(|(l, _)| *l == len)
                    .map(|&(_, how)| how);
                // SAFETY: `off + len` is within the region's aligned mapping.
                let at = unsafe { r.aligned_base.add(off) };
                Some(match (StoredCodes::of(codes), has) {
                    (None, Some(_)) => Err(None),
                    (None, None) => Ok((r.aligned_buffer.clone(), off as u64)),
                    (Some(want), Some(how)) if want == how => {
                        Ok((r.aligned_buffer.clone(), off as u64))
                    }
                    (Some(want), None) => {
                        // SAFETY: inside the region's writable aligned buffer;
                        // no command has run.
                        unsafe { store_codes(at, len, want) };
                        stored.insert(off, (len, want));
                        Ok((r.aligned_buffer.clone(), off as u64))
                    }
                    // A range stored otherwise than this launch reads it: copy
                    // the tensor's source bytes and store the codes on the
                    // copy. A copied region's range has none to copy from.
                    (Some(want), Some(_)) => {
                        let src = (r.tensors.iter())
                            .find(|t| t.dst_offset == off && t.len == len)
                            .map(|t| r.base.wrapping_add(t.src_offset));
                        match src {
                            Some(src) => Err(Some((want, src))),
                            None => Err(None),
                        }
                    }
                })
            })
        };
        match in_region {
            Some(Ok(binding)) => Ok(binding),
            Some(Err(None)) => Err(AffineCodesBindError::StoredOffset8 { addr: p }),
            Some(Err(Some((want, src)))) => {
                let copy = self
                    .alloc_uninit_weights(len)
                    .map_err(AffineCodesBindError::Copy)?;
                // SAFETY: `src..src + len` is the tensor's bytes in the region's source
                // mapping, which the region keeps alive; `copy` is a fresh `len`-byte weight
                // allocation.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, copy, len);
                    store_codes(copy, len, want);
                }
                bound.copies.insert(p, copy as usize);
                self.buffer_for(copy)
                    .ok_or(AffineCodesBindError::NotAllocated {
                        addr: copy as usize,
                    })
            }
            None => {
                let (buffer, off) = self
                    .buffer_for(ptr)
                    .ok_or(AffineCodesBindError::NotAllocated { addr: p })?;
                if let (true, Some(want)) = (first, StoredCodes::of(codes)) {
                    // SAFETY: the range lies in `buffer`'s shared contents
                    // (resolved above); no command has run.
                    unsafe {
                        let at = buffer.contents().as_ptr().cast::<u8>().add(off as usize);
                        store_codes(at, len, want);
                    }
                }
                Ok((buffer, off))
            }
        }
    }

    /// Parse a safetensors header (`[u64 header_size_le][JSON header]
    /// [data section]`) and return the list of tensors with their
    /// **file-relative** byte offsets and sizes. Returns `None` if
    /// the header doesn't parse — the caller treats that as an error
    /// for safetensors shards (the load path only feeds safetensors
    /// in).
    fn parse_safetensors_tensors(base: *const u8, len: usize) -> Option<Vec<(usize, usize)>> {
        if len < 8 {
            return None;
        }
        // SAFETY: `base` points to at least 8 mapped bytes.
        let header_size = unsafe { std::ptr::read_unaligned(base as *const u64).to_le() } as usize;
        if header_size == 0 || header_size > len.saturating_sub(8) {
            return None;
        }
        let header_bytes = unsafe { std::slice::from_raw_parts(base.wrapping_add(8), header_size) };
        let json: serde_json::Value = serde_json::from_slice(header_bytes).ok()?;
        let obj = json.as_object()?;
        let data_section_start = 8 + header_size;
        let mut tensors = Vec::with_capacity(obj.len());
        for (key, val) in obj {
            if key == "__metadata__" {
                continue;
            }
            let offs = val.get("data_offsets")?.as_array()?;
            let lo = offs.first()?.as_u64()? as usize;
            let hi = offs.get(1)?.as_u64()? as usize;
            if hi < lo {
                return None;
            }
            // Reject a tensor whose data extends past the mapped file: a
            // partial/interrupted download leaves a truncated shard whose
            // header still names the full (untruncated) offsets. Without
            // this, the copy loop reads past the mmap (SIGBUS) or bakes the
            // short blob into a "valid" — but corrupt — aligned cache.
            let abs_end = data_section_start.checked_add(hi)?;
            if abs_end > len {
                return None;
            }
            tensors.push((data_section_start + lo, hi - lo));
        }
        tensors.sort_by_key(|&(off, _)| off);
        Some(tensors)
    }

    /// Register a safetensors shard for zero-copy weight binding.
    ///
    /// Lays out every tensor at a 16-aligned `dst_offset` in a single
    /// shared-storage `MTLBuffer`, then dispatches `pread` tasks to
    /// the rayon global pool that read each tensor's bytes straight
    /// from disk into `buffer.contents() + dst_offset`. This function
    /// **returns before any tensor data has been read**: each
    /// per-tensor `TensorReady` is signalled by the background
    /// worker(s) once that tensor's bytes are in the destination
    /// buffer. `take()`-side callers join on the corresponding
    /// `TensorReady` before consuming the pointer.
    ///
    /// The mmap is retained only as a pointer-identity device: the
    /// caller's `CpuTensorRef` holds `mmap.as_ptr() + data_offset`
    /// values that we look up via the per-tensor `src_offset` table.
    /// **Tensor-data pages of the mmap are never faulted in** — the
    /// bytes come from `pread(fd, …)` straight into the destination.
    pub fn register_mmap(&self, path: &Path, mmap: Arc<memmap2::Mmap>) -> Result<()> {
        let base = mmap.as_ptr();
        let len = mmap.len();
        if len == 0 {
            return Ok(());
        }

        let tensors_src = Self::parse_safetensors_tensors(base, len).ok_or_else(|| {
            anyhow::anyhow!(
                "MetalAllocator::register_mmap: {} is not a complete safetensors shard \
                 (header failed to parse, or a tensor extends past the {len}-byte file — an \
                 interrupted or partial download leaves a truncated shard). Delete the file and \
                 re-download the model.",
                path.display()
            )
        })?;

        // Pack each tensor at the next 16-aligned offset.
        let mut packed: Vec<(usize, usize, usize)> = Vec::with_capacity(tensors_src.len());
        let mut running = 0usize;
        for &(src_off, sz) in &tensors_src {
            let dst_off = running.div_ceil(Self::MIN_BIND_ALIGN) * Self::MIN_BIND_ALIGN;
            packed.push((src_off, sz, dst_off));
            running = dst_off + sz;
        }
        let aligned_capacity = running
            .div_ceil(Self::MIN_BIND_ALIGN)
            .saturating_mul(Self::MIN_BIND_ALIGN)
            .max(Self::MIN_BIND_ALIGN);

        // ── Align at load, no persistent cache ────────────────────────
        //
        // The realign-copy is a pure function of (source file, packing
        // layout), and with the staged-`pread` copy it runs at disk speed
        // (measured on M5 Max: 8-12.5 GB/s per shard, shards in parallel —
        // a 14.3 GiB model's copies land in ~1.2 s, a 48 GiB model's in
        // ~7.4 s). A persisted sidecar of the aligned blob bought only
        // ~1.7-4 s per relaunch over this, at a second copy of every
        // model's weights on disk, a versioned layout to keep valid, and
        // a background writer whose drain blocked process exit — deleted
        // (measured side-by-side: no-cache launches beat the cache-build
        // launch on every model, and beat omlx's first-request load).
        self.register_mmap_copy_path(path, mmap, base, len, packed, aligned_capacity)
    }

    /// The one load path: allocate the aligned buffer, copy every tensor
    /// into it (staged `pread` — see the copy loop), register the region.
    fn register_mmap_copy_path(
        &self,
        path: &Path,
        mmap: Arc<memmap2::Mmap>,
        base: *const u8,
        len: usize,
        packed: Vec<(usize, usize, usize)>,
        aligned_capacity: usize,
    ) -> Result<()> {
        let dst_buffer = self
            .device
            .newBufferWithLength_options(aligned_capacity, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "MetalAllocator::register_mmap: newBufferWithLength({} bytes) returned nil",
                    aligned_capacity
                )
            })?;
        let aligned_base = dst_buffer.contents().as_ptr() as *mut u8;
        anyhow::ensure!(
            !aligned_base.is_null(),
            "MetalAllocator::register_mmap: destination buffer.contents() is null"
        );
        // Validate that the file exists / is openable. Each worker opens
        // its OWN fd for the `pread` loop below: the mmap is never
        // faulted, so the copy does not read through it at all — the
        // mapping exists only as the region-registry key base.
        std::fs::File::open(path)
            .with_context(|| format!("MetalAllocator::register_mmap: open {}", path.display()))?;

        // Wrap the aligned destination base as a Send/Sync usize for
        // closure capture. Each worker writes into a disjoint chunk
        // of the buffer; no two workers race on the same byte.
        let dst_base_usize = aligned_base as usize;

        // Chunk size targets ~16 MiB per copy so large tensors
        // parallelize across rayon workers and small tensors remain
        // a single dispatch.
        const READ_CHUNK: usize = 16 * 1024 * 1024;

        // Build per-tensor entries + a flat work-list of chunk copies.
        //
        // Staged `pread` into the StorageModeShared MTLBuffer: each worker
        // reads its chunk from the file into a private staging buffer, then
        // memcpys staging → MTLBuffer.
        //
        // Why not `pread` straight into the buffer: on macOS, `pread` into
        // the `contents()` of a large StorageModeShared MTLBuffer fails
        // with EFAULT — the kernel can't DMA into GPU-mapped pages.
        // Empirically this hits any shard above ~2 GiB; the standalone
        // `large_buffer_offset_probe_test` confirmed userspace memcpy into
        // the same buffer at 4.68 GiB offset DOES work. So the read lands
        // in normal heap pages first, and a plain memcpy crosses the last
        // hop (measured on M5 Max, 5 GiB shard: memcpy into the shared
        // buffer alone runs ~18 GB/s — the destination was never slow).
        //
        // Why not read through the mmap (the old design): every source page
        // is a cold file page, and faulting it through the mapping costs a
        // synchronous kernel round trip under the VM object lock — the old
        // loop measured ~0.55 GB/s per shard stream (3 parallel shards:
        // 13.6 GiB in 8.2 s ≈ 1.7 GB/s aggregate) while the same file read
        // with plain `read()` delivers 6.6 GB/s single-stream cold, and
        // this staged pread loop 11.75 GB/s (1 worker, warm cache) to
        // 19 GB/s (4 workers). `pread` keeps the NVMe queue deep without
        // touching the fault path at all.
        //
        // The mmap is never faulted by the copy — it stays a pure
        // region-registry key base, so the source's resident set is ZERO,
        // not the #411-era readahead window: the process never holds both
        // the checkpoint and the aligned buffer.
        //
        // Each worker holds its own fd: a shared fd's concurrent `pread`s
        // on macOS can interleave (verified by bisect against sync-chunked
        // in the original implementation of this loop).
        //
        // SAFETY: every chunk's dst is a disjoint range inside the freshly
        // allocated destination MTLBuffer (alive in this scope, moved into
        // MmapRegion below); the staging buffer is worker-private. No two
        // chunks overlap.
        let mut tensors: Vec<MmapTensor> = Vec::with_capacity(packed.len());
        // (src_off, dst_off, len, per-tensor ready handle)
        let mut chunk_jobs: Vec<(usize, usize, usize, Arc<TensorReady>)> = Vec::new();
        for (src_off, sz, dst_off) in packed {
            let n_chunks = if sz == 0 { 0 } else { sz.div_ceil(READ_CHUNK) };
            let ready = Arc::new(TensorReady::new(n_chunks));
            for chunk_idx in 0..n_chunks {
                let off_in_tensor = chunk_idx * READ_CHUNK;
                let chunk_sz = (sz - off_in_tensor).min(READ_CHUNK);
                chunk_jobs.push((
                    src_off + off_in_tensor,
                    dst_off + off_in_tensor,
                    chunk_sz,
                    Arc::clone(&ready),
                ));
            }
            tensors.push(MmapTensor {
                src_offset: src_off,
                len: sz,
                dst_offset: dst_off,
                ready,
            });
        }
        {
            // 4 workers: with the fault path gone, extra threads are pure
            // queue depth (measured 1w: 11.75 GB/s → 4w: 19 GB/s warm on a
            // 5 GiB shard; cold is NVMe-bound either way). Ascending
            // source offset keeps the reads sequential per pass (chunks
            // are disjoint: safetensors tensors never overlap).
            let n_workers = 4;
            chunk_jobs.sort_by_key(|j| j.0);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let jobs = &chunk_jobs;
            // One fd per worker, opened before the scope so an open failure
            // is a plain `?` (the path was validated above; this covers a
            // race with the file disappearing). First error wins; workers
            // stop on it. No consumer can be parked on a `TensorReady` for
            // this region: it is registered only after the copy completes,
            // so unsignaled chunks on the error path leak nothing.
            let mut fds: Vec<(std::fs::File, Vec<u8>)> = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let file = std::fs::File::open(path).with_context(|| {
                    format!("MetalAllocator::register_mmap: open {}", path.display())
                })?;
                fds.push((file, vec![0u8; READ_CHUNK]));
            }
            let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
            let t_copy = std::time::Instant::now();
            std::thread::scope(|scope| {
                for (file, staging) in &mut fds {
                    scope.spawn(|| {
                        use std::os::fd::AsRawFd;
                        let fd = file.as_raw_fd();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some((chunk_src, chunk_dst, chunk_sz, ready)) = jobs.get(i)
                            else {
                                break;
                            };
                            // `chunk_src` is an offset within the mmap of the
                            // WHOLE file, so it is the file offset directly.
                            let mut done = 0usize;
                            while done < *chunk_sz {
                                let got = unsafe {
                                    libc::pread(
                                        fd,
                                        staging.as_mut_ptr().add(done) as *mut libc::c_void,
                                        *chunk_sz - done,
                                        (chunk_src + done) as libc::off_t,
                                    )
                                };
                                if got <= 0 {
                                    let err = anyhow::anyhow!(
                                        "realign copy: pread {} at {} returned {got}",
                                        path.display(),
                                        chunk_src + done
                                    );
                                    let mut slot = failure.lock().expect("realign failure slot");
                                    if slot.is_none() {
                                        *slot = Some(err);
                                    }
                                    return;
                                }
                                done += got as usize;
                            }
                            // SAFETY: dst is a disjoint range inside the
                            // destination MTLBuffer; staging is
                            // worker-private and holds exactly `chunk_sz`
                            // bytes read from the file.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    staging.as_ptr(),
                                    (dst_base_usize + chunk_dst) as *mut u8,
                                    *chunk_sz,
                                );
                            }
                            ready.signal_chunk();
                        }
                    });
                }
            });
            if let Some(err) = failure.into_inner().expect("realign failure slot") {
                return Err(err);
            }
            let copied: usize = chunk_jobs.iter().map(|j| j.2).sum();
            tracing::info!(
                "realign-copy: {} ({:.2} GiB) in {:?} = {:.2} GB/s",
                path.display(),
                copied as f64 / (1 << 30) as f64,
                t_copy.elapsed(),
                copied as f64 / 1e9 / t_copy.elapsed().as_secs_f64(),
            );
        }

        // Weight buffer (aligned copy path). Weights set → pageable by
        // default (WeightResidency::Unwired). Commit so a distinct un-wired
        // set registers the add.
        let dst_buffer = self.weights_residency.pin(dst_buffer);
        self.weights_residency.commit();

        let offset8: Offset8Ranges = Arc::default();
        self.mmaps
            .lock()
            .expect("MetalAllocator mmaps Mutex")
            .push(MmapRegion {
                base,
                len,
                aligned_buffer: dst_buffer,
                aligned_base,
                aligned_capacity,
                tensors,
                _mmap: mmap,
                offset8: Arc::clone(&offset8),
            });
        Ok(())
    }

    /// Largest alignment the qmv / qmm_t / NAX kernels demand on a
    /// buffer offset bound via `setBuffer:offset:atIndex:`. The packed
    /// int4 weight binding is declared `device const uint32_t*`
    /// (`shaders/quantized_qmv.metal:829`, `quantized_qmm.metal:388`),
    /// which requires 4-byte aligned offsets — and Apple's M-series
    /// driver does NOT silently tolerate misalignment (see
    /// `tests/quantized_qmv_test.rs::affine_qmv_fast_b4_bf16_unaligned_packed_offset_1_byte_prefix`,
    /// which reproduces the live divergence by binding at offset
    /// %4 = 1 and gets `worst abs_err = 19.07` vs an allowed 0.39).
    /// 16 covers u32 + simdgroup_float4 + any future SIMD-wide types,
    /// and is cheap enough to gate the mmap-alias short-circuit on.
    const MIN_BIND_ALIGN: usize = 16;

    /// `Some(aligned_ptr)` if `src` matches the start of a tensor in
    /// a registered mmap. The returned pointer points into the
    /// per-region pre-aligned destination buffer at the tensor's
    /// 16-aligned `dst_offset`; blocks (per-tensor `Condvar`) until
    /// the background `pread` for that tensor has completed.
    ///
    /// `min_align` is honored for visibility only — `dst_offset` is
    /// always 16-aligned by construction, so any sane request passes
    /// (the diagnostic counters still observe whether the relaxation
    /// vs strict gate would have mattered).
    ///
    /// `None` if `src` is outside every registered mmap, or doesn't
    /// match a tensor head (e.g. a CPU-cast scratch buffer).
    fn aligned_mmap_offset(
        &self,
        src: *const u8,
        bytes: usize,
        min_align: usize,
    ) -> Option<*mut u8> {
        let p = src as usize;
        let end = p.saturating_add(bytes);
        let ready;
        let aligned_ptr;
        {
            let mmaps = self.mmaps.lock().expect("MetalAllocator mmaps Mutex");
            let region = mmaps
                .iter()
                .find(|r| p >= r.base as usize && end <= r.base as usize + r.len)?;
            let mmap_offset = p - region.base as usize;
            let tensor = match region
                .tensors
                .binary_search_by_key(&mmap_offset, |t| t.src_offset)
            {
                Ok(idx) => &region.tensors[idx],
                Err(_) => return None,
            };
            if tensor.len != bytes {
                return None;
            }
            if min_align != 0 && tensor.dst_offset % min_align != 0 {
                return None;
            }
            aligned_ptr = unsafe { region.aligned_base.add(tensor.dst_offset) };
            ready = Arc::clone(&tensor.ready);
        }
        ready.wait();
        Some(aligned_ptr)
    }

    /// As [`aligned_mmap_offset`] but also bumps the histogram /
    /// classification counters and returns `Unaligned` vs `Outside`
    /// distinctly for the diagnostic log.
    fn classify_mmap_offset(&self, src: *const u8, bytes: usize, min_align: usize) -> MmapClassify {
        let p = src as usize;
        let end = p.saturating_add(bytes);
        let ready;
        let aligned_ptr;
        {
            let mmaps = self.mmaps.lock().expect("MetalAllocator mmaps Mutex");
            let region = match mmaps
                .iter()
                .find(|r| p >= r.base as usize && end <= r.base as usize + r.len)
            {
                Some(r) => r,
                None => return MmapClassify::Outside,
            };
            let mmap_offset = p - region.base as usize;
            // Histogram still buckets by the raw intra-mmap offset:
            // it characterizes the safetensors file layout, not our
            // routing. With packed-aligned dst, every match becomes
            // `Aligned` regardless of the source's trailing zeros —
            // the histogram just documents that file-level fact.
            let tz = mmap_offset.trailing_zeros();
            self.load_stats.observe_offset_alignment(tz);
            let tensor = match region
                .tensors
                .binary_search_by_key(&mmap_offset, |t| t.src_offset)
            {
                Ok(idx) => &region.tensors[idx],
                Err(_) => return MmapClassify::Outside,
            };
            if tensor.len != bytes {
                return MmapClassify::Outside;
            }
            if min_align != 0 && tensor.dst_offset % min_align != 0 {
                return MmapClassify::Unaligned;
            }
            aligned_ptr = unsafe { region.aligned_base.add(tensor.dst_offset) };
            ready = Arc::clone(&tensor.ready);
        }
        ready.wait();
        MmapClassify::Aligned { aligned_ptr }
    }

    pub fn arena_count(&self) -> usize {
        self.arenas
            .lock()
            .expect("MetalAllocator arenas Mutex")
            .len()
            + self
                .weight_arenas
                .lock()
                .expect("MetalAllocator weight_arenas Mutex")
                .len()
    }

    pub fn used_bytes(&self) -> usize {
        let mut used = 0usize;
        for pool in [&self.arenas, &self.weight_arenas] {
            used += pool
                .lock()
                .expect("MetalAllocator arenas Mutex")
                .iter()
                .map(|a| a.used)
                .sum::<usize>();
        }
        used
    }

    fn push_arena_locked(
        device: &Device,
        arenas: &mut Vec<MetalArena>,
        chunk_bytes: usize,
        min_bytes: usize,
        hook: &Arc<Mutex<Option<ArenaHook>>>,
        residency: &crate::residency::MetalResidencySet,
    ) -> Result<usize> {
        let capacity = min_bytes.max(chunk_bytes);
        let buffer = device
            .newBufferWithLength_options(capacity, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "MetalAllocator: newBufferWithLength_options({} bytes) returned nil",
                    capacity
                )
            })?;
        let base = buffer.contents().as_ptr() as *mut u8;
        if base.is_null() {
            anyhow::bail!(
                "MetalAllocator: buffer contents() returned null pointer (capacity={})",
                capacity
            );
        }
        let buffer = residency.pin(buffer);
        if let Some(cb) = hook.lock().expect("arena hook mutex").as_ref() {
            (cb)(&buffer);
        }
        arenas.push(MetalArena {
            buffer,
            base,
            capacity,
            used: 0,
        });
        Ok(arenas.len() - 1)
    }

    /// Uninitialised space in the WEIGHT pool — the twin of
    /// [`Self::alloc_uninit`] for immutable model data.
    ///
    /// The two pools are not interchangeable. `arenas` joins the WIRED
    /// residency set (pinned across command buffers, which is what the
    /// per-forward working set needs); `weight_arenas` joins
    /// `weights_residency`, which under the default
    /// `WeightResidency::Unwired` is deliberately NOT wired so the OS
    /// can page immutable weight pages instead of OOMing the process.
    ///
    /// MoE expert stacking used `alloc_uninit`, so every MoE model put
    /// its experts in the wired pool AND counted them as activation
    /// arena — mixtral reported 23.62 GiB of "scratch" that was
    /// entirely experts.
    pub fn alloc_uninit_weights(&self, bytes: usize) -> Result<*mut u8> {
        // POOL changes, residency does NOT: experts join the weight
        // pool so the budget attributes them correctly, but stay in
        // the same residency set they were already in. Moving them to
        // `weights_residency` as well costs ~3% TTFT on
        // gemma-4-26b-a4b (181.5 -> 187.2 ms median, ITL unchanged),
        // measured before/after with three and two samples — a real
        // regression against PLAN's perf gate, and a separate
        // decision from fixing the accounting.
        self.alloc_uninit_in(&self.weight_arenas, &self.residency, bytes)
    }

    pub fn alloc_uninit(&self, bytes: usize) -> Result<*mut u8> {
        self.alloc_uninit_in(&self.arenas, &self.residency, bytes)
    }

    /// Shared body: identical bump-allocation, different pool and
    /// residency set. Written once so the two cannot drift in their
    /// alignment or arena-growth rules.
    fn alloc_uninit_in(
        &self,
        pool: &Arc<Mutex<Vec<MetalArena>>>,
        residency: &crate::residency::MetalResidencySet,
        bytes: usize,
    ) -> Result<*mut u8> {
        let mut arenas = pool.lock().expect("MetalAllocator arenas Mutex");
        if bytes == 0 {
            if arenas.is_empty() {
                Self::push_arena_locked(
                    &self.device,
                    &mut arenas,
                    self.chunk_bytes,
                    0,
                    &self.on_new_arena,
                    residency,
                )?;
            }
            return Ok(arenas[0].base);
        }
        // Pad `used` up to MIN_BIND_ALIGN so every subsequent
        // allocation lands at a properly-aligned offset. Without this,
        // a small tensor whose size isn't a multiple of 16 (e.g. an
        // F16 vector with an odd element count) would shift every
        // following allocation off-alignment, and an int4 U32 weight
        // bound there would hit the same unaligned-binding UB we
        // gate against on the mmap-alias path. Wastes at most 15
        // bytes per allocation; negligible against tensor sizes.
        let aligned_bytes = bytes.div_ceil(Self::MIN_BIND_ALIGN) * Self::MIN_BIND_ALIGN;
        let idx = if let Some(idx) = arenas
            .iter()
            .rposition(|a| a.capacity - a.used >= aligned_bytes)
        {
            idx
        } else {
            Self::push_arena_locked(
                &self.device,
                &mut arenas,
                self.chunk_bytes,
                aligned_bytes,
                &self.on_new_arena,
                residency,
            )?
        };
        let arena = &mut arenas[idx];
        let offset = arena.used;
        debug_assert_eq!(
            offset % Self::MIN_BIND_ALIGN,
            0,
            "arena.used is not {}-aligned on entry; previous alloc didn't pad",
            Self::MIN_BIND_ALIGN
        );
        let dst = unsafe { arena.base.add(offset) };
        arena.used = offset + aligned_bytes;
        Ok(dst)
    }
}

impl DeviceAllocator for MetalAllocator {
    type Stream = ();
    type Mem = crate::MetalMem;

    fn stream(&self) {}

    fn register_mmap(&self, path: &Path, mmap: Arc<memmap2::Mmap>) -> Result<()> {
        MetalAllocator::register_mmap(self, path, mmap)
    }
    // push_alloc / take_allocations / unrecord_alloc: trait defaults (no-op) —
    // metal arenas own their memory; nothing to track for ownership transfer.

    unsafe fn alloc_and_copy_host(&mut self, src_host: *const u8, bytes: usize) -> Result<*mut u8> {
        unsafe { self.alloc_and_copy_host_aligned(src_host, bytes, Self::MIN_BIND_ALIGN) }
    }

    /// Where the weight-memcpy fallback below copies to — the weight-arena pool in
    /// `weights_residency` — without the copy: unified memory, so the host's writes are the
    /// GPU's bytes.
    unsafe fn alloc_host_writable(&mut self, bytes: usize) -> Result<Option<*mut u8>> {
        self.alloc_uninit_in(&self.weight_arenas, &self.weights_residency, bytes)
            .map(Some)
    }

    unsafe fn alloc_and_copy_host_aligned(
        &mut self,
        src_host: *const u8,
        bytes: usize,
        min_align: usize,
    ) -> Result<*mut u8> {
        // Zero-copy fast path: the source already lives in a
        // registered safetensors mmap AND lands at a `min_align`-aligned
        // offset. `min_align` is clamped above by `MIN_BIND_ALIGN` since
        // any pointer we return is also reachable via the trait
        // `alloc_and_copy_host` (no dtype guarantee), and may be bound
        // to arbitrary kernels later. The clamp below keeps the
        // SIMD-wide-safe floor; per-dtype relaxation below 16 only
        // helps for offsets in `(MIN_BIND_ALIGN, dtype_size]`.
        //
        // For `mlx-community` 4bit safetensors the data section lands
        // at file-offset `mod 16 = 2`, so the 16-byte gate rejects
        // every tensor.
        // Relaxing to `min_align = 2` lets F16/BF16 scales/biases/
        // RMSNorm-gain tensors take this path — those kernel bindings
        // read scalar (`sl[0]`, `weight[i]`) and 2-byte alignment is
        // safe.
        let effective_min_align = min_align.clamp(1, Self::MIN_BIND_ALIGN);
        if bytes > 0 {
            match self.classify_mmap_offset(src_host, bytes, effective_min_align) {
                MmapClassify::Aligned { aligned_ptr } => {
                    self.load_stats
                        .zero_copy_calls
                        .fetch_add(1, Ordering::Relaxed);
                    self.load_stats
                        .zero_copy_bytes
                        .fetch_add(bytes as u64, Ordering::Relaxed);
                    // Visibility bookkeeping: did the relaxation
                    // actually do anything? Re-check at the strict
                    // 16-byte gate; if THAT would have failed, the
                    // relaxation is responsible for this zero-copy.
                    // After the register-time bulk-copy lands the
                    // shift, this counter should approach 0 (every
                    // canonical-layout tensor passes the strict gate
                    // already).
                    if effective_min_align < Self::MIN_BIND_ALIGN {
                        let strict =
                            self.aligned_mmap_offset(src_host, bytes, Self::MIN_BIND_ALIGN);
                        if strict.is_none() {
                            self.load_stats
                                .zero_copy_relaxed_calls
                                .fetch_add(1, Ordering::Relaxed);
                            self.load_stats
                                .zero_copy_relaxed_bytes
                                .fetch_add(bytes as u64, Ordering::Relaxed);
                        }
                    }
                    return Ok(aligned_ptr);
                }
                MmapClassify::Unaligned => {
                    self.load_stats
                        .memcpy_unaligned
                        .fetch_add(1, Ordering::Relaxed);
                }
                MmapClassify::Outside => {
                    self.load_stats
                        .memcpy_outside_mmap
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let aligned_bytes = if bytes == 0 {
            0
        } else {
            bytes.div_ceil(Self::MIN_BIND_ALIGN) * Self::MIN_BIND_ALIGN
        };
        // Weight-memcpy fallback: immutable weight bytes → the weight-arena
        // pool, inserted into `weights_residency` (pageable by default),
        // NOT the wired scratch `arenas`.
        let mut arenas = self
            .weight_arenas
            .lock()
            .expect("MetalAllocator weight_arenas Mutex");
        if bytes == 0 {
            if arenas.is_empty() {
                Self::push_arena_locked(
                    &self.device,
                    &mut arenas,
                    self.chunk_bytes,
                    0,
                    &self.on_new_arena,
                    &self.weights_residency,
                )?;
            }
            return Ok(arenas[0].base);
        }

        let idx = if let Some(idx) = arenas
            .iter()
            .rposition(|a| a.capacity - a.used >= aligned_bytes)
        {
            idx
        } else {
            Self::push_arena_locked(
                &self.device,
                &mut arenas,
                self.chunk_bytes,
                aligned_bytes,
                &self.on_new_arena,
                &self.weights_residency,
            )?
        };
        let arena = &mut arenas[idx];
        let offset = arena.used;
        debug_assert_eq!(
            offset % Self::MIN_BIND_ALIGN,
            0,
            "arena.used is not {}-aligned on entry",
            Self::MIN_BIND_ALIGN
        );
        let dst = unsafe { arena.base.add(offset) };
        unsafe { std::ptr::copy_nonoverlapping(src_host, dst, bytes) };
        arena.used = offset + aligned_bytes;
        self.load_stats.memcpy_calls.fetch_add(1, Ordering::Relaxed);
        self.load_stats
            .memcpy_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        let bucket = if bytes < 1 << 20 {
            &self.load_stats.memcpy_small_calls
        } else if bytes < 16 << 20 {
            &self.load_stats.memcpy_med_calls
        } else {
            &self.load_stats.memcpy_large_calls
        };
        bucket.fetch_add(1, Ordering::Relaxed);
        Ok(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

    fn try_device() -> Option<Device> {
        MTLCreateSystemDefaultDevice()
    }

    #[test]
    fn parse_safetensors_rejects_truncated_shard() {
        // Minimal safetensors: [u64 header_len][json][data]. One tensor
        // "w" of `data_len` bytes at data_offsets [0, data_len].
        let data_len = 32usize;
        let header = format!(
            "{{\"w\":{{\"dtype\":\"F16\",\"shape\":[16],\"data_offsets\":[0,{data_len}]}}}}"
        );
        let hb = header.as_bytes();
        let mut buf = Vec::new();
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(hb);
        let data_section_start = buf.len();
        buf.extend_from_slice(&vec![0u8; data_len]);

        // Full, well-formed buffer parses to one tensor at the right offset.
        let got = MetalAllocator::parse_safetensors_tensors(buf.as_ptr(), buf.len())
            .expect("well-formed shard parses");
        assert_eq!(got, vec![(data_section_start, data_len)]);

        // Truncated: the header still names the full 32-byte tensor, but
        // the file is 1 byte short — exactly what an interrupted download
        // mmaps. Must reject rather than hand back an out-of-bounds range
        // (which the copy loop would SIGBUS on, or bake into a corrupt
        // aligned cache).
        assert!(
            MetalAllocator::parse_safetensors_tensors(buf.as_ptr(), buf.len() - 1).is_none(),
            "a tensor extending past the mapped file must be rejected"
        );
    }

    #[test]
    fn weight_residency_modes_construct() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        // Default is un-wired weights.
        assert_eq!(WeightResidency::default(), WeightResidency::Unwired);
        // Both modes construct and expose a weights residency set whose
        // active-ness matches the (always-wired) working-set residency.
        for mode in [WeightResidency::Unwired, WeightResidency::Wired] {
            let alloc = MetalAllocator::with_weight_residency(device.clone(), mode);
            assert_eq!(
                alloc.weights_residency().is_active(),
                alloc.residency().is_active(),
                "weights set activeness should track the working-set residency ({mode:?})"
            );
        }
    }

    #[test]
    fn alloc_returns_pointer_into_arena() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::new(device);
        let src = b"hello, metal";
        let ptr = unsafe {
            alloc
                .alloc_and_copy_host(src.as_ptr(), src.len())
                .expect("alloc")
        };
        assert!(!ptr.is_null());
        let read = unsafe { std::slice::from_raw_parts(ptr, src.len()) };
        assert_eq!(read, src);
        // `used_bytes` reports the padded request (rounded up to
        // `MIN_BIND_ALIGN` so the *next* allocation lands at an
        // aligned offset). 12 bytes round up to 16.
        let expected_used =
            src.len().div_ceil(MetalAllocator::MIN_BIND_ALIGN) * MetalAllocator::MIN_BIND_ALIGN;
        assert_eq!(alloc.used_bytes(), expected_used);
        assert_eq!(alloc.arena_count(), 1);

        let (buf, off) = alloc.buffer_for(ptr).expect("buffer_for");
        assert_eq!(off, 0);
        assert_eq!(buf.length(), DEFAULT_CHUNK_BYTES);
    }

    #[test]
    fn multiple_allocs_share_arena_until_full() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::with_chunk_bytes(device, 4096);
        let buf_a = vec![0xAAu8; 1024];
        let buf_b = vec![0xBBu8; 1024];
        let buf_c = vec![0xCCu8; 3072];

        let pa = unsafe {
            alloc
                .alloc_and_copy_host(buf_a.as_ptr(), buf_a.len())
                .unwrap()
        };
        let pb = unsafe {
            alloc
                .alloc_and_copy_host(buf_b.as_ptr(), buf_b.len())
                .unwrap()
        };
        let pc = unsafe {
            alloc
                .alloc_and_copy_host(buf_c.as_ptr(), buf_c.len())
                .unwrap()
        };

        let (ba, oa) = alloc.buffer_for(pa).unwrap();
        let (bb, ob) = alloc.buffer_for(pb).unwrap();
        let (bc, oc) = alloc.buffer_for(pc).unwrap();
        assert_eq!(Retained::as_ptr(&ba), Retained::as_ptr(&bb));
        assert_ne!(Retained::as_ptr(&ba), Retained::as_ptr(&bc));
        assert_eq!(oa, 0);
        assert_eq!(ob, 1024);
        assert_eq!(oc, 0);

        let read_a = unsafe { std::slice::from_raw_parts(pa, buf_a.len()) };
        let read_c = unsafe { std::slice::from_raw_parts(pc, buf_c.len()) };
        assert!(read_a.iter().all(|&b| b == 0xAA));
        assert!(read_c.iter().all(|&b| b == 0xCC));

        assert_eq!(alloc.arena_count(), 2);
        // Each allocation rounds up to a multiple of MIN_BIND_ALIGN
        // (16). 1024, 1024, 3072 are already multiples of 16 so the
        // total is unchanged here — this test serves as a guardrail
        // that aligned-size inputs don't grow.
        assert_eq!(alloc.used_bytes(), 1024 + 1024 + 3072);
    }

    #[test]
    fn weight_memcpy_and_scratch_use_separate_arena_pools() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::with_chunk_bytes(device, 4096);
        // Scratch (alloc_uninit) → wired `arenas`; weight copy
        // (alloc_and_copy_host) → un-wired `weight_arenas`. They must land
        // in DIFFERENT arena buffers so the weight pool can be un-wired
        // without dragging the scratch pool with it.
        let scratch = alloc.alloc_uninit(64).expect("scratch alloc");
        let w = [0x9u8; 64];
        let weight = unsafe {
            alloc
                .alloc_and_copy_host(w.as_ptr(), w.len())
                .expect("weight alloc")
        };
        let (sb, _) = alloc.buffer_for(scratch).expect("scratch buffer_for");
        let (wb, _) = alloc.buffer_for(weight).expect("weight buffer_for");
        assert_ne!(
            Retained::as_ptr(&sb),
            Retained::as_ptr(&wb),
            "scratch and weight-memcpy must not share an arena buffer"
        );
        // One arena in each pool.
        assert_eq!(alloc.arena_count(), 2);
    }

    #[test]
    fn oversized_request_gets_dedicated_arena() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::with_chunk_bytes(device, 4096);
        let big = vec![0x42u8; 16 * 1024];
        let p = unsafe { alloc.alloc_and_copy_host(big.as_ptr(), big.len()).unwrap() };
        let (buf, off) = alloc.buffer_for(p).unwrap();
        assert_eq!(off, 0);
        assert!(buf.length() >= big.len());
        assert_eq!(alloc.arena_count(), 1);
    }

    #[test]
    fn zero_byte_alloc_returns_nonnull_sentinel() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::new(device);
        let p = unsafe { alloc.alloc_and_copy_host(std::ptr::null(), 0).unwrap() };
        assert!(!p.is_null());
        assert_eq!(alloc.used_bytes(), 0);
    }

    /// Codes in a weight arena are stored offset-8 once, however many
    /// commands bind them; a reader that disagrees, a partially overlapping
    /// range and a foreign pointer are refused; codes read as written stay.
    #[test]
    fn affine_codes_store_offset8_once_in_a_weight_arena() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::new(device);
        let codes: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37)).collect();
        let [a, b] = [(); 2].map(|()| unsafe {
            alloc
                .alloc_and_copy_host(codes.as_ptr(), codes.len())
                .expect("weight alloc")
        });
        let read = |p: *mut u8| unsafe { std::slice::from_raw_parts(p, codes.len()) }.to_vec();
        let flipped: Vec<u8> = codes.iter().map(|c| c ^ 0x88).collect();

        for _ in 0..2 {
            let bound = alloc.bind_affine_codes(a, codes.len(), AffineCodes::Offset8);
            assert_eq!(
                bound.ok().map(|(_, o)| o),
                alloc.buffer_for(a).map(|(_, o)| o)
            );
            assert_eq!(read(a), flipped);
        }
        assert!(matches!(
            alloc.bind_affine_codes(a, codes.len(), AffineCodes::AsWritten),
            Err(AffineCodesBindError::ReadersDisagree { .. })
        ));
        assert!(matches!(
            alloc.bind_affine_codes(a.wrapping_add(16), 16, AffineCodes::Offset8),
            Err(AffineCodesBindError::Overlap { .. })
        ));
        assert!(
            alloc
                .bind_affine_codes(b, codes.len(), AffineCodes::AsWritten)
                .is_ok()
        );
        assert_eq!(read(b), codes);
        let stack = [0u8; 4];
        assert!(matches!(
            alloc.bind_affine_codes(stack.as_ptr(), 4, AffineCodes::Offset8),
            Err(AffineCodesBindError::NotAllocated { .. })
        ));
    }

    /// Planes regroup a weight's rows a 64-input chunk at a time: row `r`'s chunk `c` (32 bytes)
    /// lands at `(c * rows + r) * 32`, every byte moved once.
    #[test]
    fn codes_regroup_into_planes_a_chunk_of_every_row_at_a_time() {
        let (rows, k) = (3usize, 128usize);
        let codes: Vec<u8> = (0..rows * k / 2).map(|i| i as u8).collect();
        let planes = codes_to_planes(&codes, k);
        for r in 0..rows {
            for c in 0..k / 64 {
                assert_eq!(
                    planes[(c * rows + r) * 32..][..32],
                    codes[r * k / 2 + c * 32..][..32],
                    "row {r} chunk {c}"
                );
            }
        }
        let mut sorted = planes.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, codes, "a permutation of the bytes");
    }

    /// A planes reader stores its range once, XOR 0x88 and regrouped; a reader of the same range
    /// stored any other way refuses the bind.
    #[test]
    fn affine_codes_store_planes_once_in_a_weight_arena() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let mut alloc = MetalAllocator::new(device);
        let (rows, k) = (2usize, 128usize);
        let codes: Vec<u8> = (0..rows * k / 2)
            .map(|i| (i as u8).wrapping_mul(37))
            .collect();
        let a = unsafe {
            alloc
                .alloc_and_copy_host(codes.as_ptr(), codes.len())
                .expect("weight alloc")
        };
        let read = |p: *mut u8| unsafe { std::slice::from_raw_parts(p, codes.len()) }.to_vec();
        let flipped: Vec<u8> = codes.iter().map(|c| c ^ 0x88).collect();
        let want = codes_to_planes(&flipped, k);
        let planes = AffineCodes::Planes { k: k as u32 };
        for _ in 0..2 {
            assert!(alloc.bind_affine_codes(a, codes.len(), planes).is_ok());
            assert_eq!(read(a), want);
        }
        for other in [
            AffineCodes::Offset8,
            AffineCodes::AsWritten,
            AffineCodes::Planes { k: 64 },
        ] {
            assert!(matches!(
                alloc.bind_affine_codes(a, codes.len(), other),
                Err(AffineCodesBindError::ReadersDisagree { .. })
            ));
        }
    }

    #[test]
    fn buffer_for_returns_none_for_foreign_pointer() {
        let Some(device) = try_device() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let alloc = MetalAllocator::new(device);
        let stack = 0u8;
        assert!(alloc.buffer_for(&stack).is_none());
    }
}
