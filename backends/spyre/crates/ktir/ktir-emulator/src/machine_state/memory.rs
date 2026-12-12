// Copyright 2025 The Torch-Spyre Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License").
//
//! Memory hierarchy — port of `ktir_emulator/memory.py`.
//!
//! Storage model: Python keys a dict by byte address -> ndarray. Here each
//! allocation is a contiguous byte buffer keyed by its base byte address; reads
//! interpret bytes per the requested dtype at the load/store boundary (the
//! load/store data path itself is an implement-phase fill in the ktdp dialect).
//! Cross-core sharing uses `Rc<RefCell<>>` to mirror Python reference semantics
//! — the scheduler is single-threaded/cooperative, so no `Arc`/`Mutex` needed.

use crate::dtypes::DType;
use std::collections::BTreeMap;
use std::rc::Rc;

/// An interior-mutability cell with the same `borrow`/`borrow_mut` surface as
/// `RefCell` but no runtime borrow flag, so the cores of a comm-free multi-core
/// grid can access DISJOINT regions of one shared `HBMSimulator` /
/// `InternTable` / `LXScratchpad` concurrently — each core writes disjoint output
/// columns and only READS the shared weights/inputs — without the flag racing.
///
/// Soundness rests on the access pattern, not the type: the single-core path is
/// double-borrow-free (it ran correctly under `RefCell`), and the multi-core path
/// (see `execute_with_communication`) touches disjoint memory with a pre-warmed
/// intern table (no concurrent insert). It asserts `Sync` unconditionally, so it
/// is NOT a general-purpose cell — only use it where that contract holds.
#[derive(Debug)]
pub struct UnsafeShared<T>(std::cell::UnsafeCell<T>);
// SAFETY: callers guarantee disjoint/read-only concurrent access; see the type doc.
unsafe impl<T> Sync for UnsafeShared<T> {}
impl<T> UnsafeShared<T> {
    pub fn new(v: T) -> Self {
        Self(std::cell::UnsafeCell::new(v))
    }
    /// A shared view of the value, as `RefCell::borrow` hands out — with no borrow flag.
    pub fn borrow(&self) -> SharedRef<'_, T> {
        SharedRef(&self.0)
    }
    /// A mutable view of the value, as `RefCell::borrow_mut` hands out — with no borrow flag.
    pub fn borrow_mut(&self) -> SharedMut<'_, T> {
        SharedMut(&self.0)
    }
}

/// [`UnsafeShared::borrow`]'s view: `RefCell`'s `Ref` without the flag.
pub struct SharedRef<'a, T>(&'a std::cell::UnsafeCell<T>);
impl<T> std::ops::Deref for SharedRef<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: see `UnsafeShared`'s doc — disjoint/read-only concurrent access by contract.
        unsafe { &*self.0.get() }
    }
}

/// [`UnsafeShared::borrow_mut`]'s view: `RefCell`'s `RefMut` without the flag.
pub struct SharedMut<'a, T>(&'a std::cell::UnsafeCell<T>);
impl<T> std::ops::Deref for SharedMut<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: see `UnsafeShared`'s doc.
        unsafe { &*self.0.get() }
    }
}
impl<T> std::ops::DerefMut for SharedMut<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: see `UnsafeShared`'s doc — no other view of these bytes is live, by contract.
        unsafe { &mut *self.0.get() }
    }
}

/// HBM "stick" (cache block) size in bytes. Defined in `ktir-core` (memref byte
/// addressing needs it); re-exported here so `crate::memory::STICK_BYTES`
/// resolves unchanged.
pub use crate::memref::STICK_BYTES;

/// Shared, byte-addressed HBM with stick-granular addressing.
#[derive(Debug)]
pub struct HBMSimulator {
    pub size_bytes: i64,
    /// base byte address -> raw allocation bytes, ORDERED by base so an interior address finds its
    /// allocation by a range lookup (see [`find_allocation`])
    allocations: BTreeMap<i64, Vec<u8>>,
    /// next unallocated byte address (stick-aligned); starts at 0x10000
    pub next_ptr: i64,
}

impl Default for HBMSimulator {
    fn default() -> Self {
        HBMSimulator::new(128)
    }
}

impl HBMSimulator {
    pub fn new(size_gb: i64) -> Self {
        HBMSimulator {
            size_bytes: size_gb * 1024 * 1024 * 1024,
            allocations: BTreeMap::new(),
            next_ptr: 0x10000,
        }
    }

    /// Allocate `size` bytes, advance `next_ptr` to the next stick boundary,
    /// return the stick address (`ptr / STICK_BYTES`). Mirrors `allocate`.
    pub fn allocate(&mut self, size: i64) -> i64 {
        debug_assert_eq!(
            self.next_ptr % STICK_BYTES,
            0,
            "next_ptr must be stick-aligned"
        );
        let ptr = self.next_ptr;
        self.allocations
            .entry(ptr)
            .or_insert_with(|| vec![0u8; size.max(0) as usize]);
        let advanced = ptr + size;
        self.next_ptr = (advanced + STICK_BYTES - 1) & !(STICK_BYTES - 1);
        ptr / STICK_BYTES
    }

    /// Read `len` raw bytes starting at absolute `byte_addr`, zero-padding past
    /// the end of the containing allocation. Byte-level analogue of `_read_flat`.
    pub fn read_bytes(&self, byte_addr: i64, len: usize) -> Vec<u8> {
        read_bytes(&self.allocations, byte_addr, len)
    }

    /// Read `buf.len()` bytes at `byte_addr` into `buf` (zero-padding past the
    /// allocation end) WITHOUT allocating — the hot-path analogue of
    /// [`read_bytes`](Self::read_bytes). Used by the weight-cache fingerprint,
    /// which samples many small elements per pass and must not heap-allocate each.
    pub fn read_bytes_into(&self, byte_addr: i64, buf: &mut [u8]) {
        read_bytes_into(&self.allocations, byte_addr, buf);
    }

    /// Borrow the backing allocation containing `byte_addr` as `(buffer, offset)`,
    /// so a caller sampling MANY bytes from one region (the weight-cache
    /// fingerprint) resolves the allocation ONCE and then indexes — instead of a
    /// per-byte [`find_allocation`]. `None` if `byte_addr` is in no allocation.
    pub fn allocation_at(&self, byte_addr: i64) -> Option<(&[u8], usize)> {
        let (base, buf) = find_allocation(&self.allocations, byte_addr)?;
        Some((buf, (byte_addr - base) as usize))
    }

    /// Mutable analogue of [`allocation_at`](Self::allocation_at): the backing
    /// allocation containing `byte_addr` as `(buffer, offset)`, for callers that
    /// write a region IN PLACE (e.g. zeroing a stick) instead of allocating a
    /// fresh byte `Vec` and `write_bytes`-copying it. `None` if no allocation
    /// contains `byte_addr` (the caller falls back to `write_bytes`).
    pub fn allocation_at_mut(&mut self, byte_addr: i64) -> Option<(&mut [u8], usize)> {
        let (base, _) = find_allocation(&self.allocations, byte_addr)?;
        let off = (byte_addr - base) as usize;
        let buf = self.allocations.get_mut(&base)?;
        Some((buf, off))
    }

    /// Read `n` elements of `dtype` and decode to f32 in one pass, straight from
    /// the backing buffer — no intermediate byte `Vec`/memmove. `codec::decode`
    /// zero-pads when the read runs past the allocation. The contiguous-load fast
    /// path (the common case) uses this.
    pub fn read_decoded(&self, byte_addr: i64, n: usize, dtype: DType) -> Vec<f32> {
        read_decoded(&self.allocations, byte_addr, n, dtype)
    }

    /// Decode directly INTO `out` (no allocation) — the no-Vec analogue of
    /// [`read_decoded`](Self::read_decoded) for the row-contiguous load.
    pub fn read_decoded_into(&self, byte_addr: i64, out: &mut [f32], dtype: DType) {
        read_decoded_into(&self.allocations, byte_addr, out, dtype);
    }

    /// A [`ReadCursor`] over this memory, for a load that reads many runs.
    pub fn read_cursor(&self) -> ReadCursor<'_> {
        ReadCursor::new(&self.allocations)
    }

    /// Write raw bytes at absolute `byte_addr`, growing/creating the allocation.
    pub fn write_bytes(&mut self, byte_addr: i64, data: &[u8]) {
        write_bytes(&mut self.allocations, byte_addr, data);
    }

    /// As [`write_bytes`](Self::write_bytes), but TAKING the buffer: when the write exactly
    /// covers an existing allocation from its base, that buffer REPLACES it rather than
    /// being copied into it. Loading a checkpoint is one such write per tensor, so this is
    /// a whole pass over the weights that does not happen.
    ///
    /// The length equality is what makes the swap safe: [`find_allocation`] derives an
    /// allocation's extent from its buffer's length, so installing a buffer of a different
    /// length would move the boundary every interior access is resolved against. Anything
    /// else falls back to the copying path.
    /// The length of the allocation based EXACTLY at `byte_addr` — the extent a view built
    /// over that tensor's own base may not exceed. `None` when `byte_addr` is not a base.
    ///
    /// Deliberately NOT [`find_allocation`]: that resolves an INTERIOR pointer to whichever
    /// allocation contains it, and [`write_bytes`] grows an allocation in place
    /// (`buf.resize`) when a write runs past its initial size, so a grown allocation can
    /// swallow the base of the one the bump allocator placed after it. Attributing an
    /// interior pointer under those conditions can name the wrong tensor, so a bounds check
    /// built on it would report defects that are artifacts of the lookup.
    pub fn allocation_len_at_base(&self, byte_addr: i64) -> Option<usize> {
        self.allocations.get(&byte_addr).map(Vec::len)
    }

    /// Whether an interior address `byte_addr` past `base` still resolves to `base`'s own
    /// allocation: no OTHER allocation is based in `(base, byte_addr]`. A grown allocation can
    /// swallow a later base (see [`allocation_len_at_base`](Self::allocation_len_at_base)), and
    /// [`find_allocation`] resolves an address past that base to the swallowed allocation.
    pub fn resolves_to_base(&self, base: i64, byte_addr: i64) -> bool {
        self.allocations
            .range(base + 1..=byte_addr)
            .next()
            .is_none()
    }

    pub fn write_bytes_owned(&mut self, byte_addr: i64, data: Vec<u8>) {
        match self.allocations.get(&byte_addr) {
            Some(buf) if buf.len() == data.len() => {
                self.allocations.insert(byte_addr, data);
            }
            _ => write_bytes(&mut self.allocations, byte_addr, &data),
        }
    }
}

/// LX live-set budget for fused-segment planning: the ONE const, read from
/// ktir-superdsc beside the LX capacity it derives from
/// ([`ktir_superdsc::superdsc_opspec::LX_FUSION_BUDGET_BYTES`], 7/8 of the 2 MB
/// per-core LX — headroom for a node's transient temporaries). Passed to
/// `ktir_optimizer::fusion::plan_segments_budgeted` so a fused segment's
/// co-resident `[m, *]` intermediates never overflow LX (without it, a whole
/// transformer MLP fuses into one segment and overflows at larger token counts —
/// llama m=32). 2 MB matches `LXScratchpad::new(.., 2)` below.
pub use ktir_superdsc::superdsc_opspec::LX_FUSION_BUDGET_BYTES;

/// The effective LX fusion budget — [`LX_FUSION_BUDGET_BYTES`] unless overridden
/// by `KTIR_LX_FUSION_BUDGET` (bytes). The override lets a host with a different
/// LX size tune fusion, and lets tests force splitting on small models.
pub fn lx_fusion_budget() -> usize {
    std::env::var("KTIR_LX_FUSION_BUDGET")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(LX_FUSION_BUDGET_BYTES as usize)
}

/// Per-core LX size in MB, as modelled: the baked generation's
/// (`<Baked as DeviceGen>::LX_CAPACITY_BYTES`), the capacity [`LX_FUSION_BUDGET_BYTES`] is a share
/// of.
pub const LX_CAPACITY_MB: i64 =
    (<ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::LX_CAPACITY_BYTES
        / (1024 * 1024)) as i64;

/// The per-core LX size to build a [`SpyreMemoryHierarchy`] with —
/// [`LX_CAPACITY_MB`] unless overridden by `KTIR_LX_CAPACITY_MB`.
///
/// ⭐ WHY AN OVERRIDE, AND WHAT IT IS **NOT**. The same reason
/// [`lx_fusion_budget`] has one, one step further down: a host with a different LX
/// tunes it, and a test can SEPARATE TWO FAILURES THAT LOOK ALIKE. A program whose
/// co-resident tiles exceed LX is refused by `track_lx_tile` before it computes
/// anything, and that refusal reads exactly like a program that computes the wrong
/// answer — both are "this configuration did not verify". Raising the capacity
/// answers which: LX capacity is a RESIDENCY model and takes part in no
/// arithmetic, so it can turn a refusal into a number but can never turn a WRONG
/// number into a right one.
///
/// ⛔ IT DEFAULTS TO THE MODELLED 2 MB AND MUST STAY THERE. An unset variable is
/// the device's own size, so every recorded LX refusal in this tree keeps its exact
/// text; a caller that raises it owes the reader the reason at the call.
pub fn lx_capacity_mb() -> i64 {
    std::env::var("KTIR_LX_CAPACITY_MB")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(LX_CAPACITY_MB)
}

/// Per-core local scratchpad. Plain byte addressing, no stick concept.
#[derive(Debug)]
pub struct LXScratchpad {
    pub capacity: i64,
    pub used: i64,
    /// ⭐ THE HIGH-WATER MARK of `used` — the maximum live charge this core's
    /// LX reached since the scratchpad was built. [`Self::clear`] resets
    /// `used` between execution rounds but PRESERVES this: the peak is the
    /// residency model's own headroom statement (a run that fits must leave
    /// headroom, not fit by zero — the wall-5 law), and it can only be stated
    /// over a window that outlives the per-round clear. Read by the numeric
    /// gate's success log and [`CoreContext::lx_peak_used`].
    pub peak_used: i64,
    pub core_id: usize,
    allocations: BTreeMap<i64, Vec<u8>>,
    pub next_ptr: i64,
}

impl LXScratchpad {
    pub fn new(core_id: usize, size_mb: i64) -> Self {
        LXScratchpad {
            capacity: size_mb * 1024 * 1024,
            used: 0,
            peak_used: 0,
            core_id,
            allocations: BTreeMap::new(),
            next_ptr: 0,
        }
    }

    pub fn read_bytes(&self, ptr: i64, len: usize) -> Vec<u8> {
        read_bytes(&self.allocations, ptr, len)
    }

    /// Decode `n` elements of `dtype` directly from the backing buffer (no
    /// intermediate byte `Vec`). See [`HBMSimulator::read_decoded`].
    pub fn read_decoded(&self, ptr: i64, n: usize, dtype: DType) -> Vec<f32> {
        read_decoded(&self.allocations, ptr, n, dtype)
    }

    /// Decode directly INTO `out` (no allocation). See [`HBMSimulator::read_decoded_into`].
    pub fn read_decoded_into(&self, ptr: i64, out: &mut [f32], dtype: DType) {
        read_decoded_into(&self.allocations, ptr, out, dtype);
    }

    /// A [`ReadCursor`] over this scratchpad. See [`HBMSimulator::read_cursor`].
    pub fn read_cursor(&self) -> ReadCursor<'_> {
        ReadCursor::new(&self.allocations)
    }

    pub fn write_bytes(&mut self, ptr: i64, data: &[u8]) {
        write_bytes(&mut self.allocations, ptr, data);
    }

    /// Reset for the next execution round. Mirrors `clear`. ⭐ `peak_used`
    /// SURVIVES: `used` is this round's live charge, the peak is the
    /// high-water statement over every round this scratchpad has served.
    pub fn clear(&mut self) {
        self.allocations.clear();
        self.next_ptr = 0;
        self.used = 0;
    }
}

/// Shared HBM + one LX per core. Mirrors `SpyreMemoryHierarchy`.
pub struct SpyreMemoryHierarchy {
    pub num_cores: usize,
    pub hbm: Rc<UnsafeShared<HBMSimulator>>,
    pub lx_scratchpads: Vec<Rc<UnsafeShared<LXScratchpad>>>,
}

impl SpyreMemoryHierarchy {
    pub fn new(num_cores: usize) -> Self {
        let lx = (0..num_cores)
            .map(|c| Rc::new(UnsafeShared::new(LXScratchpad::new(c, lx_capacity_mb()))))
            .collect();
        SpyreMemoryHierarchy {
            num_cores,
            hbm: Rc::new(UnsafeShared::new(HBMSimulator::default())),
            lx_scratchpads: lx,
        }
    }

    /// Route to a core's LX. Mirrors `get_lx`.
    pub fn get_lx(&self, core_id: usize) -> Rc<UnsafeShared<LXScratchpad>> {
        Rc::clone(&self.lx_scratchpads[core_id])
    }
}

// --- shared byte-buffer helpers (port of _find_allocation/_read_flat/_write_flat) ---

/// The allocation containing `ptr`: the one based exactly there, else the NEAREST allocation below
/// it that reaches it. Allocations are ordered by base, so ONE range lookup lands on the greatest
/// base at or below `ptr` — the answer when allocations do not overlap; a grown allocation
/// ([`write_bytes`]'s `resize`) that swallowed a later base is still found, a step further down.
/// The allocation's buffer rides back with its base, so no caller looks it up a second time.
fn find_allocation(allocs: &BTreeMap<i64, Vec<u8>>, ptr: i64) -> Option<(i64, &Vec<u8>)> {
    let mut below = allocs.range(..=ptr).rev();
    let (&base, buf) = below.next()?;
    if base == ptr || ptr < base + buf.len() as i64 {
        return Some((base, buf));
    }
    below
        .find(|(base, buf)| ptr < **base + buf.len() as i64)
        .map(|(&base, buf)| (base, buf))
}

/// A run of reads that resolves each allocation ONCE: the last allocation found, with the span of
/// addresses [`find_allocation`] provably resolves to it — from its base up to the nearer of its
/// own end and the next allocation's base (past which a later base may be the greatest one at or
/// below the address). A read inside the span decodes from the held buffer; any other read looks
/// its allocation up and holds that one instead. Each read resolves to the allocation
/// [`find_allocation`] names for it, so the bytes decoded are the same.
pub struct ReadCursor<'a> {
    allocs: &'a BTreeMap<i64, Vec<u8>>,
    held: Option<(i64, i64, &'a Vec<u8>)>,
}

impl<'a> ReadCursor<'a> {
    fn new(allocs: &'a BTreeMap<i64, Vec<u8>>) -> Self {
        ReadCursor { allocs, held: None }
    }

    /// Decode `out.len()` elements of `dtype` at `ptr` INTO `out`, zero-padding past the end of
    /// the allocation — [`read_decoded_into`]'s contract.
    pub fn read_decoded_into(&mut self, ptr: i64, out: &mut [f32], dtype: DType) {
        let held = match self.held {
            Some((base, end, buf)) if base <= ptr && ptr < end => Some((base, buf)),
            _ => {
                let found = find_allocation(self.allocs, ptr);
                self.held = found.map(|(base, buf)| {
                    let next = self
                        .allocs
                        .range(base + 1..)
                        .next()
                        .map_or(i64::MAX, |(&next, _)| next);
                    (base, next.min(base + buf.len() as i64), buf)
                });
                found
            }
        };
        decode_from(held, ptr, out, dtype);
    }
}

fn read_bytes(allocs: &BTreeMap<i64, Vec<u8>>, ptr: i64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    read_bytes_into(allocs, ptr, &mut out);
    out // zero-padded past allocation end (matches Python)
}

fn read_bytes_into(allocs: &BTreeMap<i64, Vec<u8>>, ptr: i64, buf: &mut [u8]) {
    buf.fill(0);
    if let Some((base, src)) = find_allocation(allocs, ptr) {
        let off = (ptr - base) as usize;
        let avail = src.len().saturating_sub(off);
        let n = avail.min(buf.len());
        buf[..n].copy_from_slice(&src[off..off + n]);
    }
}

/// Read + decode in one pass: `codec::decode` reads the backing bytes directly
/// (zero-padding a short tail itself), so the contiguous load fast path skips
/// the intermediate byte `Vec` and its memmove.
fn read_decoded(allocs: &BTreeMap<i64, Vec<u8>>, ptr: i64, n: usize, dtype: DType) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    read_decoded_into(allocs, ptr, &mut out, dtype);
    out
}

/// Read + decode directly INTO `out` (no allocation) — the no-Vec analogue of
/// [`read_decoded`], for the row-contiguous load decoding each strided run into
/// its slice of the result buffer.
fn read_decoded_into(allocs: &BTreeMap<i64, Vec<u8>>, ptr: i64, out: &mut [f32], dtype: DType) {
    decode_from(find_allocation(allocs, ptr), ptr, out, dtype);
}

/// Decode `out.len()` elements at `ptr` from the allocation it resolved to (`None`: no
/// allocation holds it, so every element decodes from zero bytes), zero-padding past its end.
fn decode_from(found: Option<(i64, &Vec<u8>)>, ptr: i64, out: &mut [f32], dtype: DType) {
    match found {
        Some((base, buf)) => {
            let off = (ptr - base) as usize;
            let end = (off + out.len() * dtype.bytes_per_elem()).min(buf.len());
            crate::codec::decode_into(&buf[off..end], out, dtype);
        }
        None => crate::codec::decode_into(&[], out, dtype),
    }
}

fn write_bytes(allocs: &mut BTreeMap<i64, Vec<u8>>, ptr: i64, data: &[u8]) {
    if let Some((base, buflen)) = find_allocation(allocs, ptr).map(|(base, buf)| (base, buf.len()))
    {
        let off = (ptr - base) as usize;
        let needed = off + data.len();
        let buf = allocs.get_mut(&base).unwrap();
        if needed > buflen {
            buf.resize(needed, 0);
        }
        buf[off..off + data.len()].copy_from_slice(data);
    } else {
        allocs.insert(ptr, data.to_vec());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_is_stick_aligned() {
        let mut hbm = HBMSimulator::default();
        let s0 = hbm.allocate(100); // 100 bytes -> rounds to 128
        let s1 = hbm.allocate(10);
        assert_eq!(s0, 0x10000 / STICK_BYTES);
        assert_eq!(hbm.next_ptr % STICK_BYTES, 0);
        assert_eq!(s1 - s0, 1); // next stick
    }

    #[test]
    fn a_swallowed_base_stops_an_interior_address_resolving_to_the_grown_allocation() {
        let mut hbm = HBMSimulator::default();
        let a = hbm.allocate(STICK_BYTES) * STICK_BYTES;
        let b = hbm.allocate(STICK_BYTES) * STICK_BYTES;
        assert!(hbm.resolves_to_base(a, a + STICK_BYTES - 1));
        // Grow `a` past `b`'s base: `a`'s buffer now covers `b`'s address, but an address at or
        // past `b` resolves to `b`.
        hbm.write_bytes(a, &vec![7u8; (3 * STICK_BYTES) as usize]);
        assert!(hbm.allocation_len_at_base(a).unwrap() >= (b - a + STICK_BYTES) as usize);
        assert!(!hbm.resolves_to_base(a, b));
        assert!(!hbm.resolves_to_base(a, b + 1));
        assert!(hbm.resolves_to_base(a, b - 1));
    }

    #[test]
    fn write_then_read_roundtrips_with_zero_pad() {
        let mut lx = LXScratchpad::new(0, 2);
        lx.write_bytes(64, &[1, 2, 3, 4]);
        assert_eq!(lx.read_bytes(64, 4), vec![1, 2, 3, 4]);
        // reading past the end zero-pads
        assert_eq!(lx.read_bytes(64, 6), vec![1, 2, 3, 4, 0, 0]);
        // unmapped reads are all zero
        assert_eq!(lx.read_bytes(4096, 3), vec![0, 0, 0]);
    }

    #[test]
    fn hierarchy_shares_hbm_routes_lx() {
        let mem = SpyreMemoryHierarchy::new(4);
        assert_eq!(mem.num_cores, 4);
        mem.get_lx(2).borrow_mut().write_bytes(0, &[9]);
        assert_eq!(mem.get_lx(2).borrow().read_bytes(0, 1), vec![9]);
        assert_eq!(mem.get_lx(0).borrow().read_bytes(0, 1), vec![0]); // independent
    }
}
