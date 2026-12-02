// SPDX-License-Identifier: Apache-2.0
//! Single-op Metal-4 dispatch helper for tests and cost-sweeps.
//!
//! Production runs every kernel through the MTL4 tape (`bake_mtl4_steps`
//! / `run_bucket_mtl4`). This helper lets out-of-band callers (isolated
//! kernel parity tests and the cost-sweep profiler)
//! exercise the SAME kernel on the SAME MTL4 path — argument-table
//! `setAddress`/`gpuAddress` bindings, a committed residency set, and the
//! `begin → useResidencySet → encode → commit → event-wait` command
//! lifecycle — instead of a classic `queue.commandBuffer()` encoder.
//! Scalars that the classic path passed via `setBytes` become tiny
//! address-bound `StorageModeShared` buffers (see [`shared_u32`]).

use half::{bf16, f16};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4ComputeCommandEncoder, MTLBuffer,
    MTLComputePipelineState, MTLDevice, MTLResourceOptions, MTLSharedEvent, MTLSize,
};

use crate::interpreter::metal::GpuFault;
use crate::interpreter::metal::forward::{CommitFeedback, Delivered};
use crate::interpreter::metal::pool::commit_options;
use crate::residency::{MetalResidencySet, Pinned};

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

/// Block until `event` reaches `value`: the GPU is done with every command buffer committed
/// before the signal, however long that takes. Returning earlier hands back buffers a kernel is
/// still using — the caller frees, reuses or unpins them under it, and a process that then exits
/// leaves the kernel running on the GPU. So a kernel that never ends holds this wait, and the
/// thread, until the system ends its command buffer or the process is killed; each minute the wait
/// goes on is reported. (A command buffer that failed with an out-of-memory error has been seen to
/// reach its signal, with the error in the commit feedback — see the pool's `submit`; one ended by
/// the GPU watchdog has not been observed here.)
pub fn wait_drained(event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) {
    let started = std::time::Instant::now();
    while !event.waitUntilSignaledValue_timeoutMS(value, 60_000) {
        eprintln!(
            "[scratchy-target-metal] GPU work committed {:?} ago is still running; waiting for it",
            started.elapsed(),
        );
    }
}

/// `StorageModeShared` buffer initialized from `data`.
pub fn shared_bytes(device: &Device, data: &[u8]) -> Buffer {
    let buf = device
        .newBufferWithLength_options(data.len().max(1), MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            buf.contents().as_ptr() as *mut u8,
            data.len(),
        );
    }
    buf
}

/// Zeroed `StorageModeShared` buffer of `len` bytes.
pub fn shared_zeroed(device: &Device, len: usize) -> Buffer {
    let buf = device
        .newBufferWithLength_options(len.max(1), MTLResourceOptions::StorageModeShared)
        .expect("newBuffer");
    unsafe {
        std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, len);
    }
    buf
}

/// A scalar `u32` as an address-bindable buffer (replaces the classic
/// path's `setBytes` for a `device const uint&` kernel argument).
pub fn shared_u32(device: &Device, v: u32) -> Buffer {
    shared_bytes(device, &v.to_ne_bytes())
}

/// A scalar `f32` as an address-bindable buffer.
pub fn shared_f32(device: &Device, v: f32) -> Buffer {
    shared_bytes(device, &v.to_ne_bytes())
}

/// `StorageModeShared` buffer holding a `Copy` slice verbatim (e.g. a
/// `&[half::bf16]` / `&[f16]` / `&[u32]` of kernel input).
pub fn shared_slice<T: Copy>(device: &Device, data: &[T]) -> Buffer {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    shared_bytes(device, bytes)
}

/// Read `n` `Copy` elements back out of a `StorageModeShared` buffer.
pub fn read_slice<T: Copy>(buf: &Buffer, n: usize) -> Vec<T> {
    unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const T, n) }.to_vec()
}

/// The dtype a kernel instantiation reads its activations and `T` weights in: f32 the
/// reference tests' own (the fine-grained bits a ULP of drift shows in), f16 and bf16 what
/// the lowerings lower. One enum for every out-of-band caller that packs a kernel's
/// inputs, decodes its outputs and compares them, so all of them treat a dtype the same
/// way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// 32-bit float — the golden tests' reference dtype.
    F32,
    /// 16-bit float (`half::f16`) — eleven significand bits.
    F16,
    /// bfloat16 (`half::bf16`) — eight significand bits.
    Bf16,
}

impl Dtype {
    /// The dtype's kernel-suffix tag, as the `INST_*` macros spell it (`f32`/`f16`/`bf16`).
    pub fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    /// The dtype's element width in bytes.
    pub fn size_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    /// `x` as this dtype holds it: an f16/bf16 store-and-reload, identity at f32.
    pub fn round(self, x: f32) -> f32 {
        match self {
            Self::F32 => x,
            Self::F16 => f16::from_f32(x).to_f32(),
            Self::Bf16 => bf16::from_f32(x).to_f32(),
        }
    }

    /// `xs` packed little-endian as this dtype holds them, ready for
    /// [`shared_bytes`].
    pub fn bytes(self, xs: &[f32]) -> Vec<u8> {
        match self {
            Self::F32 => xs.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::F16 => xs
                .iter()
                .flat_map(|&x| f16::from_f32(x).to_bits().to_le_bytes())
                .collect(),
            Self::Bf16 => xs
                .iter()
                .flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes())
                .collect(),
        }
    }

    /// `n` elements of `buf` as this dtype holds them, widened to f32 (the
    /// inverse of [`bytes`](Self::bytes)).
    pub fn decode(self, buf: &Buffer, n: usize) -> Vec<f32> {
        match self {
            Self::F32 => read_slice::<f32>(buf, n),
            Self::F16 => read_slice::<u16>(buf, n)
                .into_iter()
                .map(|b| f16::from_bits(b).to_f32())
                .collect(),
            Self::Bf16 => read_slice::<u16>(buf, n)
                .into_iter()
                .map(|b| bf16::from_bits(b).to_f32())
                .collect(),
        }
    }

    /// A kernel output's tolerance against reference `reference`: the dtype's own
    /// rounding of the output, plus the f32 reassociation a reduction may do.
    /// f16 keeps eleven significand bits, bf16 eight. The f16 arm is derived
    /// (bf16's scaled by 2⁻³), and no current caller exercises it — mamba2 tests
    /// f32 and bf16, the bit-identity test compares bits — so the first f16
    /// tolerance test is what validates it.
    pub fn tol(self, reference: f32) -> f32 {
        match self {
            Self::F32 => 2e-4 * (1.0 + reference.abs()),
            Self::F16 => 1.2e-3 * reference.abs() + 2.4e-4,
            Self::Bf16 => 1e-2 * reference.abs() + 2e-3,
        }
    }

    /// `<kernel>_<tag>`: the dtype's instantiation symbol, as the specialized
    /// pipeline cache keys it. Leaks its string — a handful per caller.
    pub fn symbol(self, kernel: &str) -> &'static str {
        Box::leak(format!("{kernel}_{}", self.tag()).into_boxed_str())
    }

    /// The output buffer's first `n` raw bit patterns, widened to `u32` (an
    /// f16/bf16 pattern zero-extends): two outputs are equal iff these are.
    pub fn bits(self, buf: &Buffer, n: usize) -> Vec<u32> {
        match self {
            Self::F32 => read_slice::<f32>(buf, n)
                .iter()
                .map(|v| v.to_bits())
                .collect(),
            _ => read_slice::<u16>(buf, n)
                .into_iter()
                .map(u32::from)
                .collect(),
        }
    }
}

/// The dispatch form of a worker-declared tensor dtype (`scratchy_tensors::DType`),
/// when it has one: the float forms map to their kernel-suffixed twins; every other
/// form (ints, fp8) has none. The error is the dtype that has no form, so a caller
/// can name it in its own panic — the GDN tests do exactly that for
/// `GDN_SSM_STATE_DTYPE`.
impl TryFrom<scratchy_tensors::DType> for Dtype {
    type Error = scratchy_tensors::DType;

    fn try_from(dt: scratchy_tensors::DType) -> Result<Self, Self::Error> {
        match dt {
            scratchy_tensors::DType::F32 => Ok(Self::F32),
            scratchy_tensors::DType::F16 => Ok(Self::F16),
            scratchy_tensors::DType::BF16 => Ok(Self::Bf16),
            other => Err(other),
        }
    }
}

/// Dispatch one compute kernel on MTL4. `buffers[i].gpuAddress()` is
/// bound at argument-table index `i` (so the kernel's `[[buffer(i)]]`
/// resolves to it), the residency set covers every buffer, and the
/// command buffer declares it via `useResidencySet:` exactly like
/// production. Blocks on a shared event until the GPU completes.
/// Hard occupancy guard. A compute dispatch that requests more
/// threads/threadgroup than the pipeline's `maxTotalThreadsPerThreadgroup`
/// is illegal: the driver silently under-launches and produces WRONG results
/// with no error. Observed on M1 — the hd256/512 `attention_via_cache_v2`
/// decode kernel requests 1024 threads but under its register pressure the M1
/// pipeline max was 640, so simdgroups dropped out and the online-softmax
/// combine read uninitialized threadgroup slots -> garbage. Panic loudly
/// rather than corrupt silently; a kernel that needs the launch must declare
/// `[[max_total_threads_per_threadgroup(N)]]`. (The forward path is guarded up
/// front in `bake_mtl4_steps`; this covers the auxiliary dispatch paths —
/// argmax / sampling / grammar-mask / chain-advance.)
#[inline]
fn assert_within_pipeline_cap(pso: &Pipeline, threads_per_threadgroup: MTLSize) {
    let req = threads_per_threadgroup.width
        * threads_per_threadgroup.height
        * threads_per_threadgroup.depth;
    let max = pso.maxTotalThreadsPerThreadgroup();
    assert!(
        req <= max,
        "dispatch requests {req} threads/threadgroup ({}x{}x{}) but pipeline \
         maxTotalThreadsPerThreadgroup is {max} — the GPU would under-launch and \
         silently corrupt output. Add [[max_total_threads_per_threadgroup({req})]] \
         to the kernel (or reduce its threadgroup size).",
        threads_per_threadgroup.width,
        threads_per_threadgroup.height,
        threads_per_threadgroup.depth,
    );
}

///
/// Returns `false` if the host has no MTL4 queue (caller should skip).
pub fn dispatch_threadgroups(
    device: &Device,
    pso: &Pipeline,
    buffers: &[&Buffer],
    threadgroups: MTLSize,
    threads_per_threadgroup: MTLSize,
) -> bool {
    let Some(queue4) = device.newMTL4CommandQueue() else {
        eprintln!("skipping: no MTL4 queue");
        return false;
    };

    // Residency: MTL4 declares residency explicitly (no implicit
    // tracking), so every address-bound buffer must be in a committed
    // set attached to the command buffer.
    let res = crate::residency::MetalResidencySet::new(device);
    let _pins: Vec<Pinned> = buffers.iter().map(|&b| res.pin(b.clone())).collect();
    res.commit();

    let desc = MTL4ArgumentTableDescriptor::new();
    desc.setMaxBufferBindCount(buffers.len());
    let table = device
        .newArgumentTableWithDescriptor_error(&desc)
        .expect("argument table");
    for (i, b) in buffers.iter().enumerate() {
        unsafe {
            table.setAddress_atIndex(b.gpuAddress(), i);
        }
    }

    let alloc4 = device
        .newCommandAllocator()
        .expect("MTL4 command allocator");
    let event = device.newSharedEvent().expect("shared event");
    let cb = device.newCommandBuffer().expect("mtl4 command buffer");
    cb.beginCommandBufferWithAllocator(&alloc4);
    let cb_ptr: *mut AnyObject = Retained::as_ptr(&cb) as *const AnyObject as *mut AnyObject;
    unsafe {
        res.attach_to_mtl4_command_buffer(cb_ptr);
    }
    let enc = cb.computeCommandEncoder().expect("mtl4 encoder");
    enc.setComputePipelineState(pso);
    enc.setArgumentTable(Some(&table));
    assert_within_pipeline_cap(pso, threads_per_threadgroup);
    enc.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_threadgroup);
    enc.endEncoding();
    cb.endCommandBuffer();

    let cb_protocol: &ProtocolObject<dyn MTL4CommandBuffer> = &cb;
    let mut cb_array = [std::ptr::NonNull::from(cb_protocol)];
    unsafe {
        queue4.commit_count(std::ptr::NonNull::from(&mut cb_array[0]), 1);
    }
    queue4.signalEvent_value(ProtocolObject::from_ref(&*event), 1);
    wait_drained(&event, 1);
    true
}

/// Build a per-dispatch MTL4 argument table from an index→address map.
/// The table is sized to `max(index) + 1`; every index `0..=max` is first
/// set to `gap_fill` (a throwaway resident address), then each `(addr, index)`
/// overwrites its slot. This is how a kernel with NON-CONSECUTIVE bindings
/// (e.g. buffers at 0..6 + 16, scalars at 7..15 + 17) gets a dense table with
/// no unbound holes (an unbound slot is a GPU fault on some drivers).
pub fn build_arg_table(
    device: &Device,
    bindings: &[(u64, usize)],
    gap_fill: u64,
) -> Retained<ProtocolObject<dyn MTL4ArgumentTable>> {
    let max_idx = bindings.iter().map(|&(_, i)| i).max().unwrap_or(0);
    let desc = MTL4ArgumentTableDescriptor::new();
    desc.setMaxBufferBindCount(max_idx + 1);
    let table = device
        .newArgumentTableWithDescriptor_error(&desc)
        .expect("argument table");
    for i in 0..=max_idx {
        unsafe {
            table.setAddress_atIndex(gap_fill, i);
        }
    }
    for &(addr, i) in bindings {
        unsafe {
            table.setAddress_atIndex(addr, i);
        }
    }
    table
}

/// A single MTL4 command buffer + residency set carrying N argument-table
/// dispatches — the production-path replacement for a classic
/// `queue.commandBuffer()` + `MTLComputeCommandEncoder`.
///
/// Lifecycle: [`begin`](Self::begin) opens the CB + compute encoder + a fresh
/// residency set; [`encode`](Self::encode) appends one dispatch (its own
/// argument table, its buffers made resident, its `setBytes` scalars turned
/// into address-bound scalar buffers); [`commit`](Self::commit) ends encoding,
/// commits the residency set, ends the CB, and submits.
///
/// MTL4 has NO implicit resource tracking, so every address-bound buffer (and
/// every buffer the kernel dereferences via a stored `gpuAddress`, e.g. the
/// paged chunk-data buffers) must be in the committed residency set, and the
/// scalar buffers / argument tables must stay ALIVE until the GPU drains. The
/// sync `commit(true)` path event-waits, so `self`'s resources drop only after
/// completion; the async `commit(false)` path can't wait, so it hands the
/// resources to a commit-feedback handler that releases them on GPU completion.
pub struct Mtl4DispatchBatch {
    device: Device,
    queue4: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    res: MetalResidencySet,
    alloc4: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    cb: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>,
    /// Every buffer the batch binds or makes resident (bound, dereferenced,
    /// `setBytes`-replacement scalars, the gap filler), pinned until completion.
    pins: Vec<Pinned>,
    /// Per-dispatch argument tables, kept alive until completion.
    tables: Vec<Retained<ProtocolObject<dyn MTL4ArgumentTable>>>,
    /// Address of the throwaway zeroed buffer bound at any unused argument-table
    /// gap index (the buffer itself is `pins[0]`).
    zero: u64,
}

/// Make every allocation `set` holds resident now: one command buffer, on a queue of its own, that
/// declares it, as a forward's would, so `set` is left as resident as that forward leaves it (an
/// un-wired set stays pageable: nothing is requested, so nothing is ended). Returns once the GPU
/// has run it. A forward's first command buffer otherwise does this before its first dispatch:
/// ~140 ms for gemma-4-26b's 14 GB of weights on a base M5.
pub fn make_resident(device: &Device, set: &MetalResidencySet) {
    let Some(batch) = Mtl4DispatchBatch::begin(device) else {
        return;
    };
    batch.declare(set);
    // A 4-byte fill, so it is a command buffer with work for the GPU to run.
    let scratch = shared_zeroed(device, 16);
    let _scratch = batch.residency().pin(scratch.clone());
    // SAFETY: four bytes of a 16-byte shared buffer pinned in the batch's set.
    unsafe {
        batch
            .encoder()
            .fillBuffer_range_value(&scratch, objc2_foundation::NSRange::new(0, 4), 0)
    };
    batch.commit(true);
}

/// Whether the device keeps `bytes` more wired memory resident beside every allocation `sets`
/// hold, mapped as a pool's stores are: placement-sparse buffers, their tiles mapped from fresh
/// heaps ([`crate::sparse_kv::SparseStores`]) in a wired set of their own, each written whole by
/// one command buffer that declares that set and `sets`, as a forward's declares what it reads.
/// `Err` with the command buffer's fault ([`GpuFault::OutOfMemory`] when the device could not
/// keep it all resident); every store, heap and the wired set are released before this returns,
/// either way. No store is longer than the device's `maxBufferLength`.
pub fn holds_beside(
    device: &Device,
    sets: &[&MetalResidencySet],
    bytes: usize,
) -> Result<(), GpuFault> {
    let Some(batch) = Mtl4DispatchBatch::begin(device) else {
        return Err(GpuFault::Other("could not begin a dispatch batch".into()));
    };
    let wired = MetalResidencySet::new(device);
    let refused = |e: String| GpuFault::OutOfMemory(format!("mapping {bytes} bytes: {e}"));
    let longest = device.maxBufferLength().max(1);
    let layout: Vec<(usize, bool)> = (0..bytes.div_ceil(longest))
        .map(|i| (longest.min(bytes - i * longest), false))
        .collect();
    let mapper = crate::sparse_kv::KvMapper::new(device).map_err(refused)?;
    let mut stores =
        crate::sparse_kv::SparseStores::new(device, &wired, 1, 1, &layout).map_err(refused)?;
    stores.grow_to(1, &mapper).map_err(refused)?;
    for set in sets.iter().copied().chain([&wired]) {
        batch.declare(set);
    }
    for (i, &(len, _)) in layout.iter().enumerate() {
        // SAFETY: a mapped store's bytes, pinned in a set the command buffer declares.
        unsafe {
            batch.encoder().fillBuffer_range_value(
                &stores.buffer(i),
                objc2_foundation::NSRange::new(0, len),
                0,
            )
        };
    }
    let ran = batch.commit_reported();
    drop(stores);
    wired.shutdown();
    ran
}

impl Mtl4DispatchBatch {
    /// End encoding, commit the batch's residency set, THEN attach it to the command buffer
    /// (between begin and endCommandBuffer) so the driver wires every bound + dereferenced buffer
    /// for it, and end the command buffer: what every commit submits. Attaching after the commit
    /// (rather than while empty) avoids any chance of binding an empty snapshot.
    fn end(&mut self) -> std::ptr::NonNull<ProtocolObject<dyn MTL4CommandBuffer>> {
        self.enc.endEncoding();
        self.res.commit();
        let cb_ptr: *mut AnyObject =
            Retained::as_ptr(&self.cb) as *const AnyObject as *mut AnyObject;
        unsafe {
            self.res.attach_to_mtl4_command_buffer(cb_ptr);
        }
        let cb_protocol: &ProtocolObject<dyn MTL4CommandBuffer> = &self.cb;
        let cb_nn = std::ptr::NonNull::from(cb_protocol);
        self.cb.endCommandBuffer();
        cb_nn
    }

    /// Commit and wait, as [`commit`](Self::commit) with `wait`, and say how the command buffer
    /// went: its commit feedback's word, which that wait does not read.
    pub fn commit_reported(mut self) -> Result<(), GpuFault> {
        let cb_nn = self.end();
        let feedback = std::sync::Arc::new(CommitFeedback::default());
        let options = commit_options(&feedback);
        let mut cb_array = [cb_nn];
        unsafe {
            self.queue4.commit_count_options(
                std::ptr::NonNull::from(&mut cb_array[0]),
                1,
                &options,
            );
        }
        self.queue4
            .signalEvent_value(ProtocolObject::from_ref(&*self.event), 1);
        wait_drained(&self.event, 1);
        match feedback.wait() {
            Delivered::Ok(_) => Ok(()),
            Delivered::Err(fault) => Err(fault),
        }
    }

    /// Open a fresh MTL4 command buffer + compute encoder + residency set.
    /// Returns `None` if the host has no MTL4 queue (caller should skip).
    pub fn begin(device: &Device) -> Option<Self> {
        let queue4 = device.newMTL4CommandQueue()?;
        let res = MetalResidencySet::new(device);
        let alloc4 = device
            .newCommandAllocator()
            .expect("MTL4 command allocator");
        let event = device.newSharedEvent().expect("shared event");
        let zero = res.pin(shared_zeroed(device, 16));
        let cb = device.newCommandBuffer().expect("mtl4 command buffer");
        cb.beginCommandBufferWithAllocator(&alloc4);
        let enc = cb.computeCommandEncoder().expect("mtl4 encoder");
        Some(Self {
            device: device.clone(),
            queue4,
            res,
            alloc4,
            event,
            cb,
            enc,
            zero: zero.gpuAddress(),
            pins: vec![zero],
            tables: Vec::new(),
        })
    }

    /// Encode one compute dispatch.
    ///
    /// * `buffer_bindings`: `(buffer, index)` bound by `gpuAddress` at `index`
    ///   and inserted into the residency set.
    /// * `u32_scalars` / `f32_scalars`: `(value, index)` — each becomes a fresh
    ///   `StorageModeShared` scalar buffer bound at `index` (the MTL4 stand-in
    ///   for the classic `setBytes`), made resident and kept alive.
    /// * `extra_resident`: buffers the kernel dereferences via a stored
    ///   `gpuAddress` (e.g. the paged chunk-data buffers) — made resident but
    ///   NOT bound in the argument table.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        pso: &Pipeline,
        buffer_bindings: &[(&Buffer, usize)],
        u32_scalars: &[(u32, usize)],
        f32_scalars: &[(f32, usize)],
        extra_resident: &[&Buffer],
        threadgroups: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) {
        let mut binds: Vec<(u64, usize)> =
            Vec::with_capacity(buffer_bindings.len() + u32_scalars.len() + f32_scalars.len());
        for &(b, i) in buffer_bindings {
            self.pins.push(self.res.pin(b.clone()));
            binds.push((b.gpuAddress(), i));
        }
        for &b in extra_resident {
            self.pins.push(self.res.pin(b.clone()));
        }
        for &(v, i) in u32_scalars {
            let sb = self.res.pin(shared_u32(&self.device, v));
            binds.push((sb.gpuAddress(), i));
            self.pins.push(sb);
        }
        for &(v, i) in f32_scalars {
            let sb = self.res.pin(shared_f32(&self.device, v));
            binds.push((sb.gpuAddress(), i));
            self.pins.push(sb);
        }
        let table = build_arg_table(&self.device, &binds, self.zero);
        self.enc.setComputePipelineState(pso);
        self.enc.setArgumentTable(Some(&table));
        assert_within_pipeline_cap(pso, threads_per_threadgroup);
        self.enc
            .dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_threadgroup);
        self.tables.push(table);
    }

    /// The batch's residency set — where a caller encoding its own stages onto
    /// the batch's encoder (e.g. the sampler's [`PendingSampler`]) pins its
    /// buffers. Same lifetime as the batch: committing drops both together,
    /// after the GPU has drained.
    ///
    /// [`PendingSampler`]: crate::sampling::PendingSampler
    pub fn residency(&self) -> &MetalResidencySet {
        &self.res
    }

    /// Declare `set` (committed) to the command buffer as well, for what only it makes resident.
    pub fn declare(&self, set: &MetalResidencySet) {
        let cb_ptr = Retained::as_ptr(&self.cb) as *const AnyObject as *mut AnyObject;
        // SAFETY: the command buffer is between begin and end until `commit`.
        unsafe { set.attach_to_mtl4_command_buffer(cb_ptr) };
    }

    /// The batch's MTL4 compute encoder, for callers encoding their own
    /// pipeline stages (with their own argument tables) onto the same command
    /// buffer. The encoder is live until [`commit`](Self::commit) ends it.
    pub fn encoder(&self) -> &ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder> {
        &self.enc
    }

    /// Insert an intra-encoder dispatch→dispatch barrier so a later
    /// [`encode`](Self::encode) reads what an earlier one wrote. MTL4 compute
    /// encoders do NOT auto-serialize same-encoder dispatches, so a producer→
    /// consumer chain within ONE command buffer (e.g. cast → penalties →
    /// sample, each reading the previous kernel's `device`-space store) needs
    /// this between the dependent dispatches. `Device` visibility because the
    /// producer's store may live in L2 only. Mirrors the pre-argmax barrier in
    /// `argmax::encode_argmax_into_mtl4_inner`.
    pub fn barrier(&self) {
        use objc2_metal::{MTL4CommandEncoder as _, MTL4VisibilityOptions, MTLStages};
        self.enc
            .barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
    }

    /// End encoding, commit the residency set, end + submit the command buffer.
    /// `wait == true` signals a shared event and blocks until the GPU drains
    /// ([`wait_drained`]: however long that takes). `wait == false` submits fire-and-
    /// forget — queue ordering guarantees a later dispatch on the same device
    /// sees the result — and keeps the batch's resources alive via a commit-
    /// feedback handler that drops them only after GPU completion.
    pub fn commit(mut self, wait: bool) {
        let cb_nn = self.end();
        if wait {
            let mut cb_array = [cb_nn];
            unsafe {
                self.queue4
                    .commit_count(std::ptr::NonNull::from(&mut cb_array[0]), 1);
            }
            self.queue4
                .signalEvent_value(ProtocolObject::from_ref(&*self.event), 1);
            wait_drained(&self.event, 1);
            // `self` drops here → residency set + pinned buffers + tables freed
            // AFTER the GPU has drained. Safe.
        } else {
            use block2::RcBlock;
            use objc2_metal::{MTL4CommitFeedback, MTL4CommitOptions};
            // No host wait: the GPU still references the residency set, the
            // pinned buffers, and the argument tables. MTL4 does
            // NOT implicitly retain any of them, so move them into a commit-
            // feedback handler that fires on completion — its captured handles
            // (Arc/Retained clones) keep everything alive until the GPU is done.
            let opts = MTL4CommitOptions::new();
            let res = self.res.clone();
            let pins = std::mem::take(&mut self.pins);
            let tables = std::mem::take(&mut self.tables);
            let alloc4 = self.alloc4.clone();
            let queue4 = self.queue4.clone();
            let cb_keep = self.cb.clone();
            let block = RcBlock::new(
                move |_fb: std::ptr::NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
                    // Touch every captured handle so the closure owns them; the
                    // handler runs once on GPU completion, then Metal releases
                    // the block and these handles drop.
                    let _ = (&res, &pins, &tables, &alloc4, &queue4, &cb_keep);
                },
            );
            unsafe {
                opts.addFeedbackHandler(RcBlock::as_ptr(&block) as _);
            }
            let mut cb_array = [cb_nn];
            unsafe {
                self.queue4.commit_count_options(
                    std::ptr::NonNull::from(&mut cb_array[0]),
                    1,
                    &opts,
                );
            }
            // Drop our `block` handle: Metal retained it in `addFeedbackHandler`
            // and releases it after firing, dropping the captured resources.
        }
    }
}

#[cfg(test)]
mod tests {
    use objc2_metal::MTLDevice as _;

    use super::holds_beside;

    /// The device keeps a store it has room for resident, its command buffer reporting no fault,
    /// and the store and its heap are released before the answer returns.
    #[test]
    fn a_store_the_device_has_room_for_is_held_then_released() {
        let Some(device) = crate::detect_device().map(|d| d.device) else {
            eprintln!("skipping: no Metal 4 GPU");
            return;
        };
        let store = 64 << 20;
        let before = device.currentAllocatedSize();
        assert_eq!(holds_beside(&device, &[], store), Ok(()));
        let after = device.currentAllocatedSize();
        assert!(
            after < before + store,
            "{after} bytes allocated after the probe, {before} before it"
        );
    }
}
