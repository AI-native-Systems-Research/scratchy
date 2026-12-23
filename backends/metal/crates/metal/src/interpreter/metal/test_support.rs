// SPDX-License-Identifier: Apache-2.0
//! Fixtures the interpreter's pool and worker tests share: placeholder buffers, zero-filled
//! weights and runtime bindings, enough to bake and record a synthetic tape.

use scratchy_tensors::{DType, DeviceAllocator, GpuTensor};

use super::__re::{Buffer, Device, MTLDevice, MTLResourceOptions};
use super::runtime::RuntimeBindings;
use crate::{MetalAllocator, MetalHome};

/// A `StorageModeShared` buffer of `bytes` bytes (at least one).
pub(crate) fn alloc(device: &Device, bytes: u64) -> Buffer {
    device
        .newBufferWithLength_options(bytes.max(1) as usize, MTLResourceOptions::StorageModeShared)
        .expect("newBuffer")
}

/// A zero-filled f16 weight of `shape`, uploaded through `allocator` so it maps the tensor back
/// to its `(MTLBuffer, offset)` when the tapes' sources resolve.
pub(crate) fn zeroed_f16(allocator: &mut MetalAllocator, shape: &[usize]) -> GpuTensor<MetalHome> {
    let bytes = vec![0u8; shape.iter().product::<usize>() * 2];
    let placed = unsafe {
        allocator
            .alloc_and_copy_host(bytes.as_ptr(), bytes.len())
            .expect("test weight alloc")
    };
    unsafe { GpuTensor::placed(placed, shape, DType::F16) }
}

/// Runtime bindings of placeholder buffers, `num_layers` KV layers deep.
pub(crate) fn empty_runtime(device: &Device, num_layers: usize) -> RuntimeBindings {
    RuntimeBindings {
        input_ids: alloc(device, 16),
        positions: alloc(device, 16),
        slot_mappings: vec![alloc(device, 16)],
        cu_seqlens_q: alloc(device, 16),
        seq_used_k: alloc(device, 16),
        span_ids: alloc(device, 16),
        block_tables: vec![alloc(device, 16)],
        layer_to_group: Vec::new(),
        kv_cache_k: (0..num_layers).map(|_| alloc(device, 16)).collect(),
        kv_cache_v: (0..num_layers).map(|_| alloc(device, 16)).collect(),
        block_unrotated_flags: (0..num_layers).map(|_| alloc(device, 16)).collect(),
        int8: None,
        num_tokens_u32: alloc(device, 4),
        num_sample_rows_u32: alloc(device, 4),
        sample_indices: alloc(device, 16),
        gdn_state_conv: ::std::vec::Vec::new(),
        gdn_state_ssm: ::std::vec::Vec::new(),
        gdn_lanes_conv: ::std::vec::Vec::new(),
        gdn_lanes_ssm: ::std::vec::Vec::new(),
        gdn_state_indices: alloc(device, 16),
        gdn_is_fresh: alloc(device, 16),
        vision_rope_freqs: alloc(device, 16),
        pixels: alloc(device, 16),
        vision_pos_embeds: alloc(device, 16),
        target_hidden: alloc(device, 16),
        mm_embeds: alloc(device, 16),
        mm_dst_rows: alloc(device, 16),
        mrope_cos_sin: alloc(device, 16),
        vision_cu_seqlens_full: alloc(device, 16),
        vision_cu_seqlens_window: alloc(device, 16),
        vision_window_index: alloc(device, 16),
        vision_reverse_indices: alloc(device, 16),
        vision_position_ids: alloc(device, 16),
        draft_capture: alloc(device, 16),
        draft: None,
        written: Default::default(),
    }
}
