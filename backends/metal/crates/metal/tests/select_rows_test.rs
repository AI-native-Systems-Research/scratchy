// SPDX-License-Identifier: Apache-2.0
//! `select_rows`: each op copies the variant its selector names — variants a stride apart,
//! overlapping where the stride is shorter than the copy — from a staged table or a device buffer,
//! to its destination at its offset; ops of one dispatch pick independently, and a selector past
//! its variants takes the last. GPU test — run with
//! `--test-threads=1` (standing rule).

mod common;

use objc2_metal::{MTLBuffer as _, MTLSize};
use scratchy_target_metal::aot::baked_build;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::kernel_bindings::{SelectRows, sym};
use scratchy_target_metal::mtl4_dispatch::{
    Mtl4DispatchBatch, StepTable, read_slice, shared_slice, shared_zeroed,
};
use scratchy_target_metal::off_tape::{Key, OffTapePipeline};
use scratchy_target_metal::select_rows::{
    DeviceSpan, Pick, SelectFrom, SelectInto, SelectOp, Selections, encode_select_rows,
};
use scratchy_target_metal::specialized_pipeline_cache::{PipelineKey, SpecializedPipelineCache};

#[test]
fn select_rows_copies_the_variant_each_selector_names() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let cache = SpecializedPipelineCache::new(device.clone(), &[]).expect("pipeline cache");
    let pso = baked_build(
        &cache,
        &PipelineKey::new("select_rows", "select_rows", Vec::new()),
    )
    .expect("select_rows");

    // Selectors, as an earlier command buffer leaves them: sequence 0 kept 2, sequence 1 kept 1.
    let selectors = shared_slice(&device, &[2u32, 1]);
    // An earlier step's outputs: its rows' tokens, and its drafts.
    let tokens = shared_slice(&device, &[300u32, 301, 302, 303]);
    let drafts = shared_slice(&device, &[400u32, 401]);
    let dsts: Vec<_> = (0..5).map(|_| shared_zeroed(&device, 64)).collect();
    let pick =
        |stride: usize, len: usize, selector: usize, variants: usize, to: usize, at: usize| Pick {
            stride: stride.into(),
            len: len.into(),
            selector: DeviceSpan::word(&selectors, selector.into()),
            variants: variants.into(),
            to: SelectInto::Buffer(dsts[to].clone()),
            at: at.into(),
        };
    let table = |words: std::ops::Range<u32>| {
        move |out: &mut [u32]| (out.iter_mut().zip(words)).for_each(|(o, w)| *o = w)
    };
    let mut selections = Selections::default();
    // Three variants of four words.
    selections.table(table(100..112), pick(4, 4, 0, 3, 0, 0));
    // A window over five two-word rows, three rows a copy, 8 bytes into its destination.
    selections.table(table(200..210), pick(2, 6, 4, 3, 1, 8));
    // The token at the row sequence 0 kept up to, from row 1 on.
    selections.device(&tokens, 4.into(), pick(1, 1, 0, 3, 2, 0));
    // The drafts whole: stride 0.
    selections.device(&drafts, 0.into(), pick(0, 2, 4, 1, 3, 4));
    // Sequence 0's selector (2) past two variants of two words: the last, variant 1.
    selections.table(table(500..504), pick(2, 2, 0, 2, 4, 0));
    // The staged region: the ops, then the tables, one run.
    let ops_bytes = selections.iter().count() * size_of::<SelectOp>();
    let mut region = vec![0u8; ops_bytes];
    region.extend(selections.words().iter().flat_map(|w| w.to_le_bytes()));
    let ops: Vec<SelectOp> = (selections.iter())
        .map(|s| {
            let SelectInto::Buffer(to) = &s.pick.to else {
                unreachable!("the test's selections land in buffers");
            };
            let src_at = match &s.source {
                SelectFrom::Table(words) => ops_bytes + 4 * words.start,
                SelectFrom::Device(_) => 0,
            };
            SelectOp::new(src_at, s, &s.lands(to))
        })
        .collect();
    for (i, op) in ops.iter().enumerate() {
        let at = i * size_of::<SelectOp>();
        region[at..at + size_of::<SelectOp>()].copy_from_slice(&op.bytes());
    }
    let region = shared_slice(&device, &region);
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    // Bound past the kernel's two so the buffers its ops address are resident.
    let mut bufs = vec![&region, &region, &selectors, &tokens, &drafts];
    bufs.extend(dsts.iter());
    if !common::dispatch_threadgroups(&device, &pso, &bufs, size(ops.len()), size(64)) {
        return;
    }
    let read = |i: usize, n| read_slice::<u32>(&dsts[i], n);
    assert_eq!(read(0, 4), [108, 109, 110, 111], "variant 2 of 3");
    assert_eq!(
        read(1, 8),
        [0, 0, 202, 203, 204, 205, 206, 207],
        "rows 1-3 of the window, past the op's offset"
    );
    assert_eq!(read(2, 1), [303], "row 1 + 2 of the earlier step's tokens");
    assert_eq!(
        read(3, 3),
        [0, 400, 401],
        "the drafts, past the op's offset"
    );
    assert_eq!(
        read(4, 2),
        [502, 503],
        "a selector past its variants takes the last"
    );
}

/// One argument table, bound again between the dispatches of one command buffer, feeds each
/// dispatch the bindings it had when it was encoded: Metal snapshots a table at each dispatch, which
/// every kernel-owned table ([`StepTable`]) relies on — an MTP head's argmax a pass, a K-step
/// chain's argmax a step, a vocabulary suffix's matvec and argmax a pass, all through one table in
/// one command buffer. Three selections, each in a region of its own and landing in a destination
/// of its own, through one table: were the table read when the command buffer runs instead, every
/// dispatch would run the last region's op, and the first two destinations would stay zero.
#[test]
fn one_table_rebound_between_dispatches_feeds_each_its_own() {
    let Some(di) = detect_device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = di.device.clone();
    let key = Key::<SelectRows> {
        symbol: sym::SelectRows::SELECT_ROWS,
        constants: Vec::new(),
    };
    let kernel = key.bake();
    let pso = OffTapePipeline::new(&device, &kernel).expect("select_rows");
    let selector = shared_slice(&device, &[0u32]);
    let words = |i: u32| [100 * (i + 1), 100 * (i + 1) + 1];
    let dsts: Vec<_> = (0..3).map(|_| shared_zeroed(&device, 16)).collect();
    // Each region: its op, then its table.
    let regions: Vec<_> = (dsts.iter().zip(0u32..))
        .map(|(dst, i)| {
            let mut selections = Selections::default();
            let pick = Pick {
                stride: 0.into(),
                len: 2.into(),
                selector: DeviceSpan::word(&selector, 0.into()),
                variants: 1.into(),
                to: SelectInto::Buffer(dst.clone()),
                at: 0.into(),
            };
            selections.table(|out| out.copy_from_slice(&words(i)), pick);
            let selection = selections.iter().next().expect("one selection");
            let op = SelectOp::new(size_of::<SelectOp>(), selection, &selection.lands(dst));
            let mut region = op.bytes().to_vec();
            region.extend(words(i).iter().flat_map(|w| w.to_le_bytes()));
            shared_slice(&device, &region)
        })
        .collect();
    let Some(batch) = Mtl4DispatchBatch::begin(&device) else {
        return;
    };
    let _pins: Vec<_> = (regions.iter().chain(&dsts).chain([&selector]))
        .map(|b| batch.residency().pin(b.clone()))
        .collect();
    let mut table = StepTable::new(&device).expect("argument table");
    for region in &regions {
        let at = region.gpuAddress();
        encode_select_rows(&pso, &mut table, batch.encoder(), (at, at), 1);
    }
    batch.commit(true);
    for (dst, i) in dsts.iter().zip(0u32..) {
        assert_eq!(
            read_slice::<u32>(dst, 2),
            words(i),
            "dispatch {i} ran with its own bindings"
        );
    }
}
