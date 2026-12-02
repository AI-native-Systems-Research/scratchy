// Copyright 2025 The Torch-Spyre Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License").
//
//! Grid metadata and the handler-facing execution environment — port of the
//! `GridExecutor` coordinate logic from `ktir_emulator/grid.py` plus `ExecutionEnv`
//! from `dialects/registry.py`.
//!
//! `GridExecutor` here holds grid shape + coordinate transforms only; the
//! per-core `CoreContext`s and the comm scheduler live in the interpreter
//! driver, which keeps grid metadata and mutable core state un-aliased (avoiding
//! the borrow fight the design notes flagged). `ExecutionEnv` carries the
//! shared, read-only resources a handler needs: the dispatch table (to run
//! nested regions) and grid metadata.

use std::cell::RefCell;

use crate::dialects::Dispatch;
use crate::dtypes::DType;
use crate::latency::LatencyTracker;

/// Grid shape and linear<->(x,y,z) transforms. Mirrors `GridExecutor`'s
/// `_linear_to_grid` / `_grid_to_linear`.
pub struct GridExecutor {
    pub grid_shape: (usize, usize, usize),
    pub num_cores: usize,
}

impl GridExecutor {
    pub fn new(grid_shape: (usize, usize, usize)) -> Self {
        let (nx, ny, nz) = grid_shape;
        GridExecutor {
            grid_shape,
            num_cores: nx * ny * nz,
        }
    }

    /// Linear core id -> (x, y, z). Mirrors `_linear_to_grid`.
    pub fn linear_to_grid(&self, core_id: usize) -> (usize, usize, usize) {
        let (nx, ny, _nz) = self.grid_shape;
        let z = core_id / (nx * ny);
        let rem = core_id % (nx * ny);
        (rem % nx, rem / nx, z)
    }

    /// (x, y, z) -> linear core id. Mirrors `_grid_to_linear`.
    pub fn grid_to_linear(&self, x: usize, y: usize, z: usize) -> usize {
        let (nx, ny, _nz) = self.grid_shape;
        z * (nx * ny) + y * nx + x
    }

    /// Core ids matching `(x, y, z)`, where `-1` in any axis means "all in that
    /// dimension" (wildcard). Mirrors `get_cores_in_group`.
    pub fn cores_in_group(&self, group: (i64, i64, i64)) -> Vec<usize> {
        let (tx, ty, tz) = group;
        (0..self.num_cores)
            .filter(|&core_id| {
                let (x, y, z) = self.linear_to_grid(core_id);
                (tx == -1 || x as i64 == tx)
                    && (ty == -1 || y as i64 == ty)
                    && (tz == -1 || z as i64 == tz)
            })
            .collect()
    }
}

/// WHICH widen semantics a run's `arith.extf` f16→f32 applies — the vendor
/// oracle's IEEE relabel, or the card's lane-permuted `dl16tofp32`.
///
/// The choice needs no per-convert set, by the bake's own laws: the bake maps
/// (ArithExtf, F16→F32) 1:1 to `dl16tofp32` and (ArithTruncf, F32→F16) to
/// `fp32todl16` (`ktir_superdsc`'s `convert_kind_of`), whose const-table rows
/// state each output's lane permutation, and a device op permutes positions
/// whatever its operand holds — so on the card EVERY such convert of a baked
/// program permutes, unconditionally, and the bake's arrangement solve stages
/// every table its readers need permuted. The set is "all of them" for a baked
/// program and "none" for a raw IRFunction. The only fact the emulator needs is WHICH KIND of program is
/// running, and the entry points state it: [`ConvertModel::Card`] is armed only
/// by the pinned comm-scheduler entry (the resident's fused segments of baked
/// bundles); every other run — the direct-dispatch paths and a raw IRFunction
/// (triton-numeric's conformance suite) — stays [`ConvertModel::Ieee`], the
/// vendor oracle's own semantics.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ConvertModel {
    /// IEEE widen: value-exact relabel, no lane permutation. The default.
    #[default]
    Ieee,
    /// The card's `dl16tofp32`: value-exact but LANE-PERMUTED output, read from
    /// the same const table the bake reads (`element_arrangement`).
    Card,
}

impl ConvertModel {
    /// Whether a `from` → `to` `arith.extf` writes LANE-PERMUTED output under
    /// this model: only the card's f16→f32 (the pair the bake maps 1:1 to
    /// `dl16tofp32`), with the arrangement read from the same device-facts
    /// table the bake reads (`ktir_core::ddl_binds`, keyed by the typed
    /// `DeviceOp`) — no row, or a `Standard` row, permutes nothing.
    ///
    /// The ONE decision: a widen runs either on the interpreter (`extf`) or inside
    /// a fused Metal map window, and both ask here, so the two paths a window can
    /// take cannot disagree on which widens permute.
    pub fn widen_staggers(self, from: Option<DType>, to: Option<DType>) -> bool {
        // The emulator's ONE entry into the table: it consumes the generation
        // the bake baked for, it does not choose one — `Baked` is named here
        // alone, and the consult itself is generic over `G` below.
        self.widen_staggers_for_generation::<ktir_core::ddl_binds::Baked>(from, to)
    }

    /// The consult, generic over the generation `G` — the same reader shape
    /// the bake's readers take (`legalize_types::run`, `staggered_sources`);
    /// the entry above chooses the baked generation once.
    pub fn widen_staggers_for_generation<G: ktir_core::ddl_binds::DeviceGen>(
        self,
        from: Option<DType>,
        to: Option<DType>,
    ) -> bool {
        from == Some(DType::F16)
            && self.convert_arrangement_for_generation::<G>(from, to)
                == ktir_core::ddl_binds::ElementArrangement::Dl16ToFp32
    }

    /// The arrangement a `from` → `to` float convert writes under this model: the card's f16→f32
    /// (`dl16tofp32`) and f32→f16 (`fp32todl16`) — the pairs the bake maps 1:1 to those device
    /// ops — write their table rows' arrangement; every other convert, and every convert under
    /// [`ConvertModel::Ieee`], permutes nothing.
    pub fn convert_arrangement(
        self,
        from: Option<DType>,
        to: Option<DType>,
    ) -> ktir_core::ddl_binds::ElementArrangement {
        self.convert_arrangement_for_generation::<ktir_core::ddl_binds::Baked>(from, to)
    }

    /// [`Self::convert_arrangement`], generic over the generation `G`.
    pub fn convert_arrangement_for_generation<G: ktir_core::ddl_binds::DeviceGen>(
        self,
        from: Option<DType>,
        to: Option<DType>,
    ) -> ktir_core::ddl_binds::ElementArrangement {
        use ktir_core::ddl_binds::{DeviceOp, ElementArrangement, output_arrangement};
        match (self, from, to) {
            (ConvertModel::Card, Some(DType::F16), Some(DType::F32)) => {
                output_arrangement::<G>(DeviceOp::Dl16ToFp32)
            }
            (ConvertModel::Card, Some(DType::F32), Some(DType::F16)) => {
                output_arrangement::<G>(DeviceOp::Fp32ToDl16)
            }
            _ => ElementArrangement::Standard,
        }
    }
}

/// Resources passed to every handler. Mirrors `ExecutionEnv`. Borrows the
/// dispatch table (handlers run nested regions through it) and grid metadata.
///
/// `tracker` is the optional latency tracker: when set, `execute_op` records
/// each op's cost as it runs — and because the same `env` flows into handlers'
/// `execute_region` calls, region-nested ops are metered too (matching the
/// Python interpreter, where `_execute_op` always consults `self._latency_tracker`).
/// `RefCell` because the env is shared `&` across the call tree but the tracker
/// mutates; the interpreter is single-threaded/cooperative so no lock is needed.
pub struct ExecutionEnv<'a> {
    pub dispatch: &'a Dispatch,
    pub grid: &'a GridExecutor,
    pub tracker: Option<&'a RefCell<LatencyTracker>>,
    /// SSA results whose pointwise f16 landing is the card's DLF16 grid — the
    /// rmsnorm scalar chain's sticks (the square, the `·INV_D` mean, the `+ eps`),
    /// collected by `comm_sched::rmsnorm_scalar_sticks` on the paths that model
    /// the card (the resident segment loop and the compute-tile dataflow). `None`
    /// on every direct-dispatch path — the port conformance suite and the unit
    /// harnesses — which keeps those on `Tile::compute`'s IEEE grid, the vendor
    /// oracle's own semantics.
    pub dlf16_sticks: Option<&'a std::collections::HashSet<crate::ir::Ssa>>,
    /// Which widen semantics this run's f16→f32 extfs apply (see the enum's
    /// doc for why a mode, not a set, is the whole fact).
    pub convert_model: ConvertModel,
}

impl<'a> ExecutionEnv<'a> {
    /// Env with latency tracking disabled (the common case).
    pub fn new(dispatch: &'a Dispatch, grid: &'a GridExecutor) -> Self {
        ExecutionEnv {
            dispatch,
            grid,
            tracker: None,
            dlf16_sticks: None,
            convert_model: ConvertModel::Ieee,
        }
    }

    /// Env that records per-op latency into `tracker`.
    pub fn with_tracker(
        dispatch: &'a Dispatch,
        grid: &'a GridExecutor,
        tracker: &'a RefCell<LatencyTracker>,
    ) -> Self {
        ExecutionEnv {
            dispatch,
            grid,
            tracker: Some(tracker),
            dlf16_sticks: None,
            convert_model: ConvertModel::Ieee,
        }
    }

    /// Arm the DLF16 landing set (see the field's doc). Consumes and returns the
    /// env so it chains after `new`/`with_tracker`; the set must outlive the env.
    pub fn with_dlf16_sticks(
        mut self,
        sticks: &'a std::collections::HashSet<crate::ir::Ssa>,
    ) -> Self {
        self.dlf16_sticks = Some(sticks);
        self
    }

    /// Arm the widen model (see [`ConvertModel`]). Consumes and returns the env
    /// so it chains after `new`/`with_tracker`.
    pub fn with_convert_model(mut self, model: ConvertModel) -> Self {
        self.convert_model = model;
        self
    }

    /// Does THIS op's result land on the card's DLF16 grid? True only on the
    /// card-modeling paths, and only for the op whose result the scalar-chain
    /// walk collected. Handlers pair this with their own dtype gate — an f32-typed
    /// result never lands DLF16 (the 32-bit mode is f32 on card).
    pub fn lands_dlf16(&self, op: &crate::ir::Operation) -> bool {
        op.result.is_some_and(|r| self.lands_dlf16_value(r))
    }

    /// The value-level form of [`Self::lands_dlf16`]: does THIS SSA — some op's
    /// result — land on the DLF16 grid? The fused map window's GPU landing asks
    /// this for its single LIVE-OUT, because the window replaces the trigger
    /// op's interpreter execution and must replace its landing grid with it: a
    /// live-out the scalar-chain walk collected (a norm's square over prefill
    /// rows) overflows IEEE f16 exactly where DLF16's 2³³ headroom holds it.
    pub fn lands_dlf16_value(&self, result: crate::ir::Ssa) -> bool {
        self.dlf16_sticks.is_some_and(|s| s.contains(&result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_grid_roundtrip() {
        let g = GridExecutor::new((4, 2, 3));
        assert_eq!(g.num_cores, 24);
        for id in 0..g.num_cores {
            let (x, y, z) = g.linear_to_grid(id);
            assert_eq!(g.grid_to_linear(x, y, z), id);
        }
    }
}
