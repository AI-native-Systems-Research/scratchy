// SPDX-License-Identifier: Apache-2.0
//! The lane ramp as a program states it: `tl.arange(0, n)[None, :]` cast to a float,
//! `arith.sitofp(tt.expand_dims(tt.make_range {start = 0, end = n}, axis = 0))` — the values
//! `0..n` along the last axis. The one recognizer every pass that reads a ramp's values shares,
//! for as long as the ramp is still `tt.make_range` (before [`super::stage_lane_ramps`]).

use crate::ir::*;

/// `n` when `v` is the float ramp `0..n` along the last axis; `def` resolves a value to the op
/// defining it.
pub fn float_ramp<'m>(def: impl Fn(Ssa) -> Option<&'m Op>, v: Ssa) -> Option<i64> {
    let cast = def(v).filter(|o| o.kind == OpKind::ArithSitofp)?;
    let e = def(cast.operands[0]).filter(|o| o.kind == OpKind::TtExpandDims)?;
    let r = def(e.operands[0]).filter(|o| o.kind == OpKind::TtMakeRange)?;
    let at = |k: &str| r.attr(&AttrKey::Other(k.into())).and_then(Attr::as_int);
    (e.attr(&AttrKey::Axis) == Some(&Attr::Int(0)) && at("start") == Some(0))
        .then(|| at("end"))
        .flatten()
}
