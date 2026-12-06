// SPDX-License-Identifier: Apache-2.0
//! ⭐ A SELECT ON A LANE-RAMP COMPARE THAT HOLDS AT EVERY LANE, OR AT NONE, IS ONE OF ITS
//! OPERANDS.
//!
//! `where(arange(0, n)[None, :] < c, a, b)` compares compile-time constants: the lanes `0..n` and
//! the constant `c`. When the compare holds at every lane the select is `a`; at none, `b`. The
//! select's readers read that operand, and the compare is left with no reader. Any other compare —
//! a mask true at some lanes and not others, a compare of a computed value — is left as it is.
//!
//! It runs while the ramp is still `tt.make_range` ([`super::lane_ramp`]), before
//! [`super::stage_lane_ramps`] makes it a load.

use std::collections::HashMap;

use crate::Result;
use crate::ir::*;
use crate::passes::walk;

/// Fold every select whose condition is a lane-ramp compare that holds uniformly.
pub fn run(module: &mut Module) -> Result<()> {
    let found: Vec<(Ssa, Ssa, Ssa)> = {
        let ops: Vec<&Op> = walk::paths(module)
            .iter()
            .filter_map(|p| walk::at(module, p))
            .collect();
        let def: HashMap<Ssa, &Op> = ops
            .iter()
            .flat_map(|o| o.results.iter().map(move |r| (*r, *o)))
            .collect();
        let op = |v: Ssa| def.get(&v).copied();
        ops.iter()
            .filter(|o| o.kind == OpKind::ArithSelect)
            .filter_map(|s| {
                let [cond, t, f] = s.operands[..] else {
                    return None;
                };
                let (holds, compare) = uniform(&op, cond)?;
                Some((s.results[0], if holds { t } else { f }, compare))
            })
            .collect()
    };
    if found.is_empty() {
        return Ok(());
    }
    let folds: HashMap<Ssa, Ssa> = found.iter().map(|&(s, to, _)| (s, to)).collect();
    walk::replace_all_uses_many(module, &folds);
    // DCE takes the selects nothing reads now. Their compares are then unread too, but
    // `arith.cmpf` rides `Other`, which DCE keeps as a root, so they are erased here, and DCE then
    // takes what they read.
    super::canonicalize::dce(module);
    let used = walk::used_values(module);
    let compares: std::collections::HashSet<Ssa> = found.iter().map(|&(_, _, c)| c).collect();
    let unread: Vec<walk::OpPath> = walk::paths(module)
        .into_iter()
        .filter(|p| {
            walk::at(module, p).is_some_and(|o| {
                o.results
                    .iter()
                    .all(|r| compares.contains(r) && !used.contains(r))
                    && !o.results.is_empty()
            })
        })
        .collect();
    walk::erase_many(module, &unread);
    super::canonicalize::dce(module);
    Ok(())
}

/// Whether the condition `v` — a compare of the float ramp `0..n` against a splat constant,
/// spread down the rows or not — holds at every lane (`true`) or at none (`false`), and the
/// compare.
fn uniform<'m>(op: &impl Fn(Ssa) -> Option<&'m Op>, v: Ssa) -> Option<(bool, Ssa)> {
    let v = match op(v).filter(|o| o.kind == OpKind::TtBroadcast) {
        Some(b) => b.operands[0],
        None => v,
    };
    let c = op(v).filter(|o| o.kind == OpKind::Other("arith.cmpf".into()))?;
    let Some(Attr::Str(pred)) = c.attr(&AttrKey::Predicate) else {
        return None;
    };
    let [a, b] = c.operands[..] else { return None };
    let splat = |s: Ssa| match op(s)
        .filter(|o| o.kind == OpKind::ArithConstant)?
        .attr(&AttrKey::Value)?
    {
        Attr::SplatFloat(bits) => Some(bits.as_f64()),
        _ => None,
    };
    // A widening of the ramp is the ramp: its values are exact in every float type.
    let ramp = |s: Ssa| {
        let s = match op(s).filter(|o| o.kind == OpKind::ArithExtf) {
            Some(w) => w.operands[0],
            None => s,
        };
        super::lane_ramp::float_ramp(op, s)
    };
    // The ramp on the left: `lane <pred> k`; on the right, the predicate read mirrored.
    let (n, k, mirrored) = match (ramp(a), ramp(b)) {
        (Some(n), None) => (n, splat(b)?, false),
        (None, Some(n)) => (n, splat(a)?, true),
        _ => return None,
    };
    let at = |lane: f64| -> Option<bool> {
        let (x, y) = if mirrored { (k, lane) } else { (lane, k) };
        Some(match pred.as_str() {
            "olt" => x < y,
            "ole" => x <= y,
            "ogt" => x > y,
            "oge" => x >= y,
            "oeq" => x == y,
            "one" => x != y && !x.is_nan() && !y.is_nan(),
            _ => return None,
        })
    };
    let first = at(0.0)?;
    (0..n)
        .map(|l| at(l as f64))
        .all(|h| h == Some(first))
        .then_some((first, v))
}
