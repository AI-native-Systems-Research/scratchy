// SPDX-License-Identifier: Apache-2.0
//! `ktdp.topk_values` / `ktdp.topk_indices` — each row's `k` largest along the operand's last
//! axis, descending, ties to the lower lane: the device top-k pair's order (`topk.ddl`, measured
//! element-exact on the card, `topk_probe` 2026-12-03), `k` the result's last extent. The indices
//! are held in the operand's element type, as the pair holds them.

use super::{Dispatch, LatencyCategory};
use crate::attrkey::AttrKey;
use crate::context::CoreContext;
use crate::env::ExecutionEnv;
use crate::ir::{Attr, Operation, Value};
use crate::opkind::OpKind;
use crate::tile::Tile;

pub fn register(d: &mut Dispatch) {
    d.register(
        OpKind::KtdpTopkValues,
        LatencyCategory::ComputeFloat,
        |o, c, e| topk(o, c, e, Member::Values),
    );
    d.register(
        OpKind::KtdpTopkIndices,
        LatencyCategory::ComputeFloat,
        |o, c, e| topk(o, c, e, Member::Indices),
    );
    d.register(
        OpKind::KtdpKeepByIndex,
        LatencyCategory::ComputeFloat,
        keep_by_index,
    );
}

/// `ktdp.keep_by_index(%v, %i) {value = fill}` — each row of `v` at the lanes its row of `i` names,
/// `fill` at every other lane: the device's `keepbyindex` (`keep_probe`, element-exact on the
/// card). The lanes are the integers `ktdp.topk_indices` holds in its element type.
fn keep_by_index(
    op: &Operation,
    ctx: &mut CoreContext,
    _env: &ExecutionEnv,
) -> Result<Option<Value>, String> {
    let tile = |at: usize| match ctx.get_value(op.operands[at]) {
        Ok(Value::Tile(t)) => Ok(t.clone()),
        other => Err(format!(
            "ktdp.keep_by_index: operand {at} is {other:?}, not a tile"
        )),
    };
    let (v, i) = (tile(0)?, tile(1)?);
    let fill = match op.attr(AttrKey::Value) {
        Some(Attr::Float(f)) => *f as f32,
        other => {
            return Err(format!(
                "ktdp.keep_by_index: the fill is {other:?}, not a float"
            ));
        }
    };
    let (&[rows, n], &[i_rows, k]) = (&v.shape[..], &i.shape[..]) else {
        return Err(format!(
            "ktdp.keep_by_index: rank-2 rows of values and of lanes, got {:?} and {:?}",
            v.shape, i.shape
        ));
    };
    if i_rows != rows {
        return Err(format!(
            "ktdp.keep_by_index: {rows} rows of values against {i_rows} rows of lanes"
        ));
    }
    let (vals, lanes) = (v.as_f32(), i.as_f32());
    let mut data = vec![fill; rows * n];
    for r in 0..rows {
        for &l in &lanes[r * k..(r + 1) * k] {
            let lane = l as usize;
            if l < 0.0 || l.fract() != 0.0 || lane >= n {
                return Err(format!("ktdp.keep_by_index: row {r} names lane {l} of {n}"));
            }
            data[r * n + lane] = vals[r * n + lane];
        }
    }
    Ok(Some(Value::Tile(Tile::from_decoded(
        data,
        v.dtype,
        vec![rows, n],
        None,
        None,
    ))))
}

#[derive(Clone, Copy)]
enum Member {
    Values,
    Indices,
}

fn topk(
    op: &Operation,
    ctx: &mut CoreContext,
    _env: &ExecutionEnv,
    member: Member,
) -> Result<Option<Value>, String> {
    let inp = match ctx.get_value(op.operands[0])? {
        Value::Tile(t) => t.clone(),
        other => return Err(format!("ktdp.topk: the operand is {other:?}, not a tile")),
    };
    let dims = op
        .result_type
        .and_then(|t| t.dims())
        .ok_or("ktdp.topk: the result is not a ranked tensor")?;
    let (&[rows, n], &[r_out, k]) = (&inp.shape[..], dims) else {
        return Err(format!(
            "ktdp.topk: a rank-2 row tile in and out, got {:?} -> {dims:?}",
            inp.shape
        ));
    };
    let k = usize::try_from(k).map_err(|_| format!("ktdp.topk: {k} slots"))?;
    if usize::try_from(r_out).ok() != Some(rows) || k > n {
        return Err(format!(
            "ktdp.topk: {rows} rows of {n} candidates cannot give {r_out} rows of {k} slots"
        ));
    }
    let x = inp.as_f32();
    let mut data = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let row = &x[r * n..(r + 1) * n];
        let mut lanes: Vec<usize> = (0..n).collect();
        // Descending by value; a stable sort keeps the lower lane first among equals.
        lanes.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        data.extend(lanes[..k].iter().map(|&l| match member {
            Member::Values => row[l],
            Member::Indices => l as f32,
        }));
    }
    // The values are the operand's own and the lanes are integers the operand's type holds
    // exactly (the fold admits fp16, exact below 2048), so nothing is rounded.
    Ok(Some(Value::Tile(Tile::from_decoded(
        data,
        inp.dtype,
        vec![rows, k],
        None,
        None,
    ))))
}
