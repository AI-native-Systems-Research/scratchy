// SPDX-License-Identifier: Apache-2.0
//! ⭐ EACH GATHER OF A KERNEL PARAMETER'S ROWS, RECORDED ([`Module::gathered_tables`]).
//!
//! A `tt.descriptor_gather` reads rows of the table its descriptor describes; when that descriptor
//! is made over one of the kernel's parameters, the parameter's position, the rows the gather reads
//! and their element type are what a binder needs to know how its table is gathered. Recorded once
//! here, after every pass that reshapes a gather (the column-block split, the index spill) and
//! before the descriptors are lowered.

use crate::ir::*;
use crate::{Refusal, Result};

const PASS: &str = "record_gathered_tables";

/// Record every gather of a parameter's rows in `module`'s one kernel.
pub fn run(module: &mut Module) -> Result<()> {
    let params: Vec<Ssa> = module
        .ops
        .iter()
        .filter(|o| o.kind == OpKind::TtFunc)
        .flat_map(|f| f.regions.first().map(|r| r.args.iter().map(|(v, _)| *v)))
        .flatten()
        .collect();
    let ops = module.ops_deep();
    let table_of = |d: Ssa| {
        ops.iter()
            .find(|o| o.kind == OpKind::TtMakeTensorDescriptor && o.results.first() == Some(&d))
            .and_then(|o| o.operands.first())
            .and_then(|base| params.iter().position(|p| p == base))
    };
    let mut tables = Vec::new();
    for g in ops.iter().filter(|o| o.kind == OpKind::TtDescriptorGather) {
        // A gather through a descriptor made over no parameter reads no kernel table.
        let Some(param) = g.operands.first().and_then(|&d| table_of(d)) else {
            continue;
        };
        let refuse = |what: &str| {
            Refusal::new(
                PASS,
                format!("the gather of parameter {param}'s rows states {what}"),
            )
        };
        let ty = g
            .result_types
            .first()
            .ok_or_else(|| refuse("no result type"))?;
        let rows = ty
            .dims()
            .and_then(|d| d.first().copied())
            .ok_or_else(|| refuse("no row extent"))?;
        tables.push(GatheredTable {
            param,
            rows: u32::try_from(rows).map_err(|_| refuse(&format!("{rows} rows")))?,
            elem: ty.elem().ok_or_else(|| refuse("no element type"))?,
        });
    }
    module.gathered_tables = tables;
    Ok(())
}
