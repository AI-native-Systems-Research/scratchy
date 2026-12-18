// SPDX-License-Identifier: Apache-2.0
//! A row program's words, read off its region's TTIR ([`scratchy_subtile::ttir_region`]): each
//! op of the region's kernel is one row of [`ROW_ABI`], found by the op, the library function it
//! calls and its operands' modes. A word's result takes the next register, so registers number
//! as the region loads and computes; every other row carries a value to the words that read it.

use std::collections::HashMap;

use scratchy_subtile::ttir_region::{LibFn, RegionKernel, RegionParam};
use scratchy_target_metal::op_abi::{ROW_ABI, RowAct, RowMode, RowOpcode};
use scratchy_target_metal::tape::step::{self as st, RowInstr};
use scratchy_ttir::op::TtOp;
use scratchy_ttir::{Attr, Op, ValueId};

use crate::steps_from_tape::Refused;

/// What a value holds: a parameter (a pointer, its descriptor, a gain or scalar weight read in
/// place), a register, or a constant (its float, when a float's).
#[derive(Clone, Copy, Debug)]
enum Held {
    Param(RegionParam),
    Reg(u8),
    Imm(Option<f32>),
}

/// The words of `k`'s region, in order, under the row program's instruction and register limits.
pub(crate) fn words(k: &RegionKernel) -> Result<Vec<RowInstr>, Refused> {
    let kernel = k.kernel().ok_or(Refused::NoRowWord(Some(TtOp::Func)))?;
    let block = (kernel.body.blocks.first()).ok_or(Refused::NoRowWord(Some(TtOp::Func)))?;
    let mut held: HashMap<ValueId, (RowMode, Held)> = (block.args.iter().copied())
        .zip(k.sig.ptrs())
        .map(|(v, p)| (v, (RowMode::Ptr(p.role()), Held::Param(p))))
        .collect();
    let (mut instrs, mut next) = (Vec::new(), 0u8);
    for op in &block.ops {
        let t = TtOp::of(op).ok_or(Refused::NoRowWord(None))?;
        let operands = (op.operands.iter())
            .map(|v| held.get(v).copied().ok_or(Refused::NoRowWord(Some(t))))
            .collect::<Result<Vec<_>, _>>()?;
        if t != TtOp::Truncf && operands.iter().any(|&(m, _)| m == RowMode::Rounded) {
            return Err(Refused::RoundedRead(t));
        }
        let modes: Vec<RowMode> = operands.iter().map(|&(m, _)| m).collect();
        let callee = LibFn::of(op);
        let row = ROW_ABI
            .iter()
            .find(|r| r.op == t && r.callee == callee && r.operands == modes.as_slice())
            .ok_or(Refused::NoRowWord(Some(t)))?;
        let value = match row.act {
            RowAct::Word(opcode) => {
                instrs.push(word(opcode, &operands, next).ok_or(Refused::NoRowWord(Some(t)))?);
                row.result.is_some().then_some(Held::Reg(next))
            }
            RowAct::Carry => operands.first().map(|&(_, h)| h),
            RowAct::Imm => Some(Held::Imm(constant(op))),
            RowAct::End => break,
        };
        if let (Some(mode), Some(value), Some(&result)) = (row.result, value, op.results.first()) {
            held.insert(result, (mode, value));
            if matches!(row.act, RowAct::Word(_)) {
                next += 1;
            }
        }
    }
    if instrs.len() > st::ROW_PROGRAM_INSTRS || usize::from(next) > st::ROW_PROGRAM_REGISTERS {
        return Err(Refused::FusionShape);
    }
    Ok(instrs)
}

/// `opcode`'s word over `operands`, writing register `dst`.
fn word(opcode: RowOpcode, operands: &[(RowMode, Held)], dst: u8) -> Option<RowInstr> {
    let held = |k: usize| operands.get(k).map(|&(_, h)| h);
    let reg = |k| match held(k)? {
        Held::Reg(r) => Some(r),
        _ => None,
    };
    let param = |k| match held(k)? {
        Held::Param(p) => Some(u8::from(p)),
        _ => None,
    };
    let imm = |k| match held(k)? {
        Held::Imm(f) => f,
        _ => None,
    };
    Some(match opcode {
        RowOpcode::Load => RowInstr::Load {
            dst,
            input: param(0)?,
        },
        RowOpcode::Add => RowInstr::Add {
            dst,
            a: reg(0)?,
            b: reg(1)?,
        },
        RowOpcode::Norm => RowInstr::Norm {
            dst,
            a: reg(0)?,
            gain: param(1)?,
            eps: st::Eps(imm(2)?),
            offset: st::GainOffset(imm(3)?),
        },
        RowOpcode::ScaleWeight => RowInstr::ScaleWeight {
            dst,
            a: reg(0)?,
            scalar: param(1)?,
        },
        RowOpcode::Scale => RowInstr::Scale {
            dst,
            a: reg(0)?,
            scale: st::Scale(imm(1)?),
        },
        RowOpcode::Store => RowInstr::Store {
            output: param(0)?,
            a: reg(operands.len().checked_sub(1)?)?,
        },
    })
}

/// A constant's float, when it holds one (a splat's element's).
fn constant(op: &Op) -> Option<f32> {
    fn float(a: &Attr) -> Option<f32> {
        match a {
            Attr::Float(bits, _) => Some(bits.get() as f32),
            Attr::DenseSplat(inner, _) => float(inner),
            _ => None,
        }
    }
    op.attrs.get("value").and_then(float)
}
