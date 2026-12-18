// SPDX-License-Identifier: Apache-2.0
//! A row program's words, read off its region's TTIR ([`scratchy_subtile::ttir_region`]): each
//! op of the region's kernel is one row of [`ROW_ABI`], found by the op, the library function it
//! calls and its operands' modes. A word's result takes the next register, so registers number
//! as the region loads and computes; every other row carries a value to the words that read it.

use std::collections::HashMap;

use scratchy_subtile::ttir_region::{LibFn, RegionKernel, RegionParam};
use scratchy_target_metal::op_abi::{ROW_ABI, RowAbi, RowAct, RowMode, RowOpcode};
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
    let block = &k.kernel().body.blocks[0];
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
        let modes: Vec<RowMode> = operands.iter().map(|&(m, _)| m).collect();
        let row = abi_row(t, LibFn::of(op), &modes)?;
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

/// The row of [`ROW_ABI`] that lowers `t` calling `callee` over operands of `modes`. With none, a
/// read of a [`RowMode::Rounded`] value is the refusal: no row of the table reads it there.
fn abi_row(t: TtOp, callee: Option<LibFn>, modes: &[RowMode]) -> Result<&'static RowAbi, Refused> {
    let row = (ROW_ABI.iter()).find(|r| r.op == t && r.callee == callee && r.operands == modes);
    row.ok_or(if modes.contains(&RowMode::Rounded) {
        Refused::RoundedRead(t)
    } else {
        Refused::NoRowWord(Some(t))
    })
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

#[cfg(test)]
mod tests {
    use scratchy_subtile::subtile_ir::{EwKind, SubOp, TensorShape};
    use scratchy_subtile::tape_steps::OperandIx;
    use scratchy_subtile::ttir_region::{
        ParamRole, RegionGap, RowSource, of_members, region_kernel,
    };
    use scratchy_target_metal::op_abi::{METAL_FUSIONS, ROW_REGION_TYPES, RowRules};

    use super::*;

    /// granite's residual add, `h + x · 0.5`: member 0 scales `x`, member 1 adds `h` to it.
    struct ScaledResidual([SubOp; 2]);

    impl RowSource for ScaledResidual {
        type Member = usize;
        type Key = char;
        type Weight = ();
        type Error = RegionGap;
        fn op(&self, m: usize) -> Result<&SubOp, RegionGap> {
            Ok(&self.0[m])
        }
        fn producer(&self, m: usize, k: OperandIx) -> Result<Option<usize>, RegionGap> {
            Ok((m == 1 && k == OperandIx(0)).then_some(0))
        }
        fn read(&mut self, m: usize, _: OperandIx) -> Result<char, RegionGap> {
            Ok(if m == 0 { 'x' } else { 'h' })
        }
        fn weight(&mut self, _: usize, _: ParamRole) -> Result<(), RegionGap> {
            Ok(())
        }
        fn write(&mut self, _: usize) -> Result<char, RegionGap> {
            Ok('h')
        }
        fn refuse(&self, gap: RegionGap) -> RegionGap {
            gap
        }
    }

    /// A scale's word rounds as it writes, so its result is read as the register it is only
    /// through `arith.truncf`; an add reading the f32 result itself has no row, and the table
    /// says why: `RoundedRead`, not a missing word.
    #[test]
    fn a_rounded_result_read_by_an_add_is_refused_by_the_table() {
        let ops = [
            SubOp::ScalarMul { scale: 0.5 },
            SubOp::Elementwise(EwKind::Add),
        ];
        let rows = METAL_FUSIONS
            .rows
            .as_ref()
            .expect("metal fuses row programs");
        let members = [(0, false), (1, true)];
        let region = of_members(
            &mut ScaledResidual(ops),
            rows,
            &members,
            TensorShape::lit(4, 64),
        );
        let region = region.expect("forms");
        let mut k = region_kernel(&region, RowRules, ROW_REGION_TYPES).expect("spells");
        let words_of = |k: &RegionKernel| words(k).map(|w| w.len());
        assert!(
            matches!(words_of(&k), Ok(5)),
            "load, scale, load, add, store"
        );
        let ops = &mut k.module.funcs[0].body.blocks[0].ops;
        let at = (ops.iter()).position(|o| TtOp::of(o) == Some(TtOp::Truncf));
        let truncf = ops.remove(at.expect("the island's truncf"));
        for o in ops.iter_mut() {
            for v in o.operands.iter_mut().filter(|v| **v == truncf.results[0]) {
                *v = truncf.operands[0];
            }
        }
        let refused = words_of(&k);
        assert!(
            matches!(refused, Err(Refused::RoundedRead(TtOp::Addf))),
            "{refused:?}"
        );
    }
}
