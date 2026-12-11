// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE OP TAPE: every device op's shape as a typed value a build can write out as a Rust `static`,
//! and the facts of it the device compile reads, evaluated by rustc as `const` items over that static.
//!
//! The staging it serves (backends/spyre/crates/models/tape, `scratchy-target-spyre-tape`):
//! 1. the TAPE crate's build script lowers every model in scope and [`record`]s each op's
//!    [`TapeOp`]; it writes them as `pub static TAPE: [TapeOp; TAPE_LEN]` (`TapeOp::tokens`);
//! 2. the models crate names the tape crate as a BUILD-dependency, so its build script is compiled
//!    against `TAPE` as Rust constants: `static WORK: [TapedWork; TAPE_LEN] = evaluate(&TAPE)` is
//!    evaluated by rustc ([`evaluate`]); the script hands it to [`play`] before it bakes;
//! 3. the bake reads each op's fact off `WORK` ([`work_of`]), so the value dxp is handed is the one
//!    rustc computed, never a re-derivation at bake time.
//!
//! A build that names no tape (a test, a lowering outside the models build) derives the fact from the
//! same `const fn` directly. A played tape that lacks an op the bake meets is a build failure naming
//! the op: the two builds lowered different programs.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock, PoisonError};

use super::{Splits, WorkSplit};
use crate::superdsc_error::SuperDscError;
use crate::superdsc_opspec::{Df, ItDim, OpDims, WorkPlan};
use crate::wire::Dim;

/// One device op, as the tape carries it: its iteration dims, the split its plan decided and the
/// cores it runs on. (The split is a DECISION of the lowering — the bundle's LX plan and the matmul
/// cost search choose it — so the tape carries it rather than re-deciding it.)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct TapeOp {
    pub dims: OpDims,
    pub splits: Splits,
    pub cores: u32,
}

impl TapeOp {
    /// The op `plan` divides.
    pub fn of_plan(plan: &WorkPlan) -> TapeOp {
        TapeOp {
            dims: OpDims::of(plan.dims()),
            splits: plan.splits(),
            cores: plan.cores_used().get(),
        }
    }

    /// Its split over cores.
    pub const fn work(&self) -> WorkSplit {
        WorkSplit::of(&self.dims, self.splits, self.cores)
    }

    /// The `const` expression that builds this op, as a tape file states it.
    pub fn tokens(&self) -> String {
        let dim = |d: Dim| format!("Dim::{d:?}");
        let df = |f: Df| format!("Df::{f:?}");
        let dims: Vec<String> = self
            .dims
            .iter()
            .map(|d: &ItDim| {
                format!(
                    "ItDim {{ dim: {}, size: {}, is_reduction: {}, is_stick: {}, df: {} }}",
                    dim(d.dim),
                    d.size.get(),
                    d.is_reduction,
                    d.is_stick,
                    df(d.df)
                )
            })
            .collect();
        let cuts: Vec<String> = self
            .splits
            .iter()
            .map(|(d, s)| format!("({}, {s})", dim(d)))
            .collect();
        format!(
            "TapeOp {{ dims: OpDims::of(&[{}]), splits: Splits::of(&[{}]), cores: {} }}",
            dims.join(", "),
            cuts.join(", "),
            self.cores
        )
    }
}

/// One op of the tape with its split, as rustc evaluated it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TapedWork {
    pub op: TapeOp,
    pub work: WorkSplit,
}

/// Every op of `tape` with its split — the `const fn` a build evaluates as a `static` over the tape.
pub const fn evaluate<const N: usize>(tape: &[TapeOp; N]) -> [TapedWork; N] {
    const NONE: TapedWork = TapedWork {
        op: TapeOp {
            dims: OpDims::of(&[]),
            splits: Splits::NONE,
            cores: 1,
        },
        work: WorkSplit::of(&OpDims::of(&[]), Splits::NONE, 1),
    };
    let mut out = [NONE; N];
    let mut i = 0;
    while i < N {
        out[i] = TapedWork {
            op: tape[i],
            work: tape[i].work(),
        };
        i += 1;
    }
    out
}

/// What this process does with each op's fact: write the op down, or read the fact off a played tape.
enum Tape {
    Record(Mutex<BTreeSet<TapeOp>>),
    Play(&'static [TapedWork]),
}

static TAPE: OnceLock<Tape> = OnceLock::new();

/// The tape crate's build script: every op the bake meets is written down ([`recorded`]).
pub fn record() {
    if TAPE.set(Tape::Record(Mutex::new(BTreeSet::new()))).is_err() {
        panic!("one tape per build");
    }
}

/// The models crate's build script: each op's fact is read off `work`, a tape sorted by op (the
/// order the tape crate writes it in).
pub fn play(work: &'static [TapedWork]) {
    assert!(
        work.is_sorted_by(|a, b| a.op < b.op),
        "a played tape is sorted by op, each op once"
    );
    if TAPE.set(Tape::Play(work)).is_err() {
        panic!("one tape per build");
    }
}

/// The ops written down, sorted, each once.
pub fn recorded() -> Vec<TapeOp> {
    match TAPE.get() {
        Some(Tape::Record(ops)) => ops
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .copied()
            .collect(),
        _ => panic!("a tape is recorded only by the build that records it"),
    }
}

/// `plan`'s split, as this process states it: read off the played tape, written down while recording,
/// or derived where there is no tape.
pub fn work_of(plan: &WorkPlan) -> Result<WorkSplit, SuperDscError> {
    let op = TapeOp::of_plan(plan);
    match TAPE.get() {
        None => Ok(op.work()),
        Some(Tape::Record(ops)) => {
            ops.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(op);
            Ok(op.work())
        }
        Some(Tape::Play(work)) => work
            .binary_search_by(|w| w.op.cmp(&op))
            .map(|at| work[at].work)
            .map_err(|_| {
                SuperDscError::new(format!(
                    "an op the tape does not carry ({op:?}): the tape crate and this build lowered \
                     different programs"
                ))
            }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::superdsc_opspec::CoreBudget;

    const OPS: [TapeOp; 2] = [
        TapeOp {
            dims: OpDims::of(&[
                ItDim {
                    dim: Dim::Mb,
                    size: crate::extent::Extent::lit(384),
                    is_reduction: false,
                    is_stick: false,
                    df: Df::Fp16,
                },
                ItDim {
                    dim: Dim::Out,
                    size: crate::extent::Extent::lit(384),
                    is_reduction: false,
                    is_stick: true,
                    df: Df::Fp16,
                },
            ]),
            splits: Splits::of(&[(Dim::Mb, 16), (Dim::Out, 2)]),
            cores: 32,
        },
        TapeOp {
            dims: OpDims::of(&[ItDim {
                dim: Dim::Out,
                size: crate::extent::Extent::lit(64),
                is_reduction: false,
                is_stick: true,
                df: Df::Fp16,
            }]),
            splits: Splits::NONE,
            cores: 1,
        },
    ];
    /// rustc evaluates the facts over a static tape.
    static WORK: [TapedWork; 2] = evaluate(&OPS);
    const _: () = assert!(evaluate(&OPS)[0].work.cores() == 32);

    #[test]
    fn a_tape_op_is_its_plan_and_its_split_is_the_plans() {
        let dims = OPS[0].dims;
        let plan = WorkPlan::divide(&dims, CoreBudget::whole(), |_, _| OPS[0].splits)
            .expect("a lawful split");
        assert_eq!(TapeOp::of_plan(&plan), OPS[0]);
        assert_eq!(WORK[0].work, WorkSplit::of_plan(&plan));
    }

    /// What a tape file states is the op it was written from.
    #[test]
    fn a_tape_op_writes_itself_as_its_own_const() {
        let t = OPS[0].tokens();
        assert_eq!(
            t,
            "TapeOp { dims: OpDims::of(&[ItDim { dim: Dim::Mb, size: 384, is_reduction: false, \
             is_stick: false, df: Df::Fp16 }, ItDim { dim: Dim::Out, size: 384, is_reduction: \
             false, is_stick: true, df: Df::Fp16 }]), splits: Splits::of(&[(Dim::Mb, 16), \
             (Dim::Out, 2)]), cores: 32 }"
        );
    }
}
