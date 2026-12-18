//! The TTIR op vocabulary: every op spelling a consumer of [`crate::Op`] keys on, written once.
//!
//! [`crate::Op::name`] stays the MLIR spelling (the builder writes each op in one place, see its
//! docs); this table is where a consumer turns that spelling into a type it can match on. A
//! consumer's own op set (the ops it admits) is a list of [`TtOp`]s, never a second list of
//! spellings.

/// The ops, each with its MLIR spelling, in one table.
macro_rules! tt_ops {
    ($($variant:ident => $spelling:literal,)*) => {
        /// A TTIR op, by its MLIR spelling ([`TtOp::spelling`]).
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
        pub enum TtOp {
            $($variant,)*
        }

        impl TtOp {
            /// Every op, in table order.
            pub const ALL: &[TtOp] = &[$(TtOp::$variant,)*];

            /// The op's MLIR spelling (`arith.addf`).
            pub const fn spelling(self) -> &'static str {
                match self {
                    $(TtOp::$variant => $spelling,)*
                }
            }
        }
    };
}

tt_ops! {
    // structure
    Func => "tt.func",
    Return => "tt.return",
    Call => "tt.call",
    For => "scf.for",
    Yield => "scf.yield",
    // arith
    Constant => "arith.constant",
    Addf => "arith.addf",
    Addi => "arith.addi",
    Subf => "arith.subf",
    Mulf => "arith.mulf",
    Muli => "arith.muli",
    Divf => "arith.divf",
    Divsi => "arith.divsi",
    Remsi => "arith.remsi",
    Maxnumf => "arith.maxnumf",
    Minnumf => "arith.minnumf",
    Extf => "arith.extf",
    Truncf => "arith.truncf",
    Negf => "arith.negf",
    Cmpf => "arith.cmpf",
    Cmpi => "arith.cmpi",
    Select => "arith.select",
    Sitofp => "arith.sitofp",
    Fptosi => "arith.fptosi",
    Uitofp => "arith.uitofp",
    Minsi => "arith.minsi",
    // math
    Exp => "math.exp",
    Exp2 => "math.exp2",
    Log => "math.log",
    Rsqrt => "math.rsqrt",
    Tanh => "math.tanh",
    Absf => "math.absf",
    // triton
    FpToFp => "tt.fp_to_fp",
    GetProgramId => "tt.get_program_id",
    MakeRange => "tt.make_range",
    MakeTensorDescriptor => "tt.make_tensor_descriptor",
    DescriptorLoad => "tt.descriptor_load",
    DescriptorStore => "tt.descriptor_store",
    DescriptorGather => "tt.descriptor_gather",
    DescriptorScatter => "tt.descriptor_scatter",
    Addptr => "tt.addptr",
    Load => "tt.load",
    Dot => "tt.dot",
    Trans => "tt.trans",
    Reshape => "tt.reshape",
    Reduce => "tt.reduce",
    ReduceReturn => "tt.reduce.return",
    ExpandDims => "tt.expand_dims",
    Broadcast => "tt.broadcast",
    Splat => "tt.splat",
}

impl TtOp {
    /// The op `op` is, when the vocabulary has its spelling.
    pub fn of(op: &crate::Op) -> Option<TtOp> {
        Self::ALL.iter().copied().find(|t| t.spelling() == op.name)
    }
}

#[cfg(test)]
mod tests {
    use super::TtOp;

    /// One spelling per op: two variants spelled alike would make [`TtOp::of`] answer the first.
    #[test]
    fn every_spelling_names_one_op() {
        for (i, a) in TtOp::ALL.iter().enumerate() {
            for b in &TtOp::ALL[i + 1..] {
                assert_ne!(a.spelling(), b.spelling(), "{a:?} and {b:?}");
            }
        }
    }
}
