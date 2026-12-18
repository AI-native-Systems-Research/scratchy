//! The TTIR op vocabulary: every op spelling the builder emits or a consumer keys on, written once.
//!
//! The builder names every op it emits by its [`TtOp`] ([`crate::Op::new`] takes one), and a
//! consumer turns an op back into one ([`TtOp::of`]) to match on. A consumer's own op set (the
//! ops it admits) is a list of [`TtOp`]s, and its own op type is reached from a [`TtOp`], never by
//! a second list of these spellings.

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
    Andi => "arith.andi",
    Ori => "arith.ori",
    Xori => "arith.xori",
    Shli => "arith.shli",
    Shrsi => "arith.shrsi",
    Shrui => "arith.shrui",
    Subi => "arith.subi",
    Divui => "arith.divui",
    Remui => "arith.remui",
    Remf => "arith.remf",
    Maxsi => "arith.maxsi",
    Maxui => "arith.maxui",
    Minui => "arith.minui",
    Extsi => "arith.extsi",
    Extui => "arith.extui",
    Trunci => "arith.trunci",
    Bitcast => "arith.bitcast",
    Fptoui => "arith.fptoui",
    IndexCast => "arith.index_cast",
    // ub
    Poison => "ub.poison",
    // math
    Exp => "math.exp",
    Exp2 => "math.exp2",
    Log => "math.log",
    Rsqrt => "math.rsqrt",
    Tanh => "math.tanh",
    Absf => "math.absf",
    Log2 => "math.log2",
    Sqrt => "math.sqrt",
    // triton
    FpToFp => "tt.fp_to_fp",
    GetProgramId => "tt.get_program_id",
    GetNumPrograms => "tt.get_num_programs",
    MakeRange => "tt.make_range",
    MakeTensorDescriptor => "tt.make_tensor_descriptor",
    DescriptorLoad => "tt.descriptor_load",
    DescriptorStore => "tt.descriptor_store",
    DescriptorGather => "tt.descriptor_gather",
    DescriptorScatter => "tt.descriptor_scatter",
    Addptr => "tt.addptr",
    Load => "tt.load",
    Store => "tt.store",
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
        Self::parse(&op.name)
    }

    /// The op spelled `s`, when the vocabulary has it.
    pub fn parse(s: &str) -> Option<TtOp> {
        Self::ALL.iter().copied().find(|t| t.spelling() == s)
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
