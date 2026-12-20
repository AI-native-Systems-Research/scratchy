// SPDX-License-Identifier: Apache-2.0
//! Every kernel's identity, translated from the shaders' `SCRATCHY_DECLARE`s (`build_declare.rs`):
//! `KernelId`, and per declared family a function from its axes to the instantiated symbol. A
//! shader states what its instantiations are once, beside them; nothing here restates it.

use super::codes::{CodesFormat, KernelScale};
use super::ids::{PackedBits, PackedGroupSize};
use super::lowered::{KernelWork, MetalDtype, SeqScope};
use super::quantized::DequantDtype;
use crate::sampling::CastDtype;
use scratchy_tensors::ScaleDtype;

/// A kernel a tape names: its [`KernelId`], its library and its symbol there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Kernel {
    /// The kernel's tag.
    pub kernel: KernelId,
    /// Its shader library (`shaders/<library>.metal`).
    pub library: &'static str,
    /// Its symbol there.
    pub function: &'static str,
}

/// A kernel no tape names: its library and its symbol there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Symbol {
    /// Its shader library (`shaders/<library>.metal`).
    pub library: &'static str,
    /// Its symbol there.
    pub function: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

impl From<MetalDtype> for CastDtype {
    fn from(d: MetalDtype) -> Self {
        match d {
            MetalDtype::F16 => Self::F16,
            MetalDtype::Bf16 => Self::Bf16,
        }
    }
}

impl From<DequantDtype> for CastDtype {
    fn from(d: DequantDtype) -> Self {
        match d {
            DequantDtype::F16 => Self::F16,
            DequantDtype::Bf16 => Self::Bf16,
        }
    }
}

impl From<ScaleDtype> for CastDtype {
    fn from(d: ScaleDtype) -> Self {
        match d {
            ScaleDtype::F16 => Self::F16,
            ScaleDtype::Bf16 => Self::Bf16,
        }
    }
}

impl Kernel {
    /// Its library and symbol, untagged.
    pub const fn symbol(self) -> Symbol {
        Symbol {
            library: self.library,
            function: self.function,
        }
    }

    /// The same kernel, tagged as `kernel`: a command whose tag names what it computes for the tape
    /// (a per-head matmul run by a qmm) rather than the kernel's own family.
    pub const fn tagged(self, kernel: KernelId) -> Self {
        Self { kernel, ..self }
    }
}
