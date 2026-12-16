// SPDX-License-Identifier: Apache-2.0
//! The tensors of a weight bundle — a group of checkpoint tensors one op reads whole (a MoE's
//! experts, a Gated-DeltaNet or Mamba-2 mixer's weights) — and where each sits in a checkpoint,
//! under the bundle's prefix: ONE table, read by the loaders that take them and by the test that
//! holds the compiler's derived bundle shapes to real checkpoints. A loader spells no bundle
//! tensor's name of its own.

/// What a weight bundle holds (each kind's roles: [`BundleKind::roles`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BundleKind {
    /// Routed SwiGLU experts: the router and each expert's gate, up and down.
    RoutedExperts,
    /// [`Self::RoutedExperts`] whose routing adds a per-expert score correction.
    CorrectedExperts,
    /// Routed experts and a shared SwiGLU expert, scaled by its own sigmoid gate.
    GatedSharedExperts,
    /// Routed un-gated (relu²) experts with a score correction.
    UngatedExperts,
    /// Routed SwiGLU experts with a biased router and per-expert biases (gpt-oss).
    BiasedExperts,
    /// A router of its own: its projection, the input's scale, a per-expert output scale.
    ScaledRouter,
    /// Unrouted expert banks (a [`Self::ScaledRouter`] routes them).
    ExpertBank,
    /// A Gated-DeltaNet mixer's non-projection weights.
    GatedDeltaNet,
    /// A Mamba-2 mixer's non-projection weights.
    Mamba2,
}

/// One tensor of a bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BundleRole {
    /// The router's projection, a linear at `gate`.
    Router,
    /// A corrected router's projection: a bare parameter at `gate` (DeepSeek-V3's `MoEGate`, no
    /// linear), which an exporter's default storage does not reach.
    CorrectedRouter,
    /// gpt-oss's router's projection, at `router`.
    GptOssRouter,
    /// gpt-oss's router's bias.
    RouterBias,
    /// The per-expert score correction a sigmoid router adds (`e_score_correction_bias`).
    Correction,
    Gate,
    Up,
    Down,
    GateBias,
    UpBias,
    DownBias,
    SharedGate,
    SharedUp,
    SharedDown,
    /// The shared expert's sigmoid gate.
    SharedScale,
    /// A scaled router's projection.
    Proj,
    /// A scaled router's input scale.
    Scale,
    PerExpertScale,
    Conv,
    ConvBias,
    ALog,
    D,
    DtBias,
    Norm,
}

impl BundleRole {
    /// Its name: a typed carrier's field is `<bundle>_<name>`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Router | Self::CorrectedRouter | Self::GptOssRouter => "router",
            Self::RouterBias => "router_bias",
            Self::Correction => "correction",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
            Self::GateBias => "gate_bias",
            Self::UpBias => "up_bias",
            Self::DownBias => "down_bias",
            Self::SharedGate => "shared_gate",
            Self::SharedUp => "shared_up",
            Self::SharedDown => "shared_down",
            Self::SharedScale => "shared_scale",
            Self::Proj => "proj",
            Self::Scale => "scale",
            Self::PerExpertScale => "per_expert_scale",
            Self::Conv => "conv",
            Self::ConvBias => "conv_bias",
            Self::ALog => "a_log",
            Self::D => "d",
            Self::DtBias => "dt_bias",
            Self::Norm => "norm",
        }
    }

    /// Where it sits under its bundle's prefix, and how it is stored. An expert projection's is
    /// its bank's naming's; `None` for one asked without a naming.
    pub const fn layout(self, naming: Option<ExpertNaming>) -> Option<Layout> {
        Some(match self {
            Self::Router => Layout::Linear("gate"),
            Self::CorrectedRouter => Layout::Param("gate"),
            Self::GptOssRouter => Layout::Linear("router"),
            Self::RouterBias => Layout::Tensor("router.bias", TensorRead::F32),
            Self::Correction => Layout::Tensor("gate.e_score_correction_bias", TensorRead::F32),
            Self::Gate | Self::Up | Self::Down => match naming {
                Some(naming) => Layout::ExpertProj(naming, self),
                None => return None,
            },
            Self::GateBias => Layout::Tensor("experts.gate_proj.bias", TensorRead::Act),
            Self::UpBias => Layout::Tensor("experts.up_proj.bias", TensorRead::Act),
            Self::DownBias => Layout::Tensor("experts.down_proj.bias", TensorRead::Act),
            Self::SharedGate => Layout::Linear("shared_expert.gate_proj"),
            Self::SharedUp => Layout::Linear("shared_expert.up_proj"),
            Self::SharedDown => Layout::Linear("shared_expert.down_proj"),
            Self::SharedScale => Layout::Linear("shared_expert_gate"),
            Self::Proj => Layout::Linear("proj"),
            Self::Scale => Layout::Tensor("scale", TensorRead::AsStored),
            Self::PerExpertScale => Layout::Tensor("per_expert_scale", TensorRead::AsStored),
            Self::Conv => Layout::Conv("conv1d"),
            Self::ConvBias => Layout::Tensor("conv1d.bias", TensorRead::AsStored),
            Self::ALog => Layout::Tensor("A_log", TensorRead::F32),
            Self::D => Layout::Tensor("D", TensorRead::F32),
            Self::DtBias => Layout::Tensor("dt_bias", TensorRead::AsStored),
            Self::Norm => Layout::Tensor("norm.weight", TensorRead::F32),
        })
    }

    /// Its leaf under its bundle's prefix: every role but an expert projection (whose leaf is its
    /// bank's naming's, [`ExpertNaming::proj`]) has one.
    pub const fn leaf(self) -> Option<&'static str> {
        match self.layout(None) {
            Some(Layout::Tensor(l, _) | Layout::Linear(l) | Layout::Param(l) | Layout::Conv(l)) => {
                Some(l)
            }
            Some(Layout::ExpertProj(..)) | None => None,
        }
    }
}

/// `role`'s leaf, for a `const` item: a role without one (an expert projection, whose leaf is its
/// bank's naming's) fails the build there.
pub const fn const_leaf(role: BundleRole) -> &'static str {
    match role.leaf() {
        Some(leaf) => leaf,
        None => panic!("an expert projection's leaf is its bank's naming's"),
    }
}

/// The infix each expert's own copy of a projection sits under: `{prefix}.experts.{e}.{proj}`.
pub const PER_EXPERT_INFIX: &str = "experts";

/// Where Gemma 4's experts sit: `(mlx_lm's, every other checkpoint's)`. mlx_lm re-homes the bank
/// at `experts.switch_glu`, pre-stacked; HF's and llm-compressor's keep it at `experts`.
pub const SWITCH_GLU_HOME: (&str, &str) = ("experts.switch_glu", "experts");

/// The leaves of Gemma 4's HF checkpoint's fused experts: the gate's rows then the up's per
/// expert, and the down's.
pub const SWITCH_GLU_FUSED_LEAVES: (&str, &str) = ("gate_up_proj", "down_proj");

impl BundleKind {
    /// Its roles, in its constructor's argument order.
    pub const fn roles(self) -> &'static [BundleRole] {
        use BundleRole::*;
        match self {
            Self::RoutedExperts => &[Router, Gate, Up, Down],
            Self::CorrectedExperts => &[CorrectedRouter, Correction, Gate, Up, Down],
            Self::GatedSharedExperts => &[
                Router,
                Gate,
                Up,
                Down,
                SharedGate,
                SharedUp,
                SharedDown,
                SharedScale,
            ],
            Self::UngatedExperts => &[CorrectedRouter, Correction, Up, Down],
            Self::BiasedExperts => &[
                GptOssRouter,
                RouterBias,
                Gate,
                Up,
                Down,
                GateBias,
                UpBias,
                DownBias,
            ],
            Self::ScaledRouter => &[Proj, Scale, PerExpertScale],
            Self::ExpertBank => &[Gate, Up, Down],
            Self::GatedDeltaNet => &[Conv, ALog, DtBias, Norm],
            Self::Mamba2 => &[Conv, ConvBias, ALog, D, DtBias, Norm],
        }
    }
}

/// How an expert bank's projections are named in its checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertNaming {
    /// Mixtral's: each expert's own file keeps the pre-Llama-2 `w1` (gate), `w3` (up), `w2`
    /// (down); mlx_lm's `SwitchGLU` stacks them as `gate_proj` / `up_proj` / `down_proj`.
    Mixtral,
    /// `gate_proj`, `up_proj`, `down_proj` (Qwen-MoE, GLM-4, every other HF MoE).
    Qwen,
    /// mlx `SwitchMLP`'s un-gated `fc1` (up) and `fc2` (down); a conversion keeping the per-expert
    /// HF names spells them `up_proj` / `down_proj`.
    Ungated,
    /// Gemma 4's SwitchGLU: `gate_proj` / `up_proj` / `down_proj`, pre-stacked directly under the
    /// bundle's prefix (the `experts.switch_glu` infix is the prefix's own).
    SwitchGlu,
    /// gpt-oss's: `gate_proj` / `up_proj` / `down_proj`, pre-stacked under `experts`.
    GptOss,
}

impl ExpertNaming {
    /// The leaf of the projection `role` (`Gate`, `Up` or `Down`) in its pre-stacked bank; `None`
    /// for a role the bank does not hold (an un-gated bank's gate) or one that is no projection.
    pub const fn proj(self, role: BundleRole) -> Option<&'static str> {
        match (self, role) {
            (Self::Ungated, BundleRole::Up) => Some("fc1"),
            (Self::Ungated, BundleRole::Down) => Some("fc2"),
            (Self::Ungated, _) => None,
            (_, BundleRole::Gate) => Some("gate_proj"),
            (_, BundleRole::Up) => Some("up_proj"),
            (_, BundleRole::Down) => Some("down_proj"),
            _ => None,
        }
    }

    /// The leaf each expert's own copy of the projection `role` takes (`{prefix}.experts.{e}.<leaf>`):
    /// [`Self::proj`]'s, but where the per-expert files keep the checkpoint's own names and mlx
    /// renamed them when stacking — Mixtral's `w1` / `w3` / `w2`, an un-gated bank's HF `up_proj` /
    /// `down_proj` (mlx's `fc1` / `fc2`).
    pub const fn per_expert(self, role: BundleRole) -> Option<&'static str> {
        match (self, role) {
            (Self::Mixtral, BundleRole::Gate) => Some("w1"),
            (Self::Mixtral, BundleRole::Up) => Some("w3"),
            (Self::Mixtral, BundleRole::Down) => Some("w2"),
            (Self::Ungated, BundleRole::Up) => Some("up_proj"),
            (Self::Ungated, BundleRole::Down) => Some("down_proj"),
            _ => self.proj(role),
        }
    }

    /// The infix a pre-stacked bank's projections sit under, below the bundle's prefix.
    pub const fn stacked_infix(self) -> Option<&'static str> {
        match self {
            Self::SwitchGlu => None,
            Self::GptOss => Some("experts"),
            Self::Mixtral | Self::Qwen | Self::Ungated => Some("switch_mlp"),
        }
    }

    /// The stem each expert's own copy of a projection sits under (`{stem}.{e}.<leaf>`), from the
    /// bundle's prefix: Gemma 4's experts are its prefix's parent (`…experts`, which mlx_lm
    /// re-homes at `…experts.switch_glu`), every other bank's its prefix's
    /// [`PER_EXPERT_INFIX`] child. `None` for a prefix not of its naming.
    pub fn expert_stem(self, prefix: &str) -> Option<String> {
        match self {
            Self::SwitchGlu => {
                let (mlx, home) = SWITCH_GLU_HOME;
                let parent = prefix.strip_suffix(mlx)?;
                Some(format!("{parent}{home}"))
            }
            _ => Some(format!("{prefix}.{PER_EXPERT_INFIX}")),
        }
    }

    /// How a dense checkpoint fuses the bank's projections, under [`Self::expert_stem`]: each
    /// tensor's leaf and the projections whose rows it holds, per expert, in order (Gemma 4's HF
    /// `gate_up_proj` `[E, 2·I, H]` and `down_proj`). Empty where a dense checkpoint holds each
    /// expert's own.
    pub const fn fused(self) -> &'static [(&'static str, &'static [BundleRole])] {
        match self {
            Self::SwitchGlu => &[
                (
                    SWITCH_GLU_FUSED_LEAVES.0,
                    &[BundleRole::Gate, BundleRole::Up],
                ),
                (SWITCH_GLU_FUSED_LEAVES.1, &[BundleRole::Down]),
            ],
            Self::Mixtral | Self::Qwen | Self::Ungated | Self::GptOss => &[],
        }
    }
}

/// The number a tensor role is read as: what its op does with it decides, never its checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRead {
    /// As its checkpoint stores it (a gain, a scale).
    AsStored,
    /// At the model's activation dtype, the checkpoint's floats cast to it: a bias its op adds to
    /// activations.
    Act,
    /// As f32, the checkpoint's floats widened: a bias routing adds to its scores, which it
    /// computes in f32; a recurrent mixer's decay base, skip and gated norm, which its kernels
    /// bind as `float`.
    F32,
}

/// Where a bundle role sits under its bundle's prefix, and how it is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One tensor, `{prefix}.{leaf}`, read as [`TensorRead`] states.
    Tensor(&'static str, TensorRead),
    /// A linear at `{prefix}.{leaf}`: dense `.weight` `[out, in]`, or packed (`.weight` codes,
    /// with their storage's scale and offset tensors `[out, in / group]`); read `[in, out]`.
    Linear(&'static str),
    /// A matrix held as a bare parameter at `{prefix}.{leaf}`, stored as a [`Self::Linear`] is:
    /// no linear, so an exporter's default storage (which quantizes linears) does not reach it,
    /// only a storage its checkpoint names it at; read `[in, out]`.
    Param(&'static str),
    /// A depthwise conv `{prefix}.{leaf}.weight`, stored `[C, 1, K]` (or mlx's `[C, K, 1]`, the
    /// same bytes); read `[C, K]`.
    Conv(&'static str),
    /// An expert bank's projection: pre-stacked `{prefix}[.{infix}].{proj}` (`[E, out, in]`, or
    /// 2-D `[E·out, in]`), else each expert's own `{prefix}.experts.{e}.{proj}`; packed or dense,
    /// read `[E, in, out]`. See [`ExpertNaming`].
    ExpertProj(ExpertNaming, BundleRole),
}
