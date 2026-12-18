// SPDX-License-Identifier: Apache-2.0
//! Cross-arch dispatcher: the cfg-free `ScratchyWeights` trait + the
//! `inventory`-driven `ArchRegistration` / `try_load` registry
//! seam every `#[forward] fn <arch>()` registers through.
//!
//! Every `#[forward]` macro invocation auto-emits an
//! `impl ScratchyWeights for Weights` + an `inventory::submit!`
//! registration, so `try_load` discovers every compiled arch
//! without a hand-written central list. Adding a new arch touches
//! only its source file plus a single `pub mod <arch>;` in the
//! calling crate's lib.rs (Rust module system requirement).
//!
//! `ScratchyWeights` carries only what every target's loaded model answers: its geometry and
//! the model facts the engine sizes from. How a model RUNS is its target's: each target crate
//! extends this trait with its own (`<target>Weights: ScratchyWeights`) and registers its loaders
//! under its own registration type, which wraps the shared [`crate::ArchRegistration`].

/// A weight a multi-token-prediction head does not carry and borrows from its target model: the
/// token embedding it embeds its input tokens with, and the lm_head it drafts through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LentWeight {
    EmbedTokens,
    LmHead,
}

impl LentWeight {
    /// Every lent weight.
    pub const ALL: [Self; 2] = [Self::EmbedTokens, Self::LmHead];
}

/// One token's KV row in one layer of the paged pool: `kv_heads` heads, each `k_lanes` lanes in the
/// K store and, where its values have one, `v_lanes` in the V store. Read off a model's facts
/// ([`KvRow::of`]): its attention's base class, whose per-head keys and values each take their
/// store, and whose key rows that hold their values (a latent attention's: latent then rotated
/// shared key) take a K store alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRow {
    kv_heads: usize,
    k_lanes: usize,
    v_lanes: Option<usize>,
}

impl KvRow {
    /// The row `facts`' pool holds a token of one cached layer as: its attention's base class —
    /// a rank's kv heads, each its key lanes in K and its values' stored lanes in V
    /// ([`scratchy_ir::model_facts::Values::store_lanes`]). `None` for a model whose facts state
    /// no attention: its pool holds no layer.
    pub const fn of(facts: scratchy_ir::model_facts::ModelFacts) -> Option<Self> {
        match facts.attention() {
            Some(attention) => {
                let class = attention.base();
                Some(Self {
                    kv_heads: class.kv_heads().get() as usize,
                    k_lanes: class.head_dim().get() as usize,
                    v_lanes: match class.values().store_lanes() {
                        Some(v) => Some(v.get() as usize),
                        None => None,
                    },
                })
            }
            None => None,
        }
    }
    /// The kv heads.
    pub const fn kv_heads(self) -> usize {
        self.kv_heads
    }
    /// The elements one token takes in the K store.
    pub const fn k_elems(self) -> usize {
        self.kv_heads * self.k_lanes
    }
    /// The elements one token takes in the V store; `None` where the values take none.
    pub const fn v_elems(self) -> Option<usize> {
        match self.v_lanes {
            Some(v) => Some(self.kv_heads * v),
            None => None,
        }
    }
    /// The elements one token takes in every store it has.
    pub const fn elems(self) -> usize {
        match self.v_elems() {
            Some(v) => self.k_elems() + v,
            None => self.k_elems(),
        }
    }
}

/// Arch-agnostic handle for a loaded model. Every
/// `#[forward] fn <arch>()` emits an `impl ScratchyWeights` for
/// its per-arch `Weights` type; callers hold
/// `Box<dyn ScratchyWeights>` and never need to know which arch
/// they got.
pub trait ScratchyWeights: Send + Sync {
    fn arch_name(&self) -> &'static str;
    fn num_hidden_layers(&self) -> u64;
    fn hidden_size(&self) -> u64;
    fn intermediate_size(&self) -> u64;
    fn num_attention_heads(&self) -> u64;
    fn num_key_value_heads(&self) -> u64;
    fn head_dim(&self) -> u64;
    fn vocab_size(&self) -> u64;
    /// Gated-DeltaNet (linear-attention) runtime config for hybrid arches
    /// (Qwen3.5 / Qwen3-Next). Drives the worker's `GdnStatePool` sizing +
    /// allocation. The proc-macro emits a per-arch override returning
    /// `Some(_)` for arches whose forward body contains a `gated_delta_net`
    /// op; the default (non-hybrid arches) returns `None`, so no GDN state
    /// pool is allocated and the `recurrent_state` ForwardCtx field stays `None`.
    fn recurrent_state(&self) -> Option<scratchy_state_decoder_gdn::layout::GdnRuntimeConfig> {
        None
    }

    /// Whether this model's forward reads `target_hidden`: a multi-token-prediction head, which
    /// drafts from its target model's final hidden states. The macro emits `true` for such
    /// forwards; the default is `false`.
    fn reads_target_hidden(&self) -> bool {
        false
    }

    /// The on-disk prefix (no `.weight` / `.scales` / `.biases`) this model loads `w` from — a
    /// tied lm_head's is its embedding's — so a head can be lent its target's tensors under its
    /// own names. `None` when the model has no such weight. Emitted by the macro.
    fn lent_weight_prefix(&self, _w: LentWeight) -> Option<&'static str> {
        None
    }

    /// Every layer's KV geometry for an arch with sliding-window layers: whether the layer slides
    /// (and its window), its KV heads and head dim. The proc-macro emits it from the unrolled IR
    /// (which layers carry sliding attention tiles) and the model's two attention classes. The KV
    /// pool lays its layers out from it (`compute_hybrid_kv_layout`: the sliding layers in groups
    /// of their own) and the scheduler allocates by it; the default `None` (no sliding layer)
    /// keeps the one uniform pool.
    fn kv_layer_geometry(&self) -> Option<Vec<scratchy_core_config::LayerKvGeometry>> {
        None
    }

    /// The row this model's KV pool holds a token of one cached layer as, across its K and V
    /// stores: its facts' ([`KvRow::of`]). The macro emits it from each variant's `FACTS`.
    fn kv_row(&self) -> Option<KvRow>;

    /// Spans / position-independent KV caching (`W::ROPE_ON_READ`). When
    /// true, this arch's paged attention + rope_append kernels mask
    /// block_table / slot_mapping **bit 31** and treat it as the
    /// "stored unrotated → rotate on read" flag. A worker reads
    /// this to decide whether it is SAFE to OR bit 31 into the block_table
    /// / slot_mapping it uploads (a non-rope-on-read arch's kernels read
    /// those raw, so bit 31 would corrupt the physical block id). Default
    /// `false`; the macro emits `true` for every variant whose forward ropes
    /// (`ROPE_ON_READ`, from the same rotary predicate) — not an opt-in.
    fn rope_on_read(&self) -> bool {
        false
    }

    /// The drafts each sequence of a speculative verify step carries (`ModelFacts::
    /// spec_drafts`): an MTP head's, and its target's when this build compiles the head. 0 for a
    /// model without one.
    fn spec_drafts(&self) -> u32 {
        0
    }
}

/// Minimal HF-config view threaded into `try_load` so per-variant
/// `fingerprint_matches` can disambiguate checkpoints that share
/// on-disk tensor shapes but differ in config-only fields.
/// Phi-3-mini-4k (`max_position_embeddings=4096`, `rope_scaling=null`)
/// and Phi-3.5-mini-128k (`131072`, `{type:"longrope", …}`) have
/// identical weight shapes; without the config view the
/// alphabetically-earlier variant's fingerprint wins and its
/// (manifest-baked) RoPE cache gets used for the wrong model.
///
/// Kept as a struct of plain `Option<primitive>` so scratchy
/// stays decoupled from the caller's full HF-config parser —
/// add fields here only when a future arch truly needs them to
/// disambiguate.
#[derive(Clone, Copy, Debug, Default)]
pub struct HfFingerprint<'a> {
    pub rope_scaling_type: Option<&'a str>,
    /// Deterministic hash of the full `rope_scaling` JSON
    /// subobject (or `None` when the checkpoint has no
    /// rope_scaling). Discriminates checkpoints that share
    /// `rope_scaling_type` but differ in `short_factor` /
    /// `long_factor` / `original_max_position_embeddings`
    /// values — e.g. Phi-3.5-mini vs Phi-3-mini-128k,
    /// Phi-4-mini-instruct vs Phi-4-mini-reasoning. Computed
    /// with [`crate::hash_json_value`].
    ///
    /// `max_position_embeddings` is intentionally not on this
    /// fingerprint. It doesn't affect forward-fn codegen (MPE
    /// is a runtime KV-cache sizing input), and including it
    /// rejected checkpoints whose published `config.json` has
    /// a context window narrower than the upstream base
    /// (e.g. mlx-community 4bit Qwen2.5-1.5B publishes
    /// `max_position_embeddings: 32768` against the upstream
    /// `131072`). The rope-scaling-type and rope-scaling-hash
    /// disambiguation already catches every Phi-3-style
    /// long/short fork — `MPE` was redundant.
    pub rope_scaling_hash: Option<u64>,
    /// The checkpoint's declared `rope_theta`.
    ///
    /// ⛔ THIS IS NOT REDUNDANT WITH THE TWO FIELDS ABOVE, AND ITS ABSENCE WAS A
    /// SILENT-WRONG-OUTPUT BUG. `rope_theta` is baked as a compile-time literal
    /// into the generated `RotaryCache::new_from_stream` call, so a checkpoint
    /// that fingerprint-matches the wrong variant gets that variant's RoPE base
    /// frequency. Nothing downstream can detect it: the shapes all agree, every
    /// load succeeds, and the model emits fluent-looking token soup.
    ///
    /// Unlike the Phi-3 long/short forks, the colliding variants here declare NO
    /// `rope_scaling` at all, so neither `rope_scaling_type` nor
    /// `rope_scaling_hash` can separate them. These groups ship in-tree today and
    /// are byte-identical on every other fingerprint axis (same
    /// hidden/layers/vocab/heads/kv-heads, same quant format):
    ///   - `granite-3.0-2b-instruct` (10⁴) vs `granite-3.1-2b-instruct` /
    ///     `granite-3.2-2b-instruct` (5×10⁶) — and the same three-way split on
    ///     `granite-3.{0,1,3}-2b-base`, `-8b-base` and `-8b-instruct` (10⁴ vs 10⁷);
    ///   - `phi-4` (2.5×10⁵) vs `phi-4-reasoning` / `phi-4-reasoning-plus` (5×10⁵).
    ///
    /// Under `model/granite` — or `model/all`, which is CI's scope — whichever
    /// variant `inventory` happened to register first won.
    ///
    /// `None` is permissive (the variant's baked value stays authoritative),
    /// matching [`Self::rope_scaling_hash`]. A `config.json` that declares no
    /// value passes `None` rather than a guess.
    /// Note this is the checkpoint's TOP-LEVEL
    /// `rope_theta` only — arches that carry per-attention-class thetas nested
    /// under `rope_parameters` (gemma3/gemma4/qwen3.5) declare no top-level value,
    /// so they pass `None` here and are unaffected either way.
    pub rope_theta: Option<f64>,
}
