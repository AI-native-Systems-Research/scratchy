// SPDX-License-Identifier: Apache-2.0
//! KTIR bundle manifest + host-side source-fill helpers — the emulator-free
//! half of the Spyre run path. Depends only on `serde`, so it stays available
//! for emit-side / weight-loading code that never links `ktir_emulator` (which is
//! behind the optional `runner` feature). Execution lives in [`crate::runner`].

use anyhow::{Context, Result};
use std::path::Path;

/// ⭐ THE TWO AXES OF THE RUNG GRID, from the one crate that defines them.
///
/// Re-exported rather than redeclared: the BAKED ladder ([`crate::bundle_code::LadderRung`]) is keyed by
/// `SweptCols` and this manifest's `decode_rungs` by `RungSeqs`, and a second definition of either would
/// be a second way to spell the same count — which is exactly how the two axes became interchangeable.
pub use crate::bundle_code::{RungSeqs, SweptCols};

/// A baked rung's row count, typed ([`RungWidth`]).
pub use ktir_superdsc::sdsc_abstract::RungWidth;

/// A baked rung's width, minted where the bake states it: in the static the bake emits, so a zero
/// width is a compile error of the build that emitted it, never a value the worker meets.
pub const fn baked_width(rows: u32) -> RungWidth {
    match RungWidth::of_baked_rows(rows) {
        Some(w) => w,
        None => panic!("a baked rung has at least one row"),
    }
}

/// ⭐ ONE FAMILY OF RUNGS, NEVER EMPTY BY TYPE — its narrowest rung and the wider ones, ascending.
pub struct Rungs<R: 'static> {
    pub narrowest: R,
    pub wider: &'static [R],
}

impl<R> Rungs<R> {
    /// Every rung, ascending — the narrowest first.
    pub fn iter(&'static self) -> impl Iterator<Item = &'static R> {
        std::iter::once(&self.narrowest).chain(self.wider)
    }

    /// The rung count — at least one.
    pub const fn count(&self) -> usize {
        1 + self.wider.len()
    }
}

/// ⭐ A CARD MODEL'S PROMPT LADDERS — the rungs a prompt's first chunk runs on, the prefix-capable
/// solo rungs every later chunk runs on, and the packed rungs a wave of continuation tails rides.
/// Both chunk families are never empty by type: a card bake ships both, so a binary that serves
/// prompts has a rung for every chunk.
pub struct PromptLadders {
    /// THE FIRST-CHUNK LADDER (prefix-free), ascending — each rung its width, its bundle and its own
    /// wiring ([`PromptChunkRung`]).
    ///
    /// A prefill bundle is baked at a FIXED query-row count `mq`, and per-chunk cost is
    /// `fixed + slope·mq` (measured on granite-3.1-2b: ~42 ms + ~0.7 ms/row, so the fixed term
    /// dominates). One width is therefore wrong in both directions: too narrow multiplies the fixed
    /// term across extra chunks, too wide computes padding rows that carry no tokens. The worker
    /// picks the SMALLEST rung ≥ the chunk's real token count, so neither happens.
    ///
    /// Unlike the decode `sk_bucket` ladder — which re-lowers ONE tape at a different attention
    /// sweep extent and so swaps only the body — `mq` also sizes the prefix (embed of `mq` rows) and
    /// the suffix, so every rung is a full 3-bundle set with its own sentinel. All rungs still share
    /// ONE resident weights+KV: no term in the weight or KV placement depends on `mq` (the same
    /// property that licenses the prefill↔decode seg2 alias).
    pub first: Rungs<PromptChunkRung>,
    /// THE CONTINUATION LADDER — the prefix-capable SOLO rungs (`seqs == 1`), ascending, every chunk
    /// past a prompt's first running on the smallest that holds the rows it has left: the bundles
    /// baked with a full resident-prefix sweep, for chunks with `start > 0`.
    ///
    /// Every [`first`](Self::first) rung is baked PREFIX-FREE: a chunk at `start == 0`
    /// has no resident KV to attend, so its 4 prefix blocks would be masked out in full — 308 of the
    /// 710 ops in a prefill layer (43%), about 12,320 launches per forward, launched to compute
    /// nothing. Dropping them is what makes the ladder rungs 402 ops/layer instead of 710.
    ///
    /// A CONTINUATION chunk does have resident KV and must attend it, so it runs here instead, on the
    /// SMALLEST entry that holds the rows it has left. The top entry is the prefix-free ladder's top, so
    /// every mid-prompt chunk is a full window; only the last one can be narrower.
    ///
    /// ⛔ ONE WIDTH WAS NOT ENOUGH, MEASURED. This was a single bundle at the widest rung, so a 52-row tail
    /// ran a full 512-row chunk: granite-3.1-2b's ~2k-token prompt took 460 ms against 384 ms at 256 rows
    /// (a 512-row continuation group runs 2.08 ms/launch against 1.62 at 256), the whole tail paid as a
    /// window. A ladder lets the tail run at the page it fits.
    pub continuation: Rungs<PrefixChunkRung>,
    /// THE PACKED RUNGS (`seqs > 1`), ascending by `(width, seqs)` — any number, a model whose
    /// tails no product holds shipping none.
    ///
    /// ⭐ A PACKED rung (`seqs > 1`, the products of
    /// [`PagedKvPool::packed_prefix_rungs`](crate::sdsc_abstract::PagedKvPool::packed_prefix_rungs))
    /// batches `seqs` continuation tails of at most `width` rows each into ONE chunk — the attention's
    /// one compiled module spliced once per window, every window binding its own step tables at its own
    /// reserved tids. A wave of k cache-hit tails rides the smallest product that holds both its widest
    /// tail and its live count instead of running k serialized chunks.
    pub packed: &'static [PrefixChunkRung],
}

/// ⭐ ONE PREFIX-FREE PROMPT-CHUNK RUNG, AS THE BAKE SHIPPED IT — its width, its bundle and the
/// wiring its session is built under, in one static, so a rung's session and its wiring cannot come
/// from two tables (see [`PromptLadders::first`]).
pub struct PromptChunkRung {
    pub width: RungWidth,
    pub bundle: BundleSentinel,
    pub wiring: crate::wiring::Wiring,
}

/// ⭐ ONE PREFIX-CAPABLE RUNG, AS THE BAKE SHIPPED IT — its per-request width, its request count (1:
/// a lone continuation chunk; more: a packed wave), its bundle and its own wiring, in one static
/// (see [`PromptLadders::continuation`] and [`PromptLadders::packed`]).
pub struct PrefixChunkRung {
    pub width: RungWidth,
    pub seqs: RungSeqs,
    pub bundle: BundleSentinel,
    pub wiring: crate::wiring::Wiring,
}

/// ⭐ ONE DECODE BATCH RUNG, AS THE BAKE SHIPPED IT — its request count, its swept extent, its
/// bundle and the wiring its session is built and launched under, in one static (see
/// [`SengraphBundleGroup::decode_rungs`]).
///
/// The wiring is the RUNG'S OWN: its graph is the decode tape lowered at `seqs` rows and numbered by
/// its own tensor ids, so every tid a launch binds (the sampler seat, the staged constants at the
/// rung's own `rows`, the paged steps) is read off the graph the rung's bundle was emitted from. A
/// rung riding another rung's wiring is not representable — there is no shared wiring to ride.
pub struct DecodeBatchRung {
    pub seqs: RungSeqs,
    pub swept: SweptCols,
    pub bundle: BundleSentinel,
    pub wiring: crate::wiring::Wiring,
}

/// The registry sentinel naming a baked sibling bundle — `"SUPERDSC_BUNDLE:<fingerprint>"`.
///
/// ⛔ A NEWTYPE AND NOT A `&str` because every other string in this manifest is also a `&'static str`
/// (graph JSON, manifest JSON, a g2 fingerprint), and a sentinel is the one that must be `strip_prefix`ed
/// and materialised through the registry before it names anything. Passing a graph blob where a sentinel
/// belongs used to typecheck.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BundleSentinel(&'static str);

impl BundleSentinel {
    pub const fn new(s: &'static str) -> BundleSentinel {
        BundleSentinel(s)
    }

    /// The raw sentinel, for the ONE consumer that strips its prefix and materialises it.
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

/// The bundle's `manifest.json`: tensor shapes, the source-fill recipe, and the
/// per-node func/file/arg wiring.
#[derive(serde::Deserialize)]
pub struct Manifest {
    /// Tensor id of the final logits.
    pub result: usize,
    /// Tensor ids `0..num_sources` are inputs the caller fills.
    pub num_sources: u32,
    /// Runtime decode position for the self-check gate (= baked `valid_len − 1`):
    /// the host fills the mask to keep exactly this many prefix columns, so the
    /// bundle reproduces `eval_dag`'s `valid_len-1` prefix slice. A worker
    /// overrides it per generated token. Absent ⇒ 0.
    #[serde(default)]
    pub decode_position: u32,
    /// Tensor id of the AttnDecode runtime length mask, if the model has a
    /// maskable decode. The host fills it `[1, capacity]` (0 on valid columns,
    /// large-negative past `decode_position`) before running; it is NOT one of
    /// `num_sources` and is written by no node.
    #[serde(default)]
    pub attn_mask: Option<usize>,
    pub tensors: Vec<TensorMeta>,
    /// How to fill each source tensor (weights via `disk`/`loc`, else runtime).
    #[serde(default)]
    pub sources: Vec<SourceEntry>,
    pub nodes: Vec<NodeMeta>,
}

#[derive(serde::Deserialize)]
pub struct TensorMeta {
    pub id: usize,
    pub rows: usize,
    pub cols: usize,
    pub is_source: bool,
}

/// One source-fill instruction. `role` is `weight` / `embed` / `cos` / `sin` /
/// `prefix_k` / `prefix_v`.
#[derive(serde::Deserialize, Clone)]
pub struct SourceEntry {
    pub id: usize,
    pub role: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub base: Option<String>,
    /// On-disk safetensors key PREFIX (no `.weight`/`.scales` suffix). The
    /// worker appends the dtype-appropriate suffix; tied `lm_head` redirects to
    /// `model.embed_tokens.weight`.
    #[serde(default)]
    pub disk: Option<String>,
    #[serde(default)]
    pub layer: Option<u64>,
    #[serde(default)]
    pub is_gemm: Option<bool>,
    #[serde(default)]
    pub loc: Option<Loc>,
}

#[derive(serde::Deserialize, Clone)]
pub struct Loc {
    pub bucket: u32,
    pub op_idx: u32,
    pub slot: u32,
}

#[derive(serde::Deserialize)]
pub struct NodeMeta {
    /// KTIR func name (one func per node — `ktir_emulator`'s parser scopes args per
    /// func, so each node is parsed/executed on its own).
    #[serde(rename = "fn")]
    pub func: String,
    /// Relative path to this node's `.mlir` file in the bundle dir.
    pub mlir: String,
    pub args: Vec<ArgMeta>,
}

#[derive(serde::Deserialize)]
pub struct ArgMeta {
    pub name: String,
    pub tensor: usize,
    pub is_output: bool,
}

impl Manifest {
    pub fn load(dir: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(dir.join("manifest.json"))
            .with_context(|| format!("read manifest in {dir:?}"))?;
        Self::from_json(&txt)
    }

    /// Parse a manifest from in-memory JSON text — the path the macro-embedded
    /// bundle takes (no disk read). `load` reads the file then delegates here.
    pub fn from_json(txt: &str) -> Result<Self> {
        serde_json::from_str(txt).context("parse manifest.json")
    }

    /// Element count of tensor `id` (`rows * cols`).
    pub fn tensor_len(&self, id: usize) -> usize {
        let t = &self.tensors[id];
        t.rows * t.cols
    }

    /// `[rows, cols]` of tensor `id`.
    pub fn shape(&self, id: usize) -> Vec<usize> {
        let t = &self.tensors[id];
        vec![t.rows, t.cols]
    }
}

/// One emitted KTIR bundle, named by the FINGERPRINT its programs are registered under.
///
/// ⭐ A NAME, NOT A COPY. `#[forward]` bakes the programs themselves through `inventory::submit!`
/// as a `bundle_code::BundleCode`; this says WHICH one, and `bundle_code::bundle(fp)` resolves it —
/// the same registry the ladder rungs and re-rolled siblings already resolve through, so there is
/// one set of programs and one resolver.
///
/// ⛔ IT CARRIED THE PROGRAMS AS TEXT: a manifest string plus one `(func_name, mlir)` per node,
/// rendered by the emitter and parsed back by the runner in the same process. Both ends of that
/// round trip are gone — the programs are values, and the IO contract they need is the generated
/// `wiring::Wiring`, not a re-parsed manifest.
pub struct KtirBundleData {
    fp: &'static str,
}

impl KtirBundleData {
    /// The bundle data of fingerprint `fp`.
    pub const fn new(fp: &'static str) -> Self {
        Self { fp }
    }

    /// The fingerprint.
    pub const fn get(&self) -> &'static str {
        self.fp
    }
}

/// The per-model embedded bundles: one m=1 decode bundle PER static cap bucket
/// (ascending capacity — the worker runs the smallest cap covering the current
/// position, since emulator decode is O(capacity)), and the optional m=M
/// batched-prefill bundle (baked at the max cap).
pub struct KtirBundle {
    pub decode: &'static [KtirBundleData],
    pub prefill: Option<KtirBundleData>,
}

/// One emitted **sendnn** bundle (the `--target sendnn` silicon path), baked
/// `&'static` by the `#[forward]` macro: the op-graph as a single JSON string
/// (`graph_json`, the SuperDSC sentinel naming the baked bundle). Its IO contract
/// is the generated `wiring::Wiring` — one walk of the bindings, never a parsed
/// manifest.
pub struct SengraphBundleData {
    pub graph_json: &'static str,
    /// Fingerprint of `graph_json` (lowercase hex of a stable content hash),
    /// keying the AHEAD-OF-TIME-compiled g2 blob baked by `scratchy-builder-spyre`
    /// (the peer of cuda's cudaforge `.a` cache). The runtime looks the g2 up by
    /// this fingerprint via `scratchy_builder_spyre::baked_g2(fingerprint)`; on a
    /// hit it loads `already_compiled=true` (NO `CompileGraph` at startup), on a
    /// miss it falls back to the in-process `CompileGraph` path. Empty for bundles
    /// emitted before the AoT cache existed (always falls back).
    pub g2_fingerprint: &'static str,
}

/// One LAYER GROUP's `[prefill, decode]` sub-bundle (the layer-group sub-bundle
/// split — see `split_by_layer_group`). The whole 30-layer decoder overflows the
/// card's per-job flit cap as one supernode, so the model is split into N groups
/// of ~`group_size` layers, each its OWN symbolic `[prefill, decode]` offline_decoder
/// bundle with its own paged KV. The host threads the hidden state `[seq, hidden]`
/// group→group: group 0 takes the embedding output; group g>0 takes the previous
/// group's output residual, bound via this group's `input_tensor` id (the worker
/// binds the previous group's `result_tensor` buffer to it — there is NO manifest
/// "source role"; the residual thread is the `input_tensor`/`result_tensor` id
/// linkage below). The final group's output feeds the host final-RMSNorm
/// (in-graph) + lm_head.
pub struct SengraphBundleGroup {
    /// 0-based group index; covers layers `[g*group_size, (g+1)*group_size)`.
    pub group: u32,
    /// Tensor id (`t{id}`) of this group's INCOMING hidden `PrimaryInput`. Group 0
    /// binds it from the embedding gather; group g>0 binds it from the previous
    /// group's output buffer (the host residual thread).
    pub input_tensor: u32,
    /// Tensor id of this group's OUTGOING hidden (the `out0` source). Equals the
    /// next group's `input_tensor`; the final group's == the model result (the
    /// post-final-RMSNorm hidden the host feeds to lm_head).
    pub result_tensor: u32,
    /// PREFILL sub-graph (idx 0 of this group's offline_decoder pair).
    pub prefill: SengraphBundleData,
    /// DECODE sub-graph (idx 1).
    pub decode: SengraphBundleData,
    /// DECODE BATCH LADDER `[(seqs, sentinel)]`, ascending — the request counts the decode bundle is
    /// baked at.
    ///
    /// ⛔⛔⛔ KEYED BY [`RungSeqs`], NOT BY A BARE `u32` — because THREE lists have held the name
    /// `decode_rungs` and they are keyed by TWO DIFFERENT QUANTITIES: this one and the worker's by the
    /// BATCH WIDTH (`seqs`), and `bundle_code::RerollMeta::rungs` by the SWEEP EXTENT (`active_cap`,
    /// the 64/128/256 ladder — verified emitted at all three by running the emitter with
    /// `SCRATCHY_SDSC_FOLD_TRACE=1`). Both were `Vec<(u32, _)>`, so assigning one to the other, or
    /// `position(|r| r.0 >= live)` over the wrong one, was a type-correct way to select a body baked for a
    /// 64-column sweep because four requests are live. The previous mitigation was a RENAME plus three
    /// comments begging the reader to keep them apart; this makes the mix-up fail to compile.
    ///
    /// A decode step runs one token of each RUNNING request, and how many that is changes step to
    /// step: the scheduler decides it. A SuperDSC bundle is a static-shape graph and cannot take that
    /// number, so one rung is baked per width and the worker picks the SMALLEST rung >= the live
    /// request count. Without it the worker runs one forward per request and streams the whole weight
    /// set once per token per request, which is the entire cost of a decode step paid again for each.
    ///
    /// Each rung is the SAME tape at a wider row count — decode at mq=B is the prefill path's own
    /// emission, not a second implementation. Rungs share ONE resident weights+KV: no term in either
    /// placement depends on the row count.
    ///
    /// EMPTY ⇒ no ladder; the worker decodes one request per forward, as it always did.
    ///
    /// ⭐ EACH RUNG CARRIES ITS OWN WIRING ([`DecodeBatchRung::wiring`]) — the graph the rung's
    /// bundle was emitted from, so its `load_consts` are the kinds at the rung's own `rows` (the ten
    /// uniform `[rows, 1]` tables stage each row's word at its stick head, so a rows=1 kind's bytes
    /// would leave every row past 0 reading ZERO on a wider rung — Finding 1, 2026-10-27) and its
    /// sampler seat and paged steps are numbered by the rung's own tensor ids.
    pub decode_rungs: &'static [DecodeBatchRung],
    /// ⭐ THE PROMPT LADDERS — the card's chunk rungs, each family never empty by type
    /// ([`PromptLadders`]). A card bake's field: it exists exactly where the bake emits it —
    /// `prompt-ladders`, which the models crate's own `spyre-lower` turns on beside the bake it
    /// runs and NOTHING else (the card runtime's `spyre-lower` is the lowering's fact, not the
    /// bake's — see the feature's comment); an emulator build bakes one prompt width and reads
    /// none of this.
    #[cfg(feature = "prompt-ladders")]
    pub prompt: &'static PromptLadders,
}

/// The per-model sendnn bundle. With the layer-group split it is a vector of
/// `[prefill, decode]` sub-bundles (one per layer group); the worker compiles
/// each group independently and threads the hidden state on the host. A single-
/// group vector is the degenerate (whole-model, only if it fit) case.
pub struct SengraphBundle {
    /// Per-layer-group `[prefill, decode]` sub-bundles, in group order. The first
    /// group consumes the embedding; the last produces the final hidden.
    pub groups: &'static [SengraphBundleGroup],
}

/// One zeroed host buffer per tensor. The caller fills the source slots
/// (`id < num_sources`) before running the bundle.
pub fn alloc_buffers(manifest: &Manifest) -> Vec<Vec<f32>> {
    manifest
        .tensors
        .iter()
        .map(|t| vec![0.0f32; t.rows * t.cols])
        .collect()
}

/// Decode raw typed bytes to f32 (for host-side use like the embedding gather).
pub fn bytes_to_f32(bytes: &[u8], dt: scratchy_tensors::DType) -> Vec<f32> {
    use scratchy_tensors::DType;
    match dt {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        other => panic!("bytes_to_f32: unsupported dtype {other:?}"),
    }
}

/// NeoX rotary `cos`/`sin` tables for one position, as the emitter's
/// `emit_rope` reads them: a `[head_dim]` row whose first half holds
/// `cos/sin(pos · θ^(-2i/head_dim))` for `i in 0..head_dim/2` (the second half is
/// unread). `theta` = rope θ (1e4 for SmolLM2). Returns `(cos, sin)`.
pub fn rope_cos_sin(pos: u32, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; head_dim];
    let mut sin = vec![0.0f32; head_dim];
    for i in 0..half {
        let inv_freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
        let ang = pos as f32 * inv_freq;
        let (s, c) = ang.sin_cos();
        cos[i] = c;
        sin[i] = s;
        cos[i + half] = c;
        sin[i + half] = s;
    }
    (cos, sin)
}

/// The additive length-mask row `[1, capacity]` the AttnDecode prefix scores
/// add: `0` on columns `< decode_position` (the valid prefix), a large negative
/// (narrows to f16 −inf ⇒ exp = 0 ⇒ those cache positions drop out of the
/// softmax) past it. `decode_position` is clamped to `capacity`. The emitter's
/// own softmax `-inf` init is `-1e38`, so the mask matches it.
pub fn attn_mask_fill(capacity: usize, decode_position: usize) -> Vec<f32> {
    let keep = decode_position.min(capacity);
    let mut m = vec![0.0f32; capacity];
    for x in m.iter_mut().skip(keep) {
        *x = -1.0e38;
    }
    m
}

/// THE PREFILL CHUNK'S CAUSAL MASK, `[mq, mq]` row-major: `0` where row `r` may attend column `c`,
/// a large negative elsewhere so it leaves the softmax through `exp(-inf) = 0`.
///
/// ⭐ THE TRIANGLE IS NOT RESTATED HERE. `prefill_causal_col_valid` is the SSOT — a prompt chunk's
/// rows are consecutive positions of ONE sequence, so row `r` legitimately attends every earlier
/// row. (A decode BATCH's rows are independent requests and take the diagonal instead; that is a
/// different predicate, and confusing the two is fluent output that read another request's tokens.)
pub fn attn_causal_mask_fill(mq: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; mq * mq];
    for r in 0..mq {
        for c in 0..mq {
            if !ktir_superdsc::sdsc_abstract::prefill_causal_col_valid(c, r) {
                m[r * mq + c] = -1.0e38;
            }
        }
    }
    m
}

/// NeoX rotary `cos`/`sin` tables for one position, BY ROTARY CLASS —
/// [`rope_cos_sin`]'s per-source generalization for hybrid-attention arches
/// (gemma-4) whose sliding and global layers carry DIFFERENT tables.
///
/// Returns a `[kind.head_dim()]`-wide row pair:
/// - [`RotaryKind::Default`] — the same duplicated-halves row
///   [`rope_cos_sin`] builds, at the CLASS's own head dim and θ.
/// - [`RotaryKind::Proportional`] — mlx `ProportionalRoPE`: pair `(d, d+half)`
///   where `half = head_dim/2` (NOT `rotated/2` — the pairing spans the FULL
///   head), freq `θ^(-2i/head_dim)` for `2i < rotated`, and the pairs past
///   `rotated/2` are IDENTITY (freq ∞ ⇒ cos 1, sin 0 — the pass-through lanes
///   `mx.fast.rope` leaves unrotated).
///
/// ⛔ THE PAIRING IS THE FULL-HEAD PAIRING IN BOTH CLASSES. This emitter's rope
/// body (`KtirFunc::rope`) pairs `(d, d+half)` at `half = hd/2`, which is the
/// form both classes take here; a proportional class whose rotated lanes paired
/// at `rotated/2` would disagree with the body and rotate wrong lanes.
pub fn rope_cos_sin_kind(pos: u32, kind: crate::wiring::RotaryKind) -> (Vec<f32>, Vec<f32>) {
    RopeFreqs::of(kind).cos_sin(pos)
}

/// ⭐ A ROTARY CLASS'S FREQUENCIES, COMPUTED ONCE — `inv_freq[i] = θ^(-2i / head_dim)` for each of
/// the class's rotated pairs ([`rope_cos_sin_kind`]'s law, which is `RopeFreqs::of(kind).cos_sin`):
/// a host kernel laying a chunk's hundreds of rows pays the class's `powf`s once, then a `sin_cos`
/// a pair a row — the same operations in the same order, so the same bits.
pub struct RopeFreqs {
    hd: usize,
    /// One per ROTATED pair, ascending; pairs past it pass through.
    inv_freq: Vec<f32>,
}

impl RopeFreqs {
    pub fn of(kind: crate::wiring::RotaryKind) -> RopeFreqs {
        Self::of_in(kind, Vec::new())
    }

    /// [`Self::of`], written into `inv_freq`'s own allocation — a launch hands back the row its
    /// last table owned ([`Self::into_buf`]), so a step's tables reuse it.
    pub fn of_in(kind: crate::wiring::RotaryKind, mut inv_freq: Vec<f32>) -> RopeFreqs {
        let (hd, theta) = (kind.head_dim() as usize, kind.theta());
        let half = hd / 2;
        let rotated_pairs = match kind {
            crate::wiring::RotaryKind::Default { .. } => half,
            crate::wiring::RotaryKind::Proportional { rotated, .. } => (rotated / 2) as usize,
        };
        // The exponent's denominator is the FULL hd — the Default class's own law at rotated ==
        // hd, and ProportionalRoPE's defining difference from ordinary partial rope.
        inv_freq.clear();
        inv_freq.extend(
            (0..rotated_pairs.min(half)).map(|i| theta.powf(-(2.0 * i as f32) / hd as f32)),
        );
        RopeFreqs { hd, inv_freq }
    }

    /// The frequency row's allocation, for the next [`Self::of_in`].
    pub fn into_buf(self) -> Vec<f32> {
        self.inv_freq
    }

    /// The class's `(cos, sin)` rows at `pos` — each pair `(i, i + half)` holding one angle's.
    pub fn cos_sin(&self, pos: u32) -> (Vec<f32>, Vec<f32>) {
        let half = self.half();
        let mut cos = vec![0.0f32; self.hd];
        let mut sin = vec![0.0f32; self.hd];
        for i in 0..half {
            let (c, s) = self.pair(pos, i);
            cos[i] = c;
            sin[i] = s;
            cos[i + half] = c;
            sin[i + half] = s;
        }
        (cos, sin)
    }

    /// The pairs of a head — columns `i` and `i + half` share pair `i`'s angle.
    pub fn half(&self) -> usize {
        self.hd / 2
    }

    /// Pair `i`'s `(cos, sin)` at `pos` (`i < `[`Self::half`]) — the one angle [`Self::cos_sin`]
    /// writes at columns `i` and `i + half`, for a stager writing a row in place.
    pub fn pair(&self, pos: u32, i: usize) -> (f32, f32) {
        match self.inv_freq.get(i) {
            Some(&inv_freq) => {
                let (s, c) = (pos as f32 * inv_freq).sin_cos();
                (c, s)
            }
            // Pass-through: freq ∞ ⇒ angle 0 ⇒ identity.
            None => (1.0, 0.0),
        }
    }
}

// ⛔ THERE IS NO HOST ARGMAX, AND THIS IS THE LAW ONE WOULD HAVE TO PIN: the
// device's draw is the FIRST maximum, NaN-skipping, floored at 0 — the running
// max starts at the most-negative finite fp16 (the senulator's `0xFFFE` init)
// and an element's index replaces the winner only on STRICT improvement, so
// ties keep the earliest index. That law lives in the minted sampler's
// on-card kernel (sample_fwd.py); no host form of it may exist.

#[cfg(test)]
mod rope_tests {
    use super::rope_cos_sin;

    /// The RoPE cos/sin table MUST repeat the half-frequencies (cos[i]==cos[i+half], sin likewise) so each
    /// rotation pair (d, d+half) shares one angle — the property the Kani `rope_forms_2d_rotation_per_pair`
    /// harness assumes (proven there: repetition + the ACTUAL `rope_p_entry` P ⇒ a proper norm-preserving
    /// 2D rotation). This test ties that modeled repetition to the ACTUAL `rope_cos_sin` output.
    /// `rope_cos_sin` uses libm `sin_cos` (the float ALU leaf, un-Kani-able), so the repetition — entangled
    /// with trig in the code — is locked here at the actual-code level (the Kani-analog for trig code, like
    /// the shim's C++ `static_assert`). Fail-first: dropping the `cos[i+half]=cos[i]` assignment breaks it.
    #[test]
    fn rope_cos_sin_repeats_half_frequencies() {
        for &(pos, hd, theta) in &[
            (0u32, 128usize, 1e7f32), // granite pos 0
            (1, 128, 1e7),
            (64, 128, 1e7), // granite decode step
            (255, 128, 1e7),
            (5, 64, 1e4), // a different hd/theta
        ] {
            let (cos, sin) = rope_cos_sin(pos, hd, theta);
            let half = hd / 2;
            for i in 0..half {
                assert_eq!(
                    cos[i].to_bits(),
                    cos[i + half].to_bits(),
                    "cos repeat pos={pos} hd={hd} i={i}"
                );
                assert_eq!(
                    sin[i].to_bits(),
                    sin[i + half].to_bits(),
                    "sin repeat pos={pos} hd={hd} i={i}"
                );
            }
        }
    }
}
