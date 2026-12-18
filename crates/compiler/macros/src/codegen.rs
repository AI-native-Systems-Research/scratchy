// SPDX-License-Identifier: Apache-2.0
//! Codegen: emit the per-(model × workload) forward fn + the
//! concrete `Weights` struct + `Weights::load` the caller uses.
//!
//! Scratchy owns weight loading. From the DSL + solver-picked Impls
//! the compiler knows every weight the forward needs — including
//! which fused Impls (e.g. `FusedQkvRopeCacheImpl`) want packed
//! weights built by concatenating multiple safetensors entries. So
//! the emitted module contains both:
//!
//! - `pub struct Weights { … }` — one field per unique `WeightAccessor`
//!   across every picked Impl in every workload tape_index. A fused
//!   accessor's field is one linear packed from its sources' rows at
//!   load time.
//! - `impl Weights { pub fn load(gw, stream) -> Result<Self> }` —
//!   reads safetensors via `GpuWeights` and produces the packed
//!   struct.
//! - `pub unsafe fn forward_m_<N>(wm: &Weights, ctx, device) -> OwnedTensor`
//!   per workload tape_index, plus a `forward(wm, ctx, device, num_tokens)`
//!   dispatcher.
//!
//! The caller's entire integration is two calls: `Weights::load(...)`
//! at startup and `forward(...)` per step.

use std::collections::BTreeMap;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Ident;

use crate::classified::{OpKind, Program, UnrollIndex, WeightId};
use crate::config::ModelParams;
use crate::fuf::{Fuf, FufInput, TileId};
use crate::quantization::{PackedRow, PackedWidth, Storage};
use crate::weight_vocab::{WeightAccessor, WeightKind};
use crate::workload::{WorkloadPoint, WorkloadPoints};

// ── Weights struct + loader emission ─────────────────────────────

/// Translate a DSL weight path (+ optional index) to the prefix the
/// safetensors file uses (without the trailing `.weight` / `.bias`).
///
/// HF decoder-only convention:
/// - `lm_head` → `lm_head`
/// - indexed weight like `self_attn.q_proj[L]` → `model.layers.<L>.self_attn.q_proj`
/// - other top-level (`embed_tokens`, `norm`, …) → `model.<dotted>`
///
/// Architectures that diverge (e.g. some models wrap lm_head in a
/// `model.` prefix) can override via a future per-arch conventions
/// mechanism; this covers Llama, Qwen2, Mistral, Gemma2.
pub(crate) fn safetensors_prefix(
    naming: crate::classified::WeightNaming<'_>,
    arch: &crate::arch_spec::DeclaredArchSpec,
    id: WeightId,
    index: Option<UnrollIndex>,
) -> String {
    let decoder_root = arch.decoder_root();
    let vision_layout = arch.safetensors.as_ref();
    // Weights at the checkpoint's top level beside the decoder root (as `lm_head`).
    let top_level = &arch.top_level_weights;
    // DSL idents can't start with a digit, so paths like
    // `merger.mlp.0` are written `merger.mlp_0` in the body /
    // manifest; translate `_<digit>` suffixes back to `.<digit>`
    // for the on-disk safetensors key (which uses Python-attribute
    // dotted form, including numeric submodule indices).
    let segs: Vec<String> = naming
        .weights
        .path(id)
        .iter()
        .map(|seg| translate_digit_suffix(seg))
        .collect();
    // DSL-leaf → disk-leaf rename (Gemma4: `self_attn.q_proj_global`
    // shares the on-disk leaf `self_attn.q_proj` with the sliding
    // class at a different shape; LocateAnything: the projector's
    // `linear_1`/`linear_2` disk leaves can't be named in the DSL —
    // a trailing `_<digit>` reads as a layer index — so
    // `mm.proj_in`/`mm.proj_out` rename here; GLM-4.5: the mid-path
    // `mlp.shared_expert → mlp.shared_experts`). Whole-segment,
    // longest-key-wins matching on the dotted DSL path
    // (`Program::rename_dotted`), applied BEFORE the vision subtree
    // resolution below so renamed segments flow into subtree paths.
    let joined = naming.rename_dotted(&segs.join("."));
    let segs: Vec<String> = joined.split('.').map(str::to_string).collect();
    let is_vision = matches!(naming.prelude, crate::classified::Prelude::Vision);
    if is_vision {
        // The per-arch vision layout is a REQUIRED declaration
        // (`const SAFETENSORS` on the carrier mod) — enforced at
        // config parse, so absence here is a compiler bug, not a
        // config gap.
        // Per-MODEL layout (`model.arch.safetensors` at the call site) —
        // NOT a crate-global: sibling variants of one arch can drift
        // (mlx_vlm repacks `visual.*` as `vision_tower.*`), and a
        // models[0]-keyed layout poisons every other variant's paths.
        let layout = vision_layout.expect("vision safetensors layout enforced at config parse");
        // Subtree override: when the DSL path's first segment maps
        // to a sibling subtree on disk, the override fully replaces
        // the `<default_root>(.<layered_subpath>.{l})?` prefix and
        // the matching subtree is treated as unindexed (today no
        // subtree consumer is per-block; add a per-subtree indexed
        // flag if a future arch needs it).
        if let Some(first) = segs.first()
            && let Some(disk) = layout.subtrees.get(first)
        {
            let rest = &segs[1..];
            return if rest.is_empty() {
                disk.clone()
            } else {
                format!("{disk}.{}", rest.join("."))
            };
        }
        return match index {
            Some(l) => format!(
                "{}.{}.{}.{}",
                layout.default_root, layout.layered_subpath, l, joined
            ),
            None => format!("{}.{}", layout.default_root, joined),
        };
    }
    // The decoder tree sits under `decoder_root`
    // ([`crate::arch_spec::DeclaredArchSpec::decoder_root`]): `model` for
    // HF decoders, `language_model.model` for Gemma3-MM-style wrappers,
    // `backbone` for Nemotron-H, the file's top level for a head stored bare
    // (an MLX multi-token-prediction drafter). `lm_head` sits beside that
    // tree at the file's top level in every checkpoint ordering.
    match (index, joined.as_str()) {
        (_, "lm_head") => "lm_head".to_string(),
        (None, w) if top_level.iter().any(|t| t == w) => w.to_string(),
        (Some(l), _) => under_root(&decoder_root, &format!("layers.{l}.{joined}")),
        (None, _) => under_root(&decoder_root, &joined),
    }
}

/// `rest` under `root` (`<root>.<rest>`), or `rest` itself for the empty (top-level) root.
pub(crate) fn under_root(root: &str, rest: &str) -> String {
    match root {
        "" => rest.to_string(),
        root => format!("{root}.{rest}"),
    }
}

/// The on-disk prefix `model` loads the lent weight `w` from: what a multi-token-prediction head
/// borrows from its target is found under the target's prefix and placed under the head's.
/// A tied lm_head loads from the embedding table. `None` when the program has no such weight.
pub fn lent_weight_prefix(
    program: &Program,
    fuf: &crate::fuf::Fuf,
    model: &crate::config::ModelParams,
    w: scratchy_forward_compiler::LentWeight,
) -> Option<String> {
    let id = lent_weight_id(program, fuf, model, w)?;
    Some(safetensors_prefix(
        program.weight_naming(),
        &model.arch,
        id,
        None,
    ))
}

/// The DSL weight `model` holds the lent weight `w` in: what a multi-token-prediction head borrows
/// from its target, which every arch reports of its own so a target's can be read off the loaded
/// model. A tied lm_head is the embedding table. `None` when the program has no such weight.
pub fn lent_weight_id(
    program: &Program,
    fuf: &crate::fuf::Fuf,
    model: &crate::config::ModelParams,
    w: scratchy_forward_compiler::LentWeight,
) -> Option<WeightId> {
    use scratchy_forward_compiler::LentWeight;
    // A head borrowing a subset (`borrows`, arch.json) reports none of the rest.
    let borrowed =
        |name: &str| (model.arch.borrows.as_ref()).is_none_or(|b| b.iter().any(|n| n == name));
    // The embedding table, wherever this arch keeps it: the table its Embed op reads, named as
    // the arch names it (Llama `embed_tokens`, Nemotron `embeddings`) — not a hardcoded name, or
    // a target naming it apart could not lend it. A tied lm_head shares that buffer.
    let embed = || {
        let role = crate::quantization::embed_table_role(program, fuf);
        let segs: Vec<&str> = role.split('.').collect();
        program.weights.find(&segs)
    };
    match w {
        LentWeight::LmHead if !borrowed("lm_head") => None,
        LentWeight::LmHead if !model.tie_word_embeddings => program.weights.find(&["lm_head"]),
        // A head with an embedding of its own names its target's apart.
        LentWeight::EmbedTokens if program.weights.find(&["target_embed_tokens"]).is_some() => {
            program.weights.find(&["target_embed_tokens"])
        }
        LentWeight::EmbedTokens | LentWeight::LmHead => embed(),
    }
}

/// Translate trailing `_<digits>` in a DSL path segment back to
/// `.<digits>` so safetensors keys like `mlp.0` round-trip through
/// the DSL's ident-only path syntax.
fn translate_digit_suffix(seg: &str) -> String {
    if let Some(idx) = seg.rfind('_')
        && idx + 1 < seg.len()
        && seg[idx + 1..].chars().all(|c| c.is_ascii_digit())
    {
        format!("{}.{}", &seg[..idx], &seg[idx + 1..])
    } else {
        seg.to_string()
    }
}

/// How the `Weights::load` method constructs a field from safetensors.
#[derive(Clone)]
enum FieldLoad {
    /// A norm: its tensors at their names and extents, and its eps.
    Norm(crate::stored::NormLoad),
    /// A bare tensor (an `nn.Parameter`): gpt-oss's per-layer attention sinks, a DFlash2
    /// drafter's per-layer convolution base kernels and its selector's codebooks. Never
    /// quantized, so [`packed_tensors_of`] lists no row for it.
    Tensor(crate::stored::TensorLoad),
    /// A linear or an embedding table, held at its storage: the generated `__stored` struct of
    /// its roles, each taken at the suffix and element its storage states.
    Stored(Box<crate::stored::StoredLoad>),
    /// A weight bundle, each of its roles held at its storage (`__stored`).
    Bundle(crate::stored::BundleLoad),
}

/// The weights this field load reads packed, each at the [`PackedWidth`] its load reads.
///
/// ⛔ SINGLE SOURCE OF TRUTH for the fingerprint's packed-width table. The widths are read
/// straight off the `FieldLoad` the loader is about to be handed — its storage's — not
/// re-derived, so the compiled fingerprint cannot claim a width the loader won't use. A second
/// resolver that merely *agreed* in the cases we tested is what made #202's gate need a
/// hand-maintained patch table for Gemma-4's router.
///
/// Stems are exact on-disk paths (the prefixes are layer-0 concrete, the same ones
/// `layer_names` derives every layer's names from), so the runtime does equality,
/// never suffix matching: `mlp.gate_proj` can never collide with `switch_mlp.gate_proj`.
///
/// A bundle lists each role it reads packed, and each packed bank its checkpoint holds
/// pre-stacked ([`crate::stored::BundleLoad::packed_rows`]): the expert widths are load-bearing
/// (Nemotron-3-Super's OptiQ map and a uniform 4-bit one agree on every other width; gpt-oss's
/// b2-attn4/b3-attn4 preset pair differs ONLY in expert bits). A bank held per expert is named
/// per expert, and is not listed.
fn packed_tensors_of(fl: &FieldLoad) -> Vec<PackedRow> {
    match fl {
        FieldLoad::Stored(load) => match load.storage.packed_width() {
            Some(width) => (load.prefixes().iter())
                .map(|stem| PackedRow {
                    stem: stem.clone(),
                    width: width.clone(),
                })
                .collect(),
            None => Vec::new(),
        },
        FieldLoad::Bundle(load) => load.packed_rows(),
        _ => Vec::new(),
    }
}

/// Collapse exact per-layer rows into one row per role wherever every layer agrees on its
/// width, by replacing the layer index with `*`.
///
/// Keeps the table at one row per role for a uniform checkpoint (17 for qwen3.5, not 40 x 17)
/// while staying exact: a role whose width VARIES by layer — MLX mixed/dynamic, i.e. OptiQ —
/// keeps its concrete per-layer rows, because starring it would claim layer 0's width for all
/// 40 layers.
fn compress_packed_rows(rows: Vec<PackedRow>) -> Vec<PackedRow> {
    /// Replace a path's layer index with `*`. The FIRST all-digits segment is
    /// the layer slot (`model.layers.7.…`, `visual.blocks.7.…`); rows arrive one
    /// per concrete layer, so this must match any index, not just layer 0.
    fn starred(name: &str) -> Option<String> {
        let segments: Vec<&str> = name.split('.').collect();
        let at = segments
            .iter()
            .position(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))?;
        let mut out = segments;
        out[at] = "*";
        Some(out.join("."))
    }
    let mut widths: std::collections::BTreeMap<String, std::collections::BTreeSet<&PackedWidth>> =
        Default::default();
    for row in &rows {
        if let Some(pat) = starred(&row.stem) {
            widths.entry(pat).or_default().insert(&row.width);
        }
    }
    let mut out: Vec<PackedRow> = Vec::new();
    for row in &rows {
        match starred(&row.stem) {
            // One width across every layer of this role — one starred row.
            Some(stem) if widths.get(&stem).is_some_and(|w| w.len() == 1) => {
                if !out.iter().any(|r| r.stem == stem) {
                    out.push(PackedRow {
                        stem,
                        width: row.width.clone(),
                    });
                }
            }
            // Per-layer variation, or not layered at all — keep it concrete.
            _ => out.push(row.clone()),
        }
    }
    out.sort();
    out.dedup();
    out
}

/// The bundle `accessor` reads (its one source weight's), derived, and each of its roles' extents
/// under the model's bounds (`None` for a role its kind has none of).
struct DerivedBundle {
    bundle: crate::bundles::Bundle,
    extents: Vec<Vec<usize>>,
}

impl DerivedBundle {
    fn of(accessor: &WeightAccessor, program: &Program, model: &ModelParams) -> Self {
        let (src, _) = accessor.source_weights[0];
        let path = program.weights.path(src).join(".");
        let config = crate::bundles::BundleConfig {
            bounds: &model.bounds,
            activation: &model.expert_activation,
        };
        let mut derived = crate::bundles::derive(program, &config)
            .unwrap_or_else(|e| panic!("`{}`: its bundles: {e}", model.source_stem));
        let bundle = derived.remove(&path).unwrap_or_else(|| {
            panic!(
                "accessor `{}`: `{path}` is no bundle an op reads whole, to size its loader by",
                accessor.name
            )
        });
        let extents = (bundle.kind.roles().iter().zip(&bundle.roles))
            .map(|(role, shape)| {
                (shape.iter())
                    .map(|d| {
                        let v =
                            crate::shape::eval_closed_dim(d, &model.bounds).unwrap_or_else(|| {
                                panic!(
                                    "`{path}.{}`: {d:?} names a bound `{}` lacks",
                                    role.name(),
                                    model.source_stem
                                )
                            });
                        v as usize
                    })
                    .collect()
            })
            .collect();
        Self { bundle, extents }
    }

    /// The extents of its role `role`.
    fn role(&self, role: crate::bundles::BundleRole) -> Option<Vec<usize>> {
        let at = self.bundle.kind.roles().iter().position(|r| *r == role)?;
        Some(self.extents[at].clone())
    }
}

/// Whether `accessor` is a tied `lm_head`: the model ties its head to its embedding
/// (`tie_word_embeddings`) and this is the one-source accessor at the head's role, so it loads no
/// tensor of its own and reads the `embed_tokens` field's.
fn ties_to_embedding(model: &ModelParams, accessor: &WeightAccessor, prefixes: &[String]) -> bool {
    crate::quantization::is_tied_head(model, &accessor.name.to_string())
        && matches!(prefixes, [prefix] if prefix == crate::config::LM_HEAD_ROLE
            || prefix
                .strip_suffix(crate::config::LM_HEAD_ROLE)
                .is_some_and(|p| p.ends_with('.')))
}

/// The load of a linear or an embedding table, held at its storage: a tied head as its
/// embedding's own struct, else its sources' rows in order (each source's own, or the parts a
/// weights manifest packs it from). Its storage is its source weight's, `schemes.json`'s `dense`
/// where no scheme quantizes it; its rows and inner dim (`K`, which the load checks each tensor's
/// extent against) and whether it carries a bias are the arch's weights manifest's.
fn stored_load(
    accessor: &WeightAccessor,
    prefixes: Vec<String>,
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
) -> FieldLoad {
    use crate::stored::{Checkpoint, StoredLoad, StoredSource};
    let (wid, index) = accessor.source_weights[0];
    let tied = ties_to_embedding(model, accessor, &prefixes);
    // Resolved at the source weight's unrolled layer index — MLX mixed/dynamic quant (OptiQ)
    // varies bits per numbered layer. A tied head is its table's, which is no layer's.
    let at = if tied { None } else { index };
    let storage = crate::quantization::storage_for_weight(program, fuf, wid, at, model);
    if tied {
        let embed = syn::Ident::new("embed_tokens", proc_macro2::Span::call_site());
        return FieldLoad::Stored(Box::new(StoredLoad {
            storage,
            source: StoredSource::Tied(embed),
        }));
    }
    let table = accessor.kind == WeightKind::Embedding;
    // Each source: its rows, its inner dim, whether it carries a bias, and its parts.
    let sources = (accessor.source_weights.iter().zip(&prefixes)).map(|(&(wid, _), prefix)| {
        let segments = program.weights.path(wid);
        let dotted = segments.join(".");
        let shape = manifest.lookup(segments).unwrap_or_else(|| {
            panic!(
                "accessor `{}`: weight `{dotted}` missing from weights manifest, whose extents a \
                 stored weight's tensors are checked against",
                accessor.name,
            )
        });
        let dim = |d: &crate::dim::Dim| {
            crate::shape::eval_closed_dim(d, &model.bounds).unwrap_or_else(|| {
                panic!(
                    "accessor `{}`: can't resolve `{dotted}`'s extents",
                    accessor.name
                )
            }) as u32
        };
        // A table's `[vocab, hidden]`, its rows the vocab; a matmul's `[K, N]`; or a per-head
        // matmul's `[heads, K, N]` blocks, held as their `heads · N` rows.
        let (rows, k) = match (table, shape.as_slice()) {
            (true, [vocab, hidden]) => (dim(vocab), dim(hidden)),
            (false, [k, n]) => (dim(n), dim(k)),
            (false, [h, k, n]) => (dim(h) * dim(n), dim(k)),
            _ => panic!(
                "accessor `{}`: stored source weight `{dotted}` has shape len {} (expected \
                 `[vocab, hidden]` for a table, `[K, N]` for a matmul, or `[heads, K, N]` for a \
                 per-head matmul's blocks; its kind is {:?})",
                accessor.name,
                shape.len(),
                accessor.kind,
            ),
        };
        // A stored axis the manifest zero-pads to a multiple of 8 at load (`__pad_to_mult8__`):
        // 0 its rows, 1 its inputs.
        let (mut rows, mut k) = (rows, k);
        for hint in manifest.pad_to_mult8.iter().filter(|h| h.weight == dotted) {
            let axis = match hint.dim {
                0 => &mut rows,
                _ => &mut k,
            };
            *axis = axis.div_ceil(8) * 8;
        }
        let mut bias_path = segments.to_vec();
        bias_path.push("bias".to_string());
        let bias = manifest.lookup(&bias_path).is_some();
        // A weight the manifest packs from several on-disk projections' rows.
        let parts = match manifest.packed_concats.get(&dotted) {
            Some(parts) => {
                let stem = prefix.strip_suffix(dotted.as_str()).unwrap_or_else(|| {
                    panic!(
                        "accessor `{}`: prefix `{prefix}` does not end in its packed weight \
                         `{dotted}`",
                        accessor.name,
                    )
                });
                parts.iter().map(|p| format!("{stem}{p}")).collect()
            }
            None => vec![prefix.clone()],
        };
        (rows, k, bias, parts)
    });
    let sources: Vec<(u32, u32, bool, Vec<String>)> = sources.collect();
    let (_, k, bias, _) = &sources[0];
    let (k, bias) = (*k, *bias);
    if let Some((_, other, _, parts)) = sources.iter().find(|(_, other, _, _)| *other != k) {
        panic!(
            "accessor `{}`: its sources' rows are packed into one weight, but `{}` holds rows of \
             {other} inputs where the first's hold {k}",
            accessor.name, parts[0],
        );
    }
    if sources.iter().any(|(_, _, b, _)| *b != bias) {
        panic!(
            "accessor `{}`: its sources' rows are packed into one weight, but only some of them \
             carry a bias",
            accessor.name,
        );
    }
    FieldLoad::Stored(Box::new(StoredLoad {
        storage,
        source: StoredSource::Checkpoint(Checkpoint {
            rows: sources.iter().map(|(rows, ..)| rows).sum(),
            k,
            bias,
            prefixes: sources.into_iter().flat_map(|(.., parts)| parts).collect(),
        }),
    }))
}

/// The load of a weight bundle held at its storages (a routed MoE, Gemma 4's experts and router):
/// each role of its kind as its layout puts it, its extents its derived role's, into its field
/// family's type.
/// - An expert projection is a bank at its own storage (`schemes.json`'s `dense` where its
///   scheme quantizes none; under a per-module map, the projection's own width,
///   [`crate::quantization::moe_expert_storages`]), from where its checkpoint puts it: a quantized
///   checkpoint's as its scheme's exporter lays it out (`experts`), a dense one's as its naming
///   fuses it, or each expert's own.
/// - A linear its op reads dense is at its own storage ([`crate::quantization::role_storage`]),
///   dequantized at load where that quantizes it.
/// - A tensor is taken as stored.
fn bundle_load(
    accessor: &WeightAccessor,
    prefixes: Vec<String>,
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
) -> FieldLoad {
    use crate::bundles::{BundleRole, ExpertNaming};
    use crate::stored::{Bank, BankLayout, BundleLoad, RoleLoad};
    use scratchy_tensors::bundle_roles::Layout;
    let [prefix] = &prefixes[..] else {
        panic!(
            "accessor `{}`: a bundle loads one source weight, not {}",
            accessor.name,
            prefixes.len()
        );
    };
    let (wid, index) = accessor.source_weights[0];
    let derived = DerivedBundle::of(accessor, program, model);
    let kind = derived.bundle.kind;
    let extents = |role: BundleRole| -> Vec<u32> {
        let extents = derived.role(role).unwrap_or_else(|| {
            panic!(
                "accessor `{}`: its {kind:?} bundle derives no {role:?}",
                accessor.name
            )
        });
        extents.into_iter().map(|d| d as u32).collect()
    };
    let stored = crate::quantization::scheme_storage_for_weight(program, fuf, wid, index, model);
    // Each projection's own storage (an OptiQ map's per-projection widths): the one resolver's,
    // [`crate::quantization::moe_expert_storages`], at the bundle's DSL path.
    let projections = stored.and_then(|(qc, _)| {
        let body = crate::config::expert_body(&model.expert_activation).ok()?;
        let dotted = program.weights.path(wid).join(".");
        Some(crate::quantization::moe_expert_storages(
            program, qc, &dotted, index, body,
        ))
    });
    let bank = |naming: ExpertNaming, role: BundleRole| -> Bank {
        let expert_stem = || {
            naming.expert_stem(prefix).unwrap_or_else(|| {
                panic!(
                    "accessor `{}`: prefix `{prefix}` is not of its {naming:?} bank's naming",
                    accessor.name
                )
            })
        };
        use crate::quantization::{ExpertLayout, Storage};
        let (layout, stem, storage) = match stored {
            Some((qc, storage)) => {
                let storage = match projections {
                    Some(banks) => (banks.of(role).cloned()).unwrap_or_else(|| {
                        panic!("its {naming:?} bank has no {role:?} projection")
                    }),
                    None => storage.clone(),
                };
                match qc.experts {
                    ExpertLayout::Stacked => (
                        BankLayout::Stacked,
                        match naming.stacked_infix() {
                            Some(infix) => format!("{prefix}.{infix}"),
                            None => prefix.clone(),
                        },
                        storage,
                    ),
                    ExpertLayout::PerExpert => (BankLayout::PerExpert, expert_stem(), storage),
                }
            }
            None => match naming.fused() {
                [] => (BankLayout::PerExpert, expert_stem(), Storage::dense()),
                fused => (BankLayout::Fused(fused), expert_stem(), Storage::dense()),
            },
        };
        let [experts, k, n] = extents(role)[..] else {
            panic!(
                "accessor `{}`: its {role:?} bank is not `[experts, in, out]`",
                accessor.name
            );
        };
        let leaf = match layout {
            BankLayout::PerExpert => naming.per_expert(role),
            BankLayout::Stacked | BankLayout::Fused(_) => naming.proj(role),
        };
        Bank {
            role,
            storage,
            layout,
            stem,
            leaf: leaf
                .unwrap_or_else(|| panic!("its {naming:?} bank names no {role:?} projection")),
            experts,
            rows: n,
            k,
        }
    };
    let roles = (kind.roles().iter())
        .map(|&role| match role.layout(derived.bundle.naming) {
            Some(Layout::ExpertProj(naming, role)) => RoleLoad::Bank(bank(naming, role)),
            Some(layout @ (Layout::Linear(leaf) | Layout::Param(leaf))) => {
                let [k, n] = extents(role)[..] else {
                    panic!(
                        "accessor `{}`: its {role:?} is not a matrix `[in, out]`",
                        accessor.name
                    );
                };
                RoleLoad::Dense {
                    role,
                    path: format!("{prefix}.{leaf}"),
                    storage: crate::quantization::role_storage(
                        program, fuf, wid, index, model, layout,
                    ),
                    rows: n,
                    k,
                }
            }
            Some(Layout::Tensor(leaf, read)) => RoleLoad::Tensor {
                role,
                path: format!("{prefix}.{leaf}"),
                shape: extents(role),
                read,
            },
            Some(Layout::Conv(leaf)) => {
                let [channels, taps] = extents(role)[..] else {
                    panic!(
                        "accessor `{}`: its {role:?} is not a conv `[channels, taps]`",
                        accessor.name
                    );
                };
                RoleLoad::Conv {
                    role,
                    path: format!("{prefix}.{leaf}.weight"),
                    shape: [channels, taps],
                }
            }
            None => panic!(
                "accessor `{}`: its {kind:?} bundle's {role:?} is held at no storage",
                accessor.name
            ),
        })
        .collect();
    let family = crate::weight_bindings::stored_alias(&accessor_base_layer(accessor).0);
    FieldLoad::Bundle(BundleLoad {
        kind,
        roles,
        family: format_ident!("{family}"),
    })
}

/// The codes, `(bits, group)`, a field loaded by `plan` keeps packed on device: a stored
/// weight's ([`crate::stored::StoredLoad::packed_codes`]). `None` for any other load.
fn packed_codes_of(plan: &FieldLoad) -> Option<(u32, u32)> {
    match plan {
        FieldLoad::Stored(load) => load.packed_codes(),
        _ => None,
    }
}

/// The model's activation dtype: no arch overrides it.
const ACT_DTYPE: scratchy_ir::model_facts::ActDtype = scratchy_ir::model_facts::ActDtype::Bf16;

/// The dtype the model's checkpoint states its scales, biases and norm gains in, which its
/// kernels read them typed as: F16 (Llama-3.x, Qwen2.5, SmolLM) unless the arch declares BF16
/// (`scale_dtype`, as the Qwen3 family does; a repack overrides it by the `scale_dtype` drift key).
fn scale_dtype(model: &ModelParams) -> scratchy_ir::model_facts::ScaleDtype {
    use scratchy_ir::model_facts::ScaleDtype;
    match model.arch.scale_dtype.as_deref() == Some("bf16") {
        true => ScaleDtype::Bf16,
        false => ScaleDtype::F16,
    }
}

/// Distill a `WeightAccessor` into its field-load plan, by the kind the tape reads it as: a
/// linear or an embedding table held at its storage, a bundle at its roles', a norm, a recurrent
/// mixer's weights, or a bare tensor.
fn plan_field_load(
    accessor: &WeightAccessor,
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
) -> FieldLoad {
    use crate::stored::NormForm;
    let prefixes: Vec<String> = accessor
        .source_weights
        .iter()
        .map(|(id, idx)| safetensors_prefix(program.weight_naming(), &model.arch, *id, *idx))
        .collect();
    let one = |what: &str| -> String {
        let [prefix] = &prefixes[..] else {
            panic!(
                "{what} accessor `{}` with {} sources (expected 1)",
                accessor.name,
                prefixes.len()
            );
        };
        prefix.clone()
    };
    match accessor.kind {
        WeightKind::Linear | WeightKind::Embedding => {
            stored_load(accessor, prefixes, program, fuf, model, manifest)
        }
        WeightKind::GemmaSwitchGlu
        | WeightKind::GemmaRouter
        | WeightKind::FusedMoe
        | WeightKind::SharedFusedMoe
        | WeightKind::GptOssMoe
        | WeightKind::GatedDeltaNet => bundle_load(accessor, prefixes, program, fuf, model),
        // A bare `GpuTensor` field (gpt-oss's sinks, a DFlash2 drafter's convolution kernels and
        // codebooks), read verbatim.
        WeightKind::AttnSinks | WeightKind::Tensor => {
            let name = accessor.leaf.name(&one("bare tensor"));
            let numel = (manifest_extents(accessor, program, model, manifest).iter())
                .map(|&d| u64::from(d))
                .product();
            FieldLoad::Tensor(crate::stored::TensorLoad { name, numel })
        }
        WeightKind::RmsNorm => {
            let gain = accessor.leaf.name(&one("RmsNorm"));
            norm_load(accessor, gain, NormForm::Rms, program, model, manifest)
        }
        // A LayerNorm is a module's: its `.weight` gain and its `.bias`, which its `BiasAdd`
        // reads (a centred norm with no bias consumer is an RmsNorm).
        WeightKind::LayerNorm => {
            let prefix = one("LayerNorm");
            let (gain, bias) = (format!("{prefix}.weight"), format!("{prefix}.bias"));
            norm_load(
                accessor,
                gain,
                NormForm::Layer { bias },
                program,
                model,
                manifest,
            )
        }
        // The rotary is planted directly by `emit_weights_struct`, never through this walk.
        WeightKind::CosSin => panic!(
            "accessor `{}`: a rotary table is no field this walk loads",
            accessor.name
        ),
    }
}

/// A norm's load: its `gain` tensor (and its form's), each of the extent the weights manifest
/// states for its weight, and its eps. `rms_norm_eps` reads a LayerNorm's too: its chain takes
/// `layer_norm_eps` (CommandR), `norm_eps` (ModernBERT) and `vision_norm_eps` (Qwen2-VL,
/// Qwen2.5-VL, SigLIP).
fn norm_load(
    accessor: &WeightAccessor,
    gain: String,
    form: crate::stored::NormForm,
    program: &Program,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
) -> FieldLoad {
    let len = match manifest_extents(accessor, program, model, manifest)[..] {
        [len] => len,
        ref shape => panic!(
            "accessor `{}`: a norm's weight is {shape:?} in the weights manifest, not one extent",
            accessor.name,
        ),
    };
    FieldLoad::Norm(crate::stored::NormLoad {
        form,
        gain,
        len,
        eps: rms_norm_eps(model),
    })
}

/// The extents the weights manifest states for `accessor`'s weight, which its tensors are checked
/// against at load.
fn manifest_extents(
    accessor: &WeightAccessor,
    program: &Program,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
) -> Vec<u32> {
    let segments = program.weights.path(accessor.source_weights[0].0);
    let dotted = segments.join(".");
    let shape = manifest.lookup(segments).unwrap_or_else(|| {
        panic!(
            "accessor `{}`: weight `{dotted}` missing from the weights manifest, whose extents its \
             tensors are checked against",
            accessor.name,
        )
    });
    (shape.iter())
        .map(|d| {
            crate::shape::eval_closed_dim(d, &model.bounds).unwrap_or_else(|| {
                panic!(
                    "accessor `{}`: can't resolve `{dotted}`'s extents",
                    accessor.name
                )
            }) as u32
        })
        .collect()
}

pub(crate) fn rms_norm_eps(model: &ModelParams) -> f32 {
    // HF configs carry `rms_norm_eps` (RMSNorm convention used by
    // Llama/Qwen2/Mistral/etc.) or `layer_norm_eps` (CohereLayerNorm
    // convention used by CommandR). Both name the same numerical
    // role — the eps inside the row-normalization kernel — so the
    // RmsNorm-typed weight loader accepts either. Reads the parsed
    // `scalars` table (every numeric config field, populated from the
    // NORMALIZED view — `normalize_hf_config` hoists nested
    // `text_config`) rather than re-parsing `source_path`: a raw
    // re-read sees only top-level keys, so a verbatim VL-wrapper
    // config (Qwen3.5 / Qwen3.5-MoE) would silently fall back to
    // 1e-5 while the checkpoint uses 1e-6.
    let read = |key: &str| model.scalars.get(key).map(|&x| x as f32);
    read("rms_norm_eps")
        .or_else(|| read("layer_norm_eps"))
        .or_else(|| read("vision_norm_eps"))
        .unwrap_or(1e-5)
}

/// Runtime RMSNorm gain offset for zero-centered (Gemma-style) norms.
/// When the config sets `"rms_norm_zero_centered": true` (Gemma2/3,
/// Qwen3.5/3.6/Next — input/post/final layernorms + per-head q/k norm
/// store gains zero-centered, effective gain `1 + weight`), every RMSNorm
/// op carries it in its gain convention (`to_wavefront`'s `RmsNorm` arm) and
/// `NORM_WEIGHT_OFFSET` bakes it for the kernels that read no convention. The
/// GDN gated RMSNorm uses its own kernel and is unaffected. Default 0.0.
// `pub(crate)`: also consulted by a target's normed rope-append lowering
// (the synth norm prologue is only bit-correct for offset-0 models).
pub(crate) fn norm_weight_runtime_offset(model: &ModelParams) -> f32 {
    // Read the parsed `bounds` table (booleans land there as 0/1, and
    // `apply_arch_semantic_defaults` inserts the flag for the
    // Qwen3.5/3.6 family whose verbatim HF configs never carry it)
    // rather than re-parsing `source_path`, which sees only literal
    // top-level keys.
    if model
        .bounds
        .get("rms_norm_zero_centered")
        .copied()
        .unwrap_or(0)
        != 0
    {
        // The standard kernels fold `weight + 1.0`, assuming the checkpoint stores the gain
        // ZERO-CENTERED (`weight = gain - 1`, the HF convention). A scheme whose exporter stores
        // the full gain (`norm_gain: full`: `mlx_lm.convert` "sanitizes" these norms by
        // pre-adding 1.0, verified on `mlx-community/Qwen3.5-0.8B-MLX-4bit`, whose
        // `input_layernorm.weight` is exactly +1.0 vs the official bf16) folds nothing: another
        // +1.0 would double-count the offset (gain ≈1.7× too large). (GDN gated norm uses a
        // separate kernel with no offset and is unaffected either way.)
        let full_gain = (model.quantization.as_ref())
            .is_some_and(|qc| qc.norm_gain == crate::quantization::NormGain::Full);
        if full_gain { 0.0 } else { 1.0 }
    } else {
        0.0
    }
}

/// The routed experts' input width an ungated bank is packed at, probed at the last MoE
/// layer: the tensor spellings that may carry it, and the packed column count expected of
/// each. The one shape that tells a LatentMoE (experts on `moe_latent_size`) from a plain
/// one (experts on `hidden_size`) when both report one architecture string (Nemotron-H:
/// `NemotronHForCausalLM`) and share every other probed width — the latent projections only
/// one of them loads are not visible to the other.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpertInputProbe {
    /// The spellings of the width-carrying tensor, in probe order: the pre-stacked
    /// `switch_mlp.fc1` (mlx `SwitchMLP`'s own), then the per-expert names a conversion
    /// keeping nvidia's per-expert layout owns (`experts.0.fc1`, `experts.0.up_proj`) —
    /// the same chain `load_expert_projection` resolves. A checkpoint ships exactly one.
    tensors: Vec<String>,
    packed_cols: usize,
}

/// [`ExpertInputProbe`] for the model's last ungated `moe_block`: the experts' width is the op's
/// output (`sig_moe`), as many words as `fc1`'s own storage packs it into. `None` for a model
/// without an ungated bank.
fn expert_input_probe(
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
) -> Option<ExpertInputProbe> {
    use scratchy_subtile::subtile_ir::ExpertBody;
    let body = crate::config::expert_body(&model.expert_activation).ok()?;
    if !matches!(body, ExpertBody::Ungated(_)) {
        return None;
    }
    let (node, id, index, storage) = fuf
        .nodes
        .iter()
        .rev()
        .filter(|n| n.op == OpKind::Moe)
        .find_map(|n| {
            n.inputs.iter().find_map(|i| match i {
                FufInput::Weight { id, index, storage } => Some((n, *id, *index, storage)),
                _ => None,
            })
        })?;
    let width = node.outputs.first()?.last()?.clone();
    let k = *crate::weight_vocab::eval_shape_with(&vec![width], &model.bounds)?.first()? as usize;
    let prefix = safetensors_prefix(program.weight_naming(), &model.arch, id, index);
    // The bank's annotated storage is its `fc1`'s ([`crate::quantization::ExpertStorages::up`]).
    let (code, word) = storage.packing();
    let packed_cols = (k * code as usize).div_ceil(word as usize);
    Some(ExpertInputProbe {
        tensors: vec![
            format!("{prefix}.switch_mlp.fc1.weight"),
            format!("{prefix}.experts.0.fc1.weight"),
            format!("{prefix}.experts.0.up_proj.weight"),
        ],
        packed_cols,
    })
}

/// The table the fingerprint probes, by its path under the decoder root: the manifest entry of
/// shape `[vocab_size | embed_vocab_size, hidden_size]` (`embed_tokens` on the llama-style fleet,
/// ModernBERT's `embeddings.tok_embeddings`), `embed_tokens` where none is.
fn fingerprint_table(manifest: &crate::weights_manifest::WeightsManifest) -> &str {
    manifest
        .entries
        .iter()
        .find(|(_, shape)| {
            shape.len() == 2
                && matches!(&shape[0], crate::shape::Dim::Bound(s)
                    if s == "vocab_size" || s == "embed_vocab_size")
                && matches!(&shape[1], crate::shape::Dim::Bound(s) if s == "hidden_size")
        })
        .map_or("embed_tokens", |(k, _)| k.as_str())
}

/// The storage the table the fingerprint probes ([`fingerprint_table`]) is held at: the FUF's
/// annotation of the weight read at that path on disk — the gathered table, or a head read
/// straight from it (Gemma 4's drafter reads its own tied table only as its renamed `lm_head`,
/// gathering from the table its target lends it) — dense where no weight is read there.
fn fingerprint_table_storage(
    program: &Program,
    fuf: &Fuf,
    manifest: &crate::weights_manifest::WeightsManifest,
) -> Storage {
    let table = fingerprint_table(manifest);
    (fuf.nodes.iter().flat_map(|n| &n.inputs))
        .find_map(|input| match input {
            FufInput::Weight { id, storage, .. }
                if program.rename_dotted(&program.weights.path(*id).join(".")) == table =>
            {
                Some(Storage::clone(storage))
            }
            _ => None,
        })
        .unwrap_or_else(Storage::dense)
}

/// Emit a `fingerprint_matches(gw)` method body — the per-variant
/// check the arch-level dispatcher uses to auto-detect which
/// compiled model a runtime `GpuWeights` corresponds to. All values
/// are baked at macro-expansion time from `model.bounds` +
/// `model.quantization`; the runtime cost is a handful of
/// `gw.contains` / `gw.tensor_info` lookups.
///
/// Every quant check reads the storages' own facts: the variant's (its scheme's default, `dense`
/// without one) against every storage `schemes.json` states ([`Storage::every`]).
///
/// Checks:
/// 1. **Embedding shape** matches `(vocab_size, hidden_size)` from
///    config.json, its width packed as the table's own storage packs it (`embed`). Rules out
///    arches with a different width or vocab.
/// 2. **Last-layer tensor present** (`model.layers.{N-1}.self_attn.q_proj.<suffix>`)
///    where `suffix` marks the variant's storage: its scale's, where every linear is held at
///    it; its codes' otherwise.
/// 3. **Next-layer tensor absent** (same name with layer `N`). Rules
///    out larger compiled variants with the same suffix.
/// 4. **Codes present, other scales absent**: the leaf ships its codes at the variant's codes
///    suffix, and no scale a storage of another suffix holds; a variant that quantizes the
///    activation ships its activation scale where its storage states one, and none it would
///    ignore.
/// 5. **Scale block**: the leaf's scale tensor tiles its input as the storage's block does (an
///    packed group's count, one column for a whole-row scale).
/// 6. **RoPE base frequency** matches the `rope_theta` this variant
///    baked, when the config declared one and the caller supplied
///    one. The only discriminator for variant groups that are
///    identical on every axis above AND declare no `rope_scaling`
///    (granite 3.0 vs 3.1 vs 3.3; phi-4 vs phi-4-reasoning) — see
///    the `rope_theta_check` comment for why guessing wrong here is
///    silent rather than loud.
/// 7. **Per-role packed widths**. Every weight this variant reads
///    packed must be packed at the width its storage (the scheme's
///    default, overrides and per-module map) claims for its role. The only discriminator
///    for variants differing solely in that map — qwen3.5 vs
///    qwen3.6 35B-A3B, whose gates are 4- vs 8-bit with every other
///    axis identical. See the `packed_width_gate` comment.
/// 8. **Experts' input width** of an ungated bank ([`ExpertInputProbe`]) —
///    LatentMoE vs plain MoE under one architecture string, probed at
///    whichever spelling of the width-carrying tensor the checkpoint ships
///    (pre-stacked `switch_mlp.fc1` or a per-expert name).
fn emit_fingerprint_check(
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    packed_rows: &[PackedRow],
    expert_input: Option<&ExpertInputProbe>,
    embed: &Storage,
) -> TokenStream {
    let num_hidden_layers = model.text.layers.get() as u64;
    let hidden_size = *model
        .bounds
        .get("hidden_size")
        .unwrap_or_else(|| panic!("model `{}` missing `hidden_size`", model.source_stem));
    let vocab_size = *model
        .bounds
        .get("vocab_size")
        .unwrap_or_else(|| panic!("model `{}` missing `vocab_size`", model.source_stem));
    // The embedding table's rows: `vocab_size`, unless the model declares a wider table than its
    // logits (`embed_vocab_size`: a draft head that drafts over a prefix of its target's
    // vocabulary embeds every token).
    let embed_rows = model
        .bounds
        .get("embed_vocab_size")
        .copied()
        .unwrap_or(vocab_size);

    // The storage the variant holds its linears at, and whether a per-module map may leave one
    // (the fingerprint leaf among them) dense.
    let held = (model.quantization.as_ref()).map_or_else(Storage::dense, |qc| qc.default.clone());
    let mapped = (model.quantization.as_ref()).is_some_and(|qc| !qc.modules.is_empty());
    // The tensor that marks the variant's checkpoint on the fingerprint leaf: its scale, where
    // every linear is held at the default (an fp8 `.weight_scale`, an MLX-affine `.scales`); its
    // codes otherwise (dense, or a map that may leave the leaf dense).
    let suffix: &str = match (held.scale_suffix(), mapped) {
        (Some(scale), false) => scale,
        _ => &held.codes.suffix,
    };
    let every = Storage::every();

    let last_layer = num_hidden_layers.saturating_sub(1);
    // Per-arch decoder root for fingerprint-tensor names — the same
    // resolution [`safetensors_prefix`] keys the loader by, so the
    // fingerprint's `{dec_root}.embed_tokens.weight` /
    // `{dec_root}.layers.N.*` lookups name what the loader reads.
    let dec_root = model.arch.decoder_root();
    // Pick a layered tensor that ACTUALLY EXISTS ON DISK to use as the
    // fingerprint sniff. Packed parents come first (Phi-3 ships
    // `self_attn.qkv_proj.weight` on disk; ModernBERT ships
    // `attn.Wqkv.weight`; the per-slice virtual entries get carved at
    // load time, AFTER fingerprint matching). Then MLA archs (DeepSeek
    // V3) which use `q_a_proj` instead of `q_proj`. Then plain
    // `self_attn.q_proj` (llama-style decoder fleet) and finally
    // `attn.q_proj` (encoder-style without `self_` prefix). Without
    // this, the fingerprint misses and scratchy returns Ok(None) even
    // when it has a compiled variant for this arch.
    let fp_leaf_owned: String = if let Some(parent) = manifest
        .packed_splits
        .iter()
        .find(|(_, children)| {
            children
                .iter()
                .any(|c| c == "self_attn.q_proj" || c == "attn.q_proj")
        })
        .map(|(k, _)| k.clone())
    {
        parent
    } else if manifest.entries.contains_key("self_attn.q_a_proj") {
        "self_attn.q_a_proj".to_string()
    } else if manifest.entries.contains_key("self_attn.q_proj") {
        "self_attn.q_proj".to_string()
    } else if manifest.entries.contains_key("attn.q_proj") {
        "attn.q_proj".to_string()
    } else {
        "self_attn.q_proj".to_string()
    };
    // On disk under the arch's renames (nemotron-h: `attn.q_proj` →
    // `mixer.q_proj`), sniffed at the LAST layer that has it: a declared
    // block schedule (`attention_layers`) names it — nemotron-h's last
    // layer is a MoE block with no attention projection.
    let fp_leaf_owned =
        crate::classified::rename_dotted_under(&model.arch.weight_leaf_renames, &fp_leaf_owned);
    let fp_leaf: &str = fp_leaf_owned.as_str();
    let fp_layer = model
        .layer_sets
        .get("attention_layers")
        .and_then(|set| set.members().last().copied())
        .unwrap_or(last_layer);
    let last_tensor = under_root(&dec_root, &format!("layers.{fp_layer}.{fp_leaf}.{suffix}"));
    // The width this variant reads `fp_leaf` packed at, if it does at all (a per-module map may
    // leave it dense, or list it at a group of its own — gpt-oss OptiQ's attention is affine at
    // 64 under an MXFP4 section default of 32).
    let codes_suffix = held.codes.suffix.as_str();
    let fp_leaf_width = packed_rows.iter().find_map(|row| {
        let at = |layer: &str| under_root(&dec_root, &format!("layers.{layer}.{fp_leaf}"));
        (row.stem == at(&fp_layer.to_string()) || row.stem == at("*")).then_some(&row.width)
    });
    let one_past_tensor = under_root(
        &dec_root,
        &format!("layers.{num_hidden_layers}.{fp_leaf}.{suffix}"),
    );
    // The marker probes below read `fp_leaf`'s siblings at the FIRST layer that has it:
    // layer 0 on a uniform decoder, the first `attention_layers` member on a hybrid one (layer 0
    // is a Gated-DeltaNet / Mamba block there, and a probe of an absent leaf is inert).
    let marker_layer = model
        .layer_sets
        .get("attention_layers")
        .and_then(|set| set.members().first().copied())
        .unwrap_or(0);
    let marker = |suffix: &str| {
        under_root(
            &dec_root,
            &format!("layers.{marker_layer}.{fp_leaf}.{suffix}"),
        )
    };
    // The leaf's codes, at the variant's codes suffix: a checkpoint storing them under another
    // (a `.qweight`) is of a storage no variant reads.
    let codes_tensor = marker(codes_suffix);
    // A scale another storage holds and this variant's does not: an fp8 `.weight_scale` beside
    // codes of the same `.weight` suffix as dense bf16, an MLX `.scales` beside packed U32 codes
    // of that suffix too (an MLX 4bit checkpoint with a dense `embed_tokens`, the untied
    // `mlx-community/Meta-Llama-3-8B-Instruct-4bit`, would otherwise match the dense variant and
    // silently corrupt decoding), a block fp8 `.weight_scale_inv`. Each is the mark of another
    // variant's checkpoint.
    let scales: std::collections::BTreeSet<&str> =
        (every.iter()).filter_map(Storage::scale_suffix).collect();
    let foreign_scales = (scales.into_iter())
        .filter(|&scale| Some(scale) != held.scale_suffix())
        .map(|scale| {
            let tensor = marker(scale);
            quote! { if gw.contains(#tensor) { return false; } }
        });
    let foreign_scale_checks = quote! { #(#foreign_scales)* };
    // A variant that quantizes the activation reads its scale from where its storage states: a
    // stored one (a static checkpoint's pre-calibrated `.input_scale`) must ship, and one it would
    // compute must not (a static checkpoint's scale, which its storage has no role for). The
    // variants of one dense base differ in nothing else on disk.
    let act_checks: TokenStream = match &held.act {
        crate::quantization::Act::Unquantized => quote! {},
        crate::quantization::Act::Quantized { .. } => {
            let stored: std::collections::BTreeSet<&str> =
                (every.iter()).filter_map(Storage::act_suffix).collect();
            let checks = stored.into_iter().map(|act| {
                let tensor = marker(act);
                match held.act_suffix() == Some(act) {
                    true => quote! { if !gw.contains(#tensor) { return false; } },
                    false => quote! { if gw.contains(#tensor) { return false; } },
                }
            });
            quote! { #(#checks)* }
        }
    };

    // Safetensors variants keep the full tensor in memory (sharding
    // happens inside the codegen-emitted `_sharded` load helpers AFTER
    // `fingerprint_matches` runs), so the vocab literal stays whole.
    let vocab_lit = proc_macro2::Literal::usize_unsuffixed(embed_rows as usize);

    // HF-config disambiguator: variants of the same arch that share
    // on-disk tensor shapes (Phi-3-mini-4k vs Phi-3.5-mini-128k) only
    // differ in `rope_scaling.type` / its short/long factors. Both
    // are covered by `rope_scaling_type` + `rope_scaling_hash`
    // (below); `max_position_embeddings` is NOT checked because
    // mlx-community 4bit publishes a narrower context window than the
    // upstream base (`32768` vs `131072` on Qwen2.5-1.5B), and the
    // value doesn't drive forward-fn codegen — it's a runtime KV
    // sizing input. See `HfFingerprint`'s doc-comment.
    let max_pos_check: TokenStream = quote! {};
    let rope_scaling_expected: Option<&'static str> = match &model.rope_scaling {
        Some(crate::config::RopeScaling::Llama3 { .. }) => Some("llama3"),
        Some(crate::config::RopeScaling::LongRope { .. }) => Some("longrope"),
        Some(crate::config::RopeScaling::Yarn { .. }) => Some("yarn"),
        // Qwen2-VL / Qwen2.5-VL: `extract_rope_scaling` doesn't fold
        // `"mrope"` into a `RopeScaling` variant (it doesn't drive the
        // text-side `RotaryCache` — `mrope_section` lives on
        // `CanonicalParams::MROPE_SECTION` instead), but the fingerprint
        // still has to expect `Some("mrope")` from the live HF config
        // or the variant will reject its own checkpoint.
        None if model.mrope_section.is_some() => Some("mrope"),
        None => None,
    };
    let rope_scaling_check: TokenStream = match rope_scaling_expected {
        Some(kind) => quote! {
            // Manifest declares a non-trivial scaling; reject a
            // checkpoint whose HF config has a different (or absent)
            // rope_scaling.type.
            match hf.rope_scaling_type {
                Some(#kind) => {}
                None => {} // permissive when caller didn't supply it
                Some(_) => return false,
            }
        },
        None => quote! {
            // Manifest has no scaling; reject a checkpoint whose HF
            // config declares one (longrope / llama3). The
            // alphabetically-earlier variant's fingerprint would
            // otherwise win for a scaled checkpoint and bake the
            // wrong RoPE into its Weights.
            if hf.rope_scaling_type.is_some() {
                return false;
            }
        },
    };

    // RoPE base-frequency discriminator: reject a checkpoint whose declared
    // `rope_theta` isn't the one this variant BAKED.
    //
    // ⛔ THE ONLY THING SEPARATING SEVERAL IN-TREE VARIANT GROUPS. `rope_theta`
    // becomes a compile-time literal in `RotaryCache::new_from_stream` (see the
    // `rotary_load` emission), so matching the wrong variant silently applies the
    // wrong base frequency — every shape agrees, the load succeeds, and the model
    // emits fluent-looking token soup. `granite-3.0-2b-instruct` (10⁴) and
    // `granite-3.1-2b-instruct` (5×10⁶) are identical on every other axis here,
    // as are `granite-3.{0,1,3}-{2b,8b}-{base,instruct}` and `phi-4` (2.5×10⁵) vs
    // `phi-4-reasoning` (5×10⁵). None of them declare `rope_scaling`, so neither
    // the type nor the hash check above can tell them apart; before this gate the
    // winner was whichever `inventory` registered first.
    //
    // The gate compares against the θ this variant COMPUTES WITH — the config's typed
    // `RopeTheta`, resolved once at load (stated, hoisted from `rope_parameters`, aliased, or the
    // arch's own default for a config that omits it: llama-2-70b's 10⁴ is `LlamaConfig`'s). A
    // checkpoint that spells a different θ is not this variant; one whose config states none
    // passes `None` and stays permissive (`HfFingerprint::rope_theta`).
    //
    // The tolerance is relative and computed HERE, at expansion, so the emitted
    // code is a single compare against two literals — and so a config spelling
    // `1000000` where the checkpoint spells `1000000.0` cannot trip it. It is far
    // tighter than any real theta gap (the closest in-tree pair differs by 2×).
    let rope_theta_check: TokenStream = {
        let theta = model.text.rope_theta.get();
        let theta_lit = proc_macro2::Literal::f64_unsuffixed(theta);
        let tol_lit = proc_macro2::Literal::f64_unsuffixed(theta.abs() * 1e-9);
        quote! {
            // Permissive on `None` (see `HfFingerprint::rope_theta`): a caller
            // that has no value (a `config.json` declaring none) leaves the
            // variant's baked value authoritative.
            if let Some(theta) = hf.rope_theta
                && (theta - #theta_lit).abs() > #tol_lit
            {
                return false;
            }
        }
    };

    // Content-hash discriminator: reject checkpoints whose
    // `rope_scaling` JSON (factor vectors included) doesn't
    // bit-identically match the manifest's. Discriminates
    // Phi-3.5-mini vs Phi-3-mini-128k, Phi-4-mini-instruct vs
    // Phi-4-mini-reasoning, etc. — same type + max_pos, different
    // short/long_factor values. Permissive when the executor
    // didn't compute the hash (`None`), strict otherwise.
    let rope_scaling_hash_check: TokenStream = match model.rope_scaling_hash {
        Some(hash) => {
            let lit = proc_macro2::Literal::u64_unsuffixed(hash);
            quote! {
                if let Some(h) = hf.rope_scaling_hash
                    && h != #lit
                {
                    return false;
                }
            }
        }
        None => quote! {},
    };

    // The scale-block gate: the leaf's scale tensor tiles its input (`hidden_size`) as the
    // storage's block does. A dense variant has no scale to probe.
    use crate::quantization::Blocks;
    let scale_block_gate: TokenStream = match (&held.scale, fp_leaf_width, mapped) {
        (Blocks::Absent, ..) => quote! {},
        // Group-size discriminator, where the variant reads the leaf packed (its own row's
        // group). The packed `.weight` (U32) has the SAME shape for every group_size — 4-bit
        // packs 8 values per word along `in`, independent of the grouping — so g64 and g128
        // affine variants are otherwise fingerprint-identical, and a mismatched checkpoint would
        // dequantize with the wrong group stride → silent garbage (not a rejection). The scale is
        // `[out, in/group_size]`; for the q_proj fingerprint leaf `in == hidden_size`. Reject
        // otherwise: a checkpoint whose group_size has no compiled variant then gets the
        // `ArchNotSupported` error (pointing at quantizations.json) instead of corrupt output, and
        // one that DOES have a matching variant is routed to it deterministically regardless of
        // variant registration order. (Bits are discriminated by the `packed_width_gate` below,
        // which reads the effective per-role bits rather than the default.)
        (Blocks::Stored(_), Some(width), _) => {
            let scales_groups =
                proc_macro2::Literal::usize_unsuffixed(hidden_size as usize / width.group as usize);
            // At `fp_layer`, a layer that HAS `fp_leaf` (= `self_attn.q_proj`). It MUST NOT
            // hardcode `layers.0`: hybrid arches (Qwen3.5 Gated-DeltaNet, Mamba/Jamba) make layer 0
            // a linear-attention layer with NO `self_attn.q_proj`, so a probe there is absent and
            // would reject every variant → `ArchNotSupported`. `fp_layer` is the layer the
            // present-check (`last_tensor`) already requires.
            let tensor = under_root(
                &dec_root,
                &format!("layers.{fp_layer}.{fp_leaf}.{}", width.scale),
            );
            quote! {
                match gw.tensor_info(#tensor) {
                    Some((shape, _))
                        if shape.len() == 2 && shape[1] == #scales_groups => {}
                    _ => return false,
                }
            }
        }
        // A per-module map may leave the leaf dense (Nemotron-H's experts-only parity checkpoint
        // quantizes the routed experts alone; a draft head's only quantized weight may be the
        // embedding its target lends it). Each module the map DOES list must then ship its scale,
        // and the per-role bit-map gate below carries the positive sniff.
        (Blocks::Stored(_), None, true) => {
            let modules = (model.quantization.iter()).flat_map(|qc| &qc.modules);
            let scales =
                modules.filter_map(|(k, storage)| Some(format!("{k}.{}", storage.scale_suffix()?)));
            quote! { #(if !gw.contains(#scales) { return false; })* }
        }
        // Every linear at the default: its scale's columns are the blocks its block tiles the
        // leaf's input into — one, for a scale over a whole row (per channel, per tensor); one per
        // counted column block.
        (Blocks::Stored(scale), None, false) => {
            let tensor = marker(&scale.suffix);
            match scale.block[1] {
                crate::quantization::Extent::Count(cols) => {
                    let blocks = proc_macro2::Literal::usize_unsuffixed(
                        hidden_size.div_ceil(u64::from(cols)) as usize,
                    );
                    quote! {
                        match gw.tensor_info(#tensor) {
                            Some((shape, _)) if shape.len() == 2 && shape[1] == #blocks => {}
                            _ => return false,
                        }
                    }
                }
                crate::quantization::Extent::Whole(_) => quote! {
                    if let Some((shape, _)) = gw.tensor_info(#tensor)
                        && shape.len() == 2
                        && shape[1] > 1
                    {
                        return false;
                    }
                },
            }
        }
    };

    // Per-role packed-WIDTH gate. The group-size gate above probes one tensor at one width;
    // this one asserts the width of EVERY packed tensor the emitted loader is about to read.
    //
    // ⛔ THE ONLY DISCRIMINATOR FOR VARIANTS THAT DIFFER ONLY IN THEIR PER-ROLE
    // BIT MAP. `Qwen3.5-35B-A3B-4bit` and `Qwen3.6-35B-A3B-4bit` agree on every
    // other axis here — hidden 2048, 40 layers, 256 experts, vocab 248320, g64,
    // no declared `rope_scaling` or top-level `rope_theta` — and differ only in
    // `mlp.gate` + `mlp.shared_expert_gate` being 4-bit on 3.5 and 8-bit on 3.6.
    // Without this gate the alphabetically-earlier variant claims both, and the
    // mismatch surfaces as a shape `ensure!` deep inside `affine_dequant_b4_bytes`
    // rather than as a rejection (#202).
    //
    // The rows come from `packed_tensors_of` — read off the same `FieldLoad`s the load calls
    // are emitted from — so the gate cannot assert a width the loader won't use, and there is
    // no second width resolution to drift from the role's storage. Stems are exact (patterns
    // star only the layer index), so nothing is matched by suffix and nothing is claimed about
    // a tensor this variant does not read.
    //
    // Symmetry comes from both variants listing the SAME tensor at their OWN
    // width: 3.5 lists `…layers.*.mlp.gate` at 4 and so rejects 3.6's 8-bit gate,
    // exactly as 3.6 lists it at 8 and rejects 3.5's.
    let packed_width_gate: TokenStream = if packed_rows.is_empty() {
        quote! {}
    } else {
        let row_toks = packed_rows.iter().map(|row| {
            let PackedRow {
                stem,
                width:
                    PackedWidth {
                        codes,
                        scale,
                        code_bits,
                        word_bits,
                        group,
                    },
            } = row;
            let [code_bits, word_bits, group] =
                [code_bits, word_bits, group].map(|n| proc_macro2::Literal::u32_unsuffixed(*n));
            quote! {
                ::scratchy_layers::weights::PackedRow {
                    stem: #stem,
                    codes: #codes,
                    scale: #scale,
                    code_bits: #code_bits,
                    word_bits: #word_bits,
                    group: #group,
                }
            }
        });
        // The width check is silent on a listed tensor without its scale, so a variant the
        // group-size probe above does not cover (its `fp_leaf` is dense) must positively see the
        // checkpoint ship at least one of its packed tensors — or a DENSE checkpoint satisfies an
        // experts-only per-module variant vacuously and dies in its loader.
        let positive_sniff = match fp_leaf_width {
            Some(_) => quote! {},
            None => quote! {
                if !gw.ships_packed_row(__PACKED_ROWS) {
                    return false;
                }
            },
        };
        quote! {
            const __PACKED_ROWS: &[::scratchy_layers::weights::PackedRow<'static>] = &[#(#row_toks),*];
            #positive_sniff
            if !gw.packed_widths_agree(__PACKED_ROWS) {
                return false;
            }
        }
    };
    let expert_input_check: TokenStream = match expert_input {
        Some(ExpertInputProbe {
            tensors,
            packed_cols,
        }) => {
            let cols = proc_macro2::Literal::usize_unsuffixed(*packed_cols);
            // The width is the bank's, however the checkpoint spells its tensor: each
            // candidate present must carry it, and at least one must be present (a layout
            // the loaders resolve but the fingerprint never saw would otherwise refuse the
            // very checkpoint it was compiled for).
            let probes = tensors.iter().map(|tensor| {
                let tensor = proc_macro2::Literal::string(tensor);
                quote! {
                    if let Some((shape, _)) = gw.tensor_info(#tensor) {
                        if shape.last() != Some(&#cols) {
                            return false;
                        }
                        __EXPERT_INPUT_SEEN = true;
                    }
                }
            });
            quote! {
                let mut __EXPERT_INPUT_SEEN = false;
                #(#probes)*
                if !__EXPERT_INPUT_SEEN {
                    return false;
                }
            }
        }
        None => quote! {},
    };

    // The embedding tensor's on-disk path varies per arch — llama uses
    // `model.embed_tokens.weight`, ModernBERT uses
    // `model.embeddings.tok_embeddings.weight`. The manifest entry whose
    // shape is `[vocab_size | embed_vocab_size, hidden_size]` is the embedding table; use
    // its key (with `model.` prefix + `.weight` suffix) as the
    // fingerprint sniff. Fall back to the llama-style path when no
    // entry matches, preserving the previous behavior for any arch
    // whose manifest predates this generalization.
    let embed_role = fingerprint_table(manifest);
    let embed_path = under_root(&dec_root, &format!("{embed_role}.{}", embed.codes.suffix));
    let embed_path_lit = proc_macro2::Literal::string(embed_path.as_str());

    // The embedding table's width as its own storage holds it (`embed`, the storage the loader
    // reads it at): `hidden` codes packed `code/word` to a word — dense `[vocab, hidden]`, MLX
    // affine `[vocab, ceil(hidden*bits/32)]` (bits=3 packs 8 elements per 3 bytes, so it is NOT
    // hidden/(32/bits)), at the table's OWN width (OptiQ packs `embed_tokens` at 8 bits over a
    // 4-bit default; gpt-oss's proper low-bit recipes at 4 over 2/3). Per variant the shape is
    // unambiguous, so a checkpoint doesn't false-positive against the wrong sub-variant: the
    // tied, the `embedding`-quantized and the dense-table conversions of one model each differ
    // here.
    let (code, word) = embed.packing();
    let embed_hidden_lit = proc_macro2::Literal::usize_unsuffixed(
        (hidden_size * u64::from(code)).div_ceil(u64::from(word)) as usize,
    );
    let embed_shape_check: TokenStream = quote! {
        match gw.tensor_shape_any(#embed_path_lit) {
            Some(ref shape)
                if shape.len() >= 2
                    && shape[0] == #vocab_lit
                    && shape[1] == #embed_hidden_lit => {}
            _ => return false,
        }
    };

    quote! {
        /// Per-variant compile-time fingerprint check. See
        /// macro's `emit_fingerprint_check` for the rules.
        /// Backend-neutral — `gw` reads tensor shapes via the
        /// shared `GpuWeights` API, so the same body sniffs every target's checkpoints
        /// identically.
        pub fn fingerprint_matches(
            gw: &crate::__gpu::weights::GpuWeights,
            hf: ::scratchy_forward_compiler::HfFingerprint<'_>,
        ) -> bool {
            #embed_shape_check
            if !gw.contains(#last_tensor) {
                return false;
            }
            if gw.contains(#one_past_tensor) {
                return false;
            }
            if !gw.contains(#codes_tensor) {
                return false;
            }
            // Another storage's scale on the leaf: another variant's checkpoint. See
            // `emit_fingerprint_check`.
            #foreign_scale_checks
            #act_checks
            #scale_block_gate
            // Per-role packed widths — the only thing separating two
            // variants whose schemes differ solely in their overrides or
            // per-module map (qwen3.5 vs qwen3.6 35B-A3B). See
            // `emit_fingerprint_check`.
            #packed_width_gate
            // An ungated bank's experts' input width — LatentMoE vs plain MoE.
            #expert_input_check
            #max_pos_check
            #rope_scaling_check
            #rope_scaling_hash_check
            // RoPE base frequency — the only discriminator for several in-tree
            // variant groups (granite 3.0/3.1/3.3, phi-4 vs phi-4-reasoning),
            // which declare no `rope_scaling` and so are invisible to both
            // checks above. See `emit_fingerprint_check`.
            #rope_theta_check
            true
        }
    }
}

/// `emit_weights_struct` has two modes. `Canonical` defines its own
/// `pub struct Weights { ... }`; `Shim { canonical }` aliases the
/// struct to the canonical sibling module's Weights (for cross-
/// variant forward-fn dedup) while still emitting this variant's
/// own `load` + `fingerprint_matches` bodies.
pub(crate) enum WeightsEmitMode<'a> {
    Canonical,
    Shim { canonical: &'a Ident },
}

/// The packed rows a variant's fingerprint gate should carry. A shim's
/// `load` delegates to its canonical's body, where the packed
/// widths are baked in — and a shim lowers no tape, so its own
/// accessor set is empty and a rowless shim would otherwise gate on
/// nothing and select anything. A shim with no rows of its own
/// inherits its canonical's; own rows always win when present.
fn effective_fingerprint_rows<'a>(
    mode: &WeightsEmitMode<'_>,
    own: &'a [PackedRow],
    canonical: Option<&'a [PackedRow]>,
) -> &'a [PackedRow] {
    match (mode, own.is_empty()) {
        (WeightsEmitMode::Shim { .. }, true) => canonical.unwrap_or(&[]),
        _ => own,
    }
}

/// Emit the `Weights` struct definition (or alias) + its `load` +
/// `fingerprint_matches` free fns. Returns the tokens alongside the
/// packed rows its fingerprint gate actually carries (the canonical's,
/// for a rowless shim) so the caller can hand them to that variant's
/// future shims.
#[allow(clippy::too_many_arguments)]
fn emit_weights_struct(
    program: &Program,
    fuf: &Fuf,
    // The accessor set, from the SHARED TAPE. `None` (no tape lowered
    // for this variant — a shim, or a target's first pass before the
    // front-end swap) emits a `Weights` with no accessor fields.
    tape_accessors: Option<&[WeightAccessor]>,
    // The fields' typed handles (none for a shim, whose `Weights` is its canonical's).
    dims: &ModelDims,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    mode: WeightsEmitMode<'_>,
    emit_fingerprint: bool,
    canonical_packed_rows: Option<&[PackedRow]>,
    emitter: &dyn crate::target::TargetEmitter,
) -> (TokenStream, Vec<PackedRow>) {
    let accessors: Vec<WeightAccessor> = tape_accessors.map(<[_]>::to_vec).unwrap_or_default();

    // Group accessors by base for the Vec<T> compression. Layered
    // groups collapse to one `pub <base>: Vec<T>` field + one
    // `(0..N).map(|layer| …).collect::<Result<Vec<_>>>()?` Vec-build
    // in `load_with`; unindexed groups keep the per-accessor field
    // and per-FieldLoad let. The same group list also drives
    // `emit_weights_accessor_methods`, so all three sites stay in
    // sync — adding a new accessor only changes the inputs here.
    let groups = group_accessors_by_base(&accessors);

    let fields: Vec<TokenStream> = groups
        .iter()
        .flat_map(|g| {
            let ty = dims.handle(&g.base).map_or(&g.rust_type, |h| &h.ty);
            match g.kind {
                AccessorGroupKind::Unindexed => {
                    let name = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
                    vec![quote! { pub #name: #ty, }]
                }
                AccessorGroupKind::LayeredContiguous => {
                    let name = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
                    vec![quote! { pub #name: ::std::vec::Vec<#ty>, }]
                }
                AccessorGroupKind::LayeredSparse => g
                    .entries
                    .iter()
                    .map(|(_, acc)| {
                        let n = &acc.name;
                        quote! { pub #n: #ty, }
                    })
                    .collect(),
            }
        })
        .collect();

    // Emit each group as its own let-binding in the load body.
    // Layered groups become `let <base>: Vec<T> = (0..N).map(…)
    // .collect()?;`. Unindexed groups keep the existing per-FieldLoad
    // let (computed by `plan_field_load` from the single accessor).
    // Order matters: a tied `lm_head` reads `embed_tokens.weight`,
    // and `groups` iterates BTreeMap-sorted by base, which puts
    // `embed_tokens` before `lm_head` alphabetically.
    let plans: Vec<FieldLoad> = accessors
        .iter()
        .map(|a| plan_field_load(a, program, fuf, model, manifest))
        .collect();
    // The packed widths the emitted load calls will use, harvested from the very
    // `FieldLoad`s they are emitted from, then collapsed per role. This is what
    // the fingerprint's width table is built from — see `packed_tensors_of`.
    let packed_rows = compress_packed_rows(plans.iter().flat_map(packed_tensors_of).collect());
    let fingerprint_rows =
        effective_fingerprint_rows(&mode, &packed_rows, canonical_packed_rows).to_vec();
    // Map each accessor to its FieldLoad once so the unindexed-let
    // arm and the layered Vec-build arm can both look it up by
    // accessor identity. (`accessors` is sorted, plans was built in
    // the same order, so a name → plan lookup is fine.)
    let plan_by_name: std::collections::BTreeMap<String, &FieldLoad> = accessors
        .iter()
        .zip(plans.iter())
        .map(|(a, p)| (a.name.to_string(), p))
        .collect();

    let is_vision = matches!(program.prelude, crate::classified::Prelude::Vision);
    let lets: Vec<TokenStream> = groups
        .iter()
        .map(|g| emit_group_let(g, &plan_by_name, model, is_vision))
        .collect();

    // Manifest-driven packed-tensor splits: archs whose checkpoints
    // ship fused qkv / gate_up under a single on-disk name declare
    // `__packed_splits__` in their `weights.json` (e.g. Phi-3 family).
    // For each (packed_prefix → [target …]) entry, we emit one call
    // per transformer layer that synthesizes the per-slice virtual
    // entries before any `FieldLoad`. Row counts come from looking up
    // each target in the manifest and evaluating the first dim against
    // `model.bounds`. The helper is a no-op when the packed parent
    // isn't present, so models without packed checkpoints are unaffected
    // even if they share the manifest (none do today).
    let is_vision = matches!(program.prelude, crate::classified::Prelude::Vision);
    let packed_splits_prelude: TokenStream = if manifest.packed_splits.is_empty() {
        quote! {}
    } else {
        // Vision configs carry `vision_depth` instead of
        // `num_hidden_layers`; the per-block prefix is
        // `visual.blocks.<L>.` instead of `model.layers.<L>.`.
        let layer_count_key = if is_vision {
            "vision_depth"
        } else {
            "num_hidden_layers"
        };
        // The packed-split SOURCE key (`<root>.<l>.attn.qkv`) must use the
        // SAME vision root the layered load reads back the carved q/k/v
        // under (codegen.rs ~4321 `vision_root_owned`). Derive it from the
        // per-arch `vision_safetensors_layout` (`vision_tower.blocks` for
        // Qwen3.5-VL) rather than hardcoding `visual.blocks` — otherwise
        // any non-`visual` Qwen-family tower carves qkv under a root the
        // loader never queries and load() fails on the missing split.
        let block_prefix_template: String = if is_vision {
            let layout = model
                .arch
                .safetensors
                .clone()
                .expect("vision safetensors layout enforced at config parse");
            format!("{}.{}", layout.default_root, layout.layered_subpath)
        } else {
            "model.layers".to_string()
        };
        let num_hidden_layers = match is_vision {
            false => model.text.layers.get(),
            true => *model.bounds.get(layer_count_key).unwrap_or_else(|| {
                panic!(
                    "model `{}` has `__packed_splits__` but no `{}` bound",
                    model.source_stem, layer_count_key,
                )
            }) as usize,
        };
        let mut calls: Vec<TokenStream> = Vec::new();
        for (packed_prefix, targets) in &manifest.packed_splits {
            let mut sized: Vec<(String, u64)> = Vec::with_capacity(targets.len());
            for target in targets {
                let shape = manifest.entries.get(target).unwrap_or_else(|| panic!(
                    "model `{}`: __packed_splits__ target `{target}` not declared in manifest entries",
                    model.source_stem,
                ));
                // Manifest convention is `[in_features, out_features]`
                // (Gemm expects `K = x.last == w.first`), so the
                // on-disk safetensors row count — what
                // `synthesize_packed_row_split_sizes` needs — is
                // `shape.last()`, the out dim. For a 1-D tensor (norm
                // weight), there's no "in" vs "out"; we still take the
                // sole dim, though packed-split targets are always 2-D
                // projection matrices in practice.
                let rows_dim = shape.last().unwrap_or_else(|| {
                    panic!(
                        "model `{}`: __packed_splits__ target `{target}` has empty shape",
                        model.source_stem,
                    )
                });
                let rows =
                    crate::shape::eval_closed_dim(rows_dim, &model.bounds).unwrap_or_else(|| {
                        panic!(
                            "model `{}`: __packed_splits__ target `{target}` out-dim `{:?}` \
                         did not resolve against bounds",
                            model.source_stem, rows_dim,
                        )
                    });
                // The helper takes the leaf suffix under the shared
                // grandparent (e.g. "q_proj" under "self_attn"); strip
                // the parent prefix if the target shares one with the
                // packed prefix (the common case), else pass the full
                // dotted suffix — `synthesize_packed_row_split_sizes`
                // joins grandparent + suffix either way.
                let packed_parent = packed_prefix.rsplit_once('.').map(|(p, _)| p).unwrap_or("");
                let suffix = target
                    .strip_prefix(&format!("{packed_parent}."))
                    .unwrap_or(target)
                    .to_string();
                sized.push((suffix, rows));
            }
            let pairs: Vec<TokenStream> = sized
                .iter()
                .map(|(suffix, rows)| {
                    let rows_lit = proc_macro2::Literal::usize_unsuffixed(*rows as usize);
                    quote! { (#suffix, #rows_lit) }
                })
                .collect();
            calls.push(quote! {
                for __l in 0..#num_hidden_layers {
                    let __pp = ::std::format!(
                        concat!(#block_prefix_template, ".{}.{}"), __l, #packed_prefix,
                    );
                    // The slices keep their full sizes; a `_sharded` load
                    // helper takes each rank's shard of them.
                    gw.synthesize_packed_row_split_sizes(
                        &__pp,
                        &[ #(#pairs),* ],
                    )?;
                }
            });
        }
        quote! {
            #(#calls)*
        }
    };

    // `Self { a, b, c }` shorthand — fields are the just-bound
    // locals. Unindexed and Vec-compressed groups contribute one
    // ident (the base name); sparse-layered groups contribute one
    // ident per per-layer accessor (matching the per-layer fields
    // in the struct + the per-layer let bindings in the body).
    // Each field from its load's `let`; a typed field rebound through the load mint right after
    // its load, which checks the loaded layer's extents against its type's numbers. The mint is a
    // statement beside its load, not an operand of the struct literal: its `?` then exits with
    // the locals the next load's does and shares that drop path, where a `?` among the literal's
    // operands (or every mint after every load) took a drop path of its own each — the qwen3.6
    // `load` 12-22x larger.
    let field_shorthand: Vec<syn::Ident> = groups
        .iter()
        .flat_map(|g| match g.kind {
            AccessorGroupKind::Unindexed | AccessorGroupKind::LayeredContiguous => {
                vec![syn::Ident::new(&g.base, proc_macro2::Span::call_site())]
            }
            AccessorGroupKind::LayeredSparse => {
                g.entries.iter().map(|(_, acc)| acc.name.clone()).collect()
            }
        })
        .collect();
    let mints = groups.iter().map(|g| {
        let Some(h) = dims.handle(&g.base) else {
            return TokenStream::new();
        };
        let (tensor, handle) = (&h.tensor, &h.ty);
        let mint = |name: &syn::Ident, ty: TokenStream| {
            quote! { let #name: #ty = ::scratchy_tensors::typed::Mint::mint(#name, #tensor)?; }
        };
        let base = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
        let minted: Vec<TokenStream> = match g.kind {
            AccessorGroupKind::Unindexed => vec![mint(&base, quote!(#handle))],
            AccessorGroupKind::LayeredContiguous => {
                vec![mint(&base, quote!(::std::vec::Vec<#handle>))]
            }
            AccessorGroupKind::LayeredSparse => (g.entries.iter())
                .map(|(_, acc)| mint(&acc.name, quote!(#handle)))
                .collect(),
        };
        quote!(#(#minted)*)
    });
    let lets: Vec<TokenStream> = (lets.iter().zip(mints))
        .map(|(load, mint)| quote!(#load #mint))
        .collect();
    // Vision encoders skip the fingerprint emission entirely — they
    // route through the hand-written `ScratchyMmRegistration` instead
    // of the inventory-based arch dispatcher, so `fingerprint_matches`
    // is unreachable. Skipping also avoids the `num_hidden_layers` /
    // `hidden_size` / `vocab_size` panics in `emit_fingerprint_check`
    // — vision configs (`vision_*` + `d_model` only) lack those keys.
    let fingerprint_method = if emit_fingerprint {
        emit_fingerprint_check(
            model,
            manifest,
            &fingerprint_rows,
            expert_input_probe(program, fuf, model).as_ref(),
            &fingerprint_table_storage(program, fuf, manifest),
        )
    } else {
        TokenStream::new()
    };

    // Whether this arch uses `rotary_local` (dual-rotary, e.g. Gemma3): a target that builds RoPE
    // tables builds that one too.
    let uses_rotary_local = fuf.nodes.iter().any(|n| {
        n.inputs.iter().any(|i| {
            matches!(
                i,
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::RotaryLocal,
                    ..
                }
            )
        })
    });

    let rotary_local_load: TokenStream = if uses_rotary_local {
        let head_dim = model.text.head_dim.get() as usize;
        let local_theta = model.text.rope_local_for(&model.source_stem).get();
        quote! {
            let rotary_local = crate::__gpu::rotary::RotaryCache::new_from_gpuweights(
                gw,
                #head_dim,
                ::core::cmp::min(max_model_len, __rope_rows),
                #local_theta,
                None,
                crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
            )?;
        }
    } else {
        quote! {}
    };

    // The primary RoPE table (`rotary`): `ForwardCtx` carries none, and this block picks its
    // `RotaryCache` constructor at macro-expansion time from the manifest. Four cases cross-join
    // `partial_rotary_factor` (None ⇒ full head_dim, Some(f) ⇒ rotary_dim = f * head_dim) with
    // `rope_scaling` (None / Llama3 / LongRope).
    let uses_rotary = fuf.nodes.iter().any(|n| {
        n.inputs.iter().any(|i| {
            matches!(
                i,
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::Rotary,
                    ..
                }
            )
        })
    });

    // The stream-free rotary load. The
    // `*_from_gpuweights` constructors cover every rope family the
    // cuda path emits — basic, Llama3, LongRoPE, YaRN, partial rotary
    // (combined with each scaling where the family allows it), and
    // the Gemma4 proportional-global class handled above — so the
    // match below is exhaustive with no refusal arm.
    //
    // Cache dtype is `BF16` to match the rest of the stack:
    // `CanonicalParams::ACT_DTYPE` defaults to bf16, the
    // `rope_append_bf16_specialized` shader binds `cos_sin` as
    // `device const bfloat*`, and Llama-3.x weights ship bf16 on
    // disk. (The previous codegen pinned this at BF16 too but the
    // kernel only had an `_f16_specialized` variant — bytes lined
    // up but the binding type didn't, so cosines/sines were
    // reinterpreted as fp16 and attention never aligned. Fixed by
    // landing the bf16 shader sibling.)
    //
    // Each table holds `min(max_model_len, __rope_rows)` rows: the runtime
    // `max_model_len` (a chat context of 4-8K on Llama-3.2's 131072 builds
    // 16-32× fewer), capped by `__rope_rows`, the most a request can reach:
    // `max_position_embeddings`. Whatever builds the tables binds `__rope_rows`
    // ahead of these loads: a target's `load`, or a target's RoPE table build (Metal's `rope_tables`),
    // whose `max_model_len` is also capped at the block table's reach.
    let rope_rows: TokenStream = if uses_rotary || uses_rotary_local {
        let max_pos = *model
            .bounds
            .get("max_position_embeddings")
            .expect("model must have max_position_embeddings for Rotary")
            as usize;
        quote! { let __rope_rows: usize = #max_pos; }
    } else {
        quote! {}
    };
    let rotary_load: TokenStream = if uses_rotary {
        // A class whose rope rotates its key row's last part alone (its rot window, as its ops
        // state it: [`ClassOperands::rot`]) rotates that window's lanes, every head's and the
        // key's; the table is that wide.
        let head_dim = (attention_operands(fuf, model).global().and_then(|c| c.rot))
            .map_or(model.text.head_dim.get() as usize, |r| {
                r.width().get() as usize
            });
        let rope_theta = model.text.rope_theta.get();
        let partial = model
            .scalars
            .get("partial_rotary_factor")
            .copied()
            .filter(|&f| (f - 1.0).abs() > 1e-9);
        let scaling = model.rope_scaling.clone();
        // rotary_dim = partial_rotary_factor * head_dim (e.g. Qwen3.5:
        // 0.25 * 256 = 64); `None` ⇒ full rotary (rotary_dim == head_dim).
        let partial_rotary_dim: Option<usize> =
            partial.map(|f| (f * head_dim as f64).round() as usize);
        // Gemma4 hybrid geometry: the `rotary` extern is the GLOBAL
        // class's cache — "proportional" rope on global_head_dim (512)
        // rotating global_partial_rotary_factor*512 = 128 dims with the
        // freq exponent denominator = the FULL head_dim (mlx
        // ProportionalRoPE). The sliding class keeps `rotary_local`
        // (full rotary at the base head_dim). Keyed on the
        // `global_partial_rotary_factor` scalar so no other arch routes
        // here.
        let global_proportional: Option<(usize, usize)> = model
            .scalars
            .get("global_partial_rotary_factor")
            .copied()
            .filter(|&f| (f - 1.0).abs() > 1e-9)
            .map(|f| {
                let g_hd = model
                    .bounds
                    .get("global_head_dim")
                    .map(|&v| v as usize)
                    .unwrap_or(head_dim);
                let g_rd = (f * g_hd as f64).round() as usize;
                (g_hd, g_rd)
            });
        if let Some((g_hd, g_rd)) = global_proportional {
            assert!(
                model.rope_scaling.is_none(),
                "proportional global rope cannot combine with rope_scaling"
            );
            let g_hd_lit = proc_macro2::Literal::usize_unsuffixed(g_hd);
            let g_rd_lit = proc_macro2::Literal::usize_unsuffixed(g_rd);
            quote! {
                let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                let rotary =
                    crate::__gpu::rotary::RotaryCache::new_proportional_from_gpuweights(
                        gw,
                        #g_hd_lit,
                        #g_rd_lit,
                        rope_max_pos,
                        #rope_theta,
                        crate::__gpu::dtype::DType::BF16,
                    )?;
            }
        } else {
            match (partial_rotary_dim, scaling) {
                (None, None) => quote! {
                    let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                    let rotary = crate::__gpu::rotary::RotaryCache::new_from_gpuweights(
                        gw,
                        #head_dim,
                        rope_max_pos,
                        #rope_theta,
                        None,
                        crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
                    )?;
                },
                (
                    None,
                    Some(crate::config::RopeScaling::Llama3 {
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max_position_embeddings,
                    }),
                ) => {
                    let orig = original_max_position_embeddings as usize;
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_from_gpuweights(
                            gw,
                            #head_dim,
                            rope_max_pos,
                            #rope_theta,
                            Some(&crate::__gpu::rotary::Llama3RopeScaling {
                                factor: #factor,
                                low_freq_factor: #low_freq_factor,
                                high_freq_factor: #high_freq_factor,
                                original_max_position_embeddings: #orig,
                            }),
                            crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
                        )?;
                    }
                }
                // LongRoPE (Phi-3 family, `rope_scaling.type` =
                // "longrope" / "su"), full or partial rotary. The
                // per-channel factor table and mscale live in the
                // config; `RotaryCache::new_longrope_from_gpuweights`
                // does the same f32 math cuda's builder does, and
                // picks the short/long pair from `max_model_len`.
                (
                    rot_dim,
                    Some(crate::config::RopeScaling::LongRope {
                        short_factor,
                        long_factor,
                        original_max_position_embeddings,
                        short_mscale,
                        long_mscale,
                    }),
                ) => {
                    let rotary_dim_lit = rot_dim.unwrap_or(head_dim);
                    let orig = original_max_position_embeddings as usize;
                    let short: Vec<f64> = short_factor.clone();
                    let long: Vec<f64> = long_factor.clone();
                    let (sm, lm) = (short_mscale, long_mscale);
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_longrope_from_gpuweights(
                            gw,
                            #head_dim,
                            #rotary_dim_lit,
                            crate::__gpu::rotary::LongRopeExtent {
                                max_pos: rope_max_pos,
                                max_model_len,
                            },
                            #rope_theta,
                            &crate::__gpu::rotary::LongRopeScaling {
                                short_factor: ::std::vec![#(#short),*],
                                long_factor: ::std::vec![#(#long),*],
                                original_max_position_embeddings: #orig,
                                short_mscale: #sm,
                                long_mscale: #lm,
                            },
                            crate::__gpu::dtype::DType::BF16,
                        )?;
                    }
                }
                // YaRN (`rope_scaling.type == "yarn"` — gpt-oss,
                // DeepSeek-V2), full or partial rotary. The host math
                // is shared with cuda's `new_yarn_from_stream` via
                // `yarn_cos_sin_table` (scratchy-layers), so the two
                // backends cannot drift; the rope dim is the class's
                // rot window's width, as the ops state it.
                (
                    _,
                    Some(crate::config::RopeScaling::Yarn {
                        factor,
                        beta_fast,
                        beta_slow,
                        mscale,
                        mscale_all_dim,
                        original_max_position_embeddings,
                        truncate,
                    }),
                ) => {
                    let orig = original_max_position_embeddings as usize;
                    let edges = if truncate {
                        quote! { crate::__gpu::rotary::YarnEdges::Whole }
                    } else {
                        quote! { crate::__gpu::rotary::YarnEdges::Exact }
                    };
                    let rope_hd = head_dim;
                    let mscale_all_dim = match mscale_all_dim {
                        Some(m) => quote! { ::core::option::Option::Some(#m) },
                        None => quote! { ::core::option::Option::None },
                    };
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_yarn_from_gpuweights(
                            gw,
                            #rope_hd,
                            rope_max_pos,
                            #rope_theta,
                            &crate::__gpu::rotary::YarnRopeScaling {
                                factor: #factor,
                                beta_fast: #beta_fast,
                                beta_slow: #beta_slow,
                                mscale: #mscale,
                                mscale_all_dim: #mscale_all_dim,
                                original_max_position_embeddings: #orig,
                                edges: #edges,
                            },
                            crate::__gpu::dtype::DType::BF16,  // bf16 cos/sin (HEAD-original)
                        )?;
                    }
                }
                // Partial rotary, no scaling (Qwen3.5 / Qwen3-Next:
                // partial_rotary_factor 0.25). Builds a `[max_pos, rotary_dim]`
                // cache; `W::ROT_DIM` (= rotary_dim) drives the kernel so the
                // trailing head_dim-rotary_dim channels pass through unrotated.
                (Some(rotary_dim), None) => quote! {
                    let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                    let rotary = crate::__gpu::rotary::RotaryCache::new_partial_from_gpuweights(
                        gw,
                        #head_dim,
                        #rotary_dim,
                        rope_max_pos,
                        #rope_theta,
                        None,
                        crate::__gpu::dtype::DType::BF16,
                    )?;
                },
                // Partial rotary + Llama3 scaling.
                (
                    Some(rotary_dim),
                    Some(crate::config::RopeScaling::Llama3 {
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max_position_embeddings,
                    }),
                ) => {
                    let orig = original_max_position_embeddings as usize;
                    quote! {
                        let rope_max_pos = ::core::cmp::min(max_model_len, __rope_rows);
                        let rotary = crate::__gpu::rotary::RotaryCache::new_partial_from_gpuweights(
                            gw,
                            #head_dim,
                            #rotary_dim,
                            rope_max_pos,
                            #rope_theta,
                            Some(&crate::__gpu::rotary::Llama3RopeScaling {
                                factor: #factor,
                                low_freq_factor: #low_freq_factor,
                                high_freq_factor: #high_freq_factor,
                                original_max_position_embeddings: #orig,
                            }),
                            crate::__gpu::dtype::DType::BF16,
                        )?;
                    }
                }
            }
        } // else: !global_proportional
    } else {
        quote! {}
    };

    // A target whose tables wait for its KV cache bounds them by the context `load` was asked for.
    let uses_rope = uses_rotary || uses_rotary_local;
    let rope_context_field: TokenStream = if uses_rope {
        quote! {
            /// The context `load` was asked for: with the block table's reach it bounds the
            /// rows of RoPE tables built after load.
            pub max_model_len: usize,
        }
    } else {
        quote! {}
    };
    let rope_context_init: TokenStream = if uses_rope {
        quote! { max_model_len, }
    } else {
        quote! {}
    };
    // Per-arch accessor methods on `Weights`. Group accessor field
    // names by stripping any trailing `_<digits>` suffix; for each
    // base, emit `pub fn <base>(&self, layer: u32) -> &<Ty>` that
    // matches on the layer index. The host-interpreter's per-arch
    // enum variants carry `weight_fn: fn(&Weights, u32) -> &Ty`
    // pointing at one of these methods, so per-claim weight selection
    // is a const fn-pointer field rather than a baked-in `wm.<field>`
    // path. Non-layered accessors (no `_<digits>` suffix) get the
    // same signature for uniformity; their body is `&self.<field>`
    // and ignores the layer arg.
    // Weight-getter `impl Weights` (reads `self.<field>`). Emitted unconditionally
    // for every target — `crate::__gpu` resolves the field types per backend
    // (the target crate, or `scratchy-layers` with no backend), so
    // the same accessors compile everywhere. No backend is special-cased.
    let accessor_methods = emit_weights_accessor_methods(&accessors, dims);

    // The `Weights` struct: one field per weight handle, emitted UNCONDITIONALLY
    // for every target. The field types are written through `crate::__gpu::…`,
    // which each backend crate provides — and `scratchy-layers` provides in the
    // no-backend default build. So the same struct compiles under every target
    // with no backend special-cased: every target carries the same real
    // `Weights`, differing only in which crate `__gpu` names.
    // The target's own fields on the canonical struct.
    let target_fields = emitter.weights_fields();
    let weights_def: TokenStream = match &mode {
        WeightsEmitMode::Canonical => quote! {
            /// Every weight the forward needs, packed for the solver-picked Impls.
            /// Construct via `load`; the fields are device weight handles.
            pub struct Weights {
                #(#fields)*
                #rope_context_field
                #target_fields
            }
        },
        WeightsEmitMode::Shim { canonical } => quote! {
            /// Shim — shares canonical sibling's `Weights`.
            pub type Weights = super::#canonical::Weights;
        },
    };
    let weights_ctor: TokenStream = match &mode {
        WeightsEmitMode::Canonical => quote! { Weights },
        WeightsEmitMode::Shim { canonical } => quote! { super::#canonical::Weights },
    };
    // Each stored family's structs: a weight's layers at one storage, and one bias or none; a
    // bundle's layers each at theirs (one kind), the family the enum over them where they differ.
    let mut stored: BTreeMap<String, Vec<crate::stored::Held>> = BTreeMap::new();
    for (a, p) in accessors.iter().zip(&plans) {
        let held = match p {
            FieldLoad::Stored(load) => load.held(),
            FieldLoad::Bundle(load) => load.held(),
            _ => continue,
        };
        let alias = crate::weight_bindings::stored_alias(&accessor_base_layer(a).0);
        let family = stored.entry(alias).or_default();
        if family.contains(&held) {
            continue;
        }
        if let (Some(other), FieldLoad::Stored(_)) = (family.first(), p) {
            let msg = format!(
                "model `{}`: field `{}` is held as `{}` (at `{}`) on one layer and as `{}` (at \
                 `{}`) on another; a weight's layers are one struct",
                model.source_stem,
                a.name,
                other.ident(),
                other.storage(),
                held.ident(),
                held.storage()
            );
            return (quote! { compile_error!(#msg); }, Vec::new());
        }
        family.push(held);
    }
    let families: Vec<_> = (stored.into_iter())
        .map(|(alias, helds)| (format_ident!("{alias}"), helds))
        .collect();
    let stored_module = crate::stored::module(&families, scale_dtype(model), ACT_DTYPE);
    let dims_module = match dims.module(model) {
        Ok(module) => module,
        Err(e) => {
            let msg = format!("model `{}`: its dims: {e}", model.source_stem);
            return (quote! { compile_error!(#msg); }, Vec::new());
        }
    };

    // The target's canonical `load`, over the shared per-accessor load plans, and its own items on
    // `Weights` over the same pieces.
    let load_cx = crate::target::LoadCx {
        weights_ctor: &weights_ctor,
        lets: &lets,
        field_shorthand: &field_shorthand,
        packed_splits_prelude: &packed_splits_prelude,
        uses_rotary,
        uses_rotary_local,
        rope_rows: &rope_rows,
        rotary_load: &rotary_load,
        rotary_local_load: &rotary_local_load,
        rope_context_init: &rope_context_init,
    };
    let target_load = emitter.load_fn(&load_cx);
    let target_weights_impl = emitter.weights_impl(&load_cx);

    // Canonical emits the full `load` body. Shim variants skip it
    // and delegate to their canonical sibling's `load`: rustc doesn't
    // re-monomorphize the shim's one-line delegation body, so the
    // expensive load compile work (N_layers × N_accessors lines) runs
    // ONCE per equivalence class.
    let tokens = match &mode {
        WeightsEmitMode::Canonical => quote! {
            #weights_def

            #stored_module

            #dims_module

            #accessor_methods


            #target_weights_impl

            #fingerprint_method

            #target_load
        },
        WeightsEmitMode::Shim { canonical } => quote! {
            #weights_def

            #fingerprint_method

            /// Shim — delegates to its canonical's `load`.
            #[inline]
            pub fn load(
                gw: &mut crate::__gpu::weights::GpuWeights,
                stream: crate::__gpu::LoadStream,
                max_model_len: usize,
                tp_rank: u8,
            ) -> ::anyhow::Result<Weights> {
                super::#canonical::load(gw, stream, max_model_len, tp_rank)
            }
        },
    };
    (tokens, fingerprint_rows)
}

/// A Weights field's `(base, layer)`: an accessor unrolled at layer `n` is named `{base}_{n}`
/// (`weight_bindings::Families::field_stem`), its base that name less the suffix; an accessor of
/// no unrolled layer is its whole name. Layer-ness is the unroll index's, never a name's digits:
/// a weight whose own path ends in a numeral (Qwen2-VL's `merger.mlp.0` and `merger.mlp.2`) is two
/// fields, not one field's two layers.
pub(crate) fn base_layer(
    field_name: &str,
    layer: Option<UnrollIndex>,
) -> (String, Option<UnrollIndex>) {
    let suffix = layer.map(|n| format!("_{}", n.0));
    match suffix.as_deref().and_then(|s| field_name.strip_suffix(s)) {
        Some(base) => (base.to_string(), layer),
        None => (field_name.to_string(), None),
    }
}

/// An accessor's `(base, layer)` ([`base_layer`]), its layer its sources' unroll index.
fn accessor_base_layer(acc: &WeightAccessor) -> (String, Option<UnrollIndex>) {
    let layer = acc.source_weights.first().and_then(|(_, i)| *i);
    base_layer(&acc.name.to_string(), layer)
}

/// One row in the per-arch `Weights` shape. The field/struct emit,
/// the `impl Weights` accessor methods, and the `load_with` body
/// all walk the same group list so they stay in sync.
pub struct AccessorGroup<'a> {
    /// Field name on `Weights` — the accessor's stem with the
    /// `_<layer>` suffix stripped. Stays a plain `String` because
    /// callers also need it as a runtime format-string fragment.
    pub base: String,
    /// Shared element type. For Vec-compressed layered groups this
    /// is the `T` in `Vec<T>`; for unindexed and sparse-layered
    /// groups it's the field type as-is.
    pub rust_type: TokenStream,
    /// What shape this group lowers to.
    pub kind: AccessorGroupKind,
    /// `entries[i].0`: layer index. For `LayeredContiguous`,
    /// entries are sorted by layer and occupy `0..entries.len()`
    /// contiguously (the Vec-build relies on this). For
    /// `Unindexed`, a single entry with `None`. For `LayeredSparse`,
    /// entries are sorted by layer but may have gaps or start at
    /// `layer > 0` — the per-layer fallback handles either case.
    pub entries: Vec<(Option<UnrollIndex>, &'a WeightAccessor)>,
}

/// How an [`AccessorGroup`] is lowered. The Vec-compressed path is
/// only safe when the layered group fills `Vec[0..N]` contiguously;
/// real-world archs with conditional-per-layer accessors (e.g.
/// DeepSeek-V2's `moe` is layers 1..N — layer 0 is dense FFN) take
/// the legacy per-layer-fields fallback.
pub enum AccessorGroupKind {
    /// Single field, no layer arg. Field type is `T`. Accessor
    /// method ignores its `layer` arg and returns `&self.<base>`.
    Unindexed,
    /// Layered family that occupies `Vec[0..N]` contiguously.
    /// Field type is `Vec<T>`. Accessor method is
    /// `&self.<base>[layer as usize]`. Load body emits one
    /// `(0..N).map(|layer| …).collect()`.
    LayeredContiguous,
    /// Layered family with gaps or non-zero start (e.g. layers
    /// 1..N only). Per-layer fields `pub <base>_<L>: T` are
    /// emitted; accessor method is a `match layer { L => &self.<base>_<L>, … }`.
    /// Load body emits one `let <base>_<L> = …;` per entry.
    LayeredSparse,
}

/// The typed handles of a model's `Weights`: per field base, the handle its field holds (the
/// group's weight at its declared shape, spelled in the model's dim markers), and the bounds the
/// handles name, which [`ModelDims::module`] declares with the model's numbers.
#[derive(Default)]
pub struct ModelDims {
    handles: BTreeMap<String, TypedHandle>,
    bounds: std::collections::BTreeSet<String>,
    /// Each DSL weight a typed field holds, by `WeightId`: its marker in `__weights`.
    pub weight_markers: BTreeMap<u32, String>,
    /// Whether a handle holds a field's `__stored` struct.
    stored: bool,
    /// Each field family held at a storage, by base: the structs its layers are held as, each
    /// once (one, or the layers' several of a bundle family the enum over them holds).
    held: BTreeMap<String, Vec<crate::stored::Held>>,
    /// Each field that loads no tensor of its own, by base: the field whose tensors it holds (a
    /// tied head's, its embedding's — `StoredSource::Tied`).
    tied: BTreeMap<String, String>,
}

/// One field's typed handle: its path (`__handles::<Field>`, what the field, its accessor and
/// its source slot spell), its name there and the type it names, and the tensor the load mint
/// names on a mismatch.
pub struct TypedHandle {
    pub ty: TokenStream,
    /// The marker of the DSL weights the field stands in for (`__weights::<Marker>`): a field of
    /// one weight is that weight's marker, a packed pair's or a bundle's the field's own.
    pub weights: Ident,
    /// The markers of the DSL weights it holds.
    held: std::collections::BTreeSet<String>,
    name: Ident,
    def: TokenStream,
    pub tensor: String,
}

impl ModelDims {
    /// The handles of `groups`' fields: each group whose every layer is the same weight (or the
    /// same packed pair of weights) of a kind whose device layer states its declared extents, at
    /// the shape the arch's trace gives it. A packed pair is its two weights side by side along
    /// `N`, which only weights of one `K` are (`PackedN`).
    ///
    /// A linear every layer of which keeps the same codes packed on device (`codes`,
    /// `(bits, group)` from its load plan) is a quantized handle (`Q2`) of those codes; a group
    /// whose layers' codes differ (an OptiQ per-module map) gets none.
    ///
    /// A field holding a bundle an op reads whole (`bundles`, derived: `bundles::derive`) is a
    /// bundle handle (`Wb`) of its kind, each role at its derived shape.
    pub(crate) fn of(
        groups: &[AccessorGroup<'_>],
        program: &Program,
        inferred: &crate::shape::Inferred,
        codes: &dyn Fn(&WeightAccessor) -> Option<(u32, u32)>,
        bundles: &std::collections::BTreeMap<String, crate::bundles::Bundle>,
    ) -> Result<Self, String> {
        let mut dims = Self::default();
        let w = quote!(::scratchy_tensors::typed);
        for g in groups {
            let sources = |acc: &WeightAccessor| -> Vec<WeightId> {
                acc.source_weights.iter().map(|(id, _)| *id).collect()
            };
            let Some((_, first)) = g.entries.first() else {
                continue;
            };
            let ids = sources(first);
            let kind = &first.kind;
            let untypable = |why: &str| {
                format!(
                    "field `{}` ({kind:?}) has no typed handle: {why}; the generator types every \
                     weight",
                    g.base
                )
            };
            if !g.entries.iter().all(|(_, acc)| sources(acc) == ids) {
                return Err(untypable("its layers read different weights"));
            }
            let layer = &g.rust_type;
            dims.stored |= kind.rust_type_name().is_none();
            let def = 'def: {
                // A bundle an op reads whole: its kind and each role at its derived shape.
                let bundle = match ids[..] {
                    [id] => bundles.get(&program.weights.path(id).join(".")),
                    _ => None,
                };
                if let Some(bundle) = bundle {
                    let mut roles = Vec::new();
                    for shape in &bundle.roles {
                        let ds = (shape.iter())
                            .map(|d| dim_tokens(d, &mut dims.bounds))
                            .collect::<Result<Vec<_>, _>>()?;
                        roles.push(match &ds[..] {
                            [d] => quote!(#w::S1<#d>),
                            [k, n] => quote!(#w::S2<#k, #n>),
                            [e, k, n] => quote!(#w::S3<#e, #k, #n>),
                            _ => return Err(format!("a bundle role of rank {}", ds.len())),
                        });
                    }
                    let kind = format_ident!("{}", format!("K{:?}", bundle.kind));
                    break 'def quote!(#w::Wb<#w::#kind, (#(#roles,)*), #layer>);
                }
                // Every kind, by name: a new `WeightKind` is a compile error here, not a panic in
                // someone's build.
                match first.kind {
                    // Held by the shape handles below (`W1`, `W2`, `Q2`, `Q3`).
                    WeightKind::Linear
                    | WeightKind::Embedding
                    | WeightKind::RmsNorm
                    | WeightKind::LayerNorm
                    | WeightKind::Tensor
                    | WeightKind::AttnSinks => {}
                    // Read whole as bundles: the bundle arm above holds them. Reaching here means
                    // the bundle table did not name this field.
                    WeightKind::FusedMoe
                    | WeightKind::SharedFusedMoe
                    | WeightKind::GemmaRouter
                    | WeightKind::GemmaSwitchGlu
                    | WeightKind::GptOssMoe
                    | WeightKind::GatedDeltaNet => {
                        return Err(untypable("a bundle kind the bundle table did not name"));
                    }
                    // No tape produces these as a struct field today: the tape's kinds are
                    // `weight_bindings::kind_of`'s, which names none of them (a gemm is a
                    // `Linear`; the rotary is no field). A producer that starts to
                    // emit one gives it a handle here first.
                    WeightKind::CosSin => {
                        return Err(untypable("no tape produces this kind as a field yet"));
                    }
                }
                let Some(shapes) = (ids.iter())
                    .map(|id| inferred.weights.get(id))
                    .collect::<Option<Vec<_>>>()
                else {
                    return Err(untypable("the trace gives a weight of it no shape"));
                };
                // Every layer's codes, which must be one: a group of two is no one handle.
                let layer_codes = codes(first);
                if g.entries.iter().any(|(_, acc)| codes(acc) != layer_codes) {
                    return Err(untypable("its layers hold different packed codes"));
                }
                let mut ty = |shape: &[crate::dim::Dim],
                              codes: Option<(u32, u32)>|
                 -> Result<Option<TokenStream>, String> {
                    let mut dim = |d| dim_tokens(d, &mut dims.bounds);
                    Ok(match (shape, codes) {
                        ([d], None) => {
                            let d = dim(d)?;
                            Some(quote!(#w::W1<#d, #layer>))
                        }
                        ([k, n], None) => {
                            let (k, n) = (dim(k)?, dim(n)?);
                            Some(quote!(#w::W2<#k, #n, #layer>))
                        }
                        ([k, n], Some((bits, group))) => {
                            let (k, n) = (dim(k)?, dim(n)?);
                            let (b, g) = (format_ident!("B{bits}"), format_ident!("G{group}"));
                            Some(quote!(#w::Q2<#k, #n, #w::#b, #w::#g, #layer>))
                        }
                        // A per-head matmul's blocks, held as one linear of their rows.
                        ([h, k, n], Some((bits, group))) if first.kind == WeightKind::Linear => {
                            let (h, k, n) = (dim(h)?, dim(k)?, dim(n)?);
                            let (b, g) = (format_ident!("B{bits}"), format_ident!("G{group}"));
                            Some(quote!(#w::Q3<#h, #k, #n, #w::#b, #w::#g, #layer>))
                        }
                        _ => None,
                    })
                };
                let handle = match &shapes[..] {
                    // A table is held as its storage's struct, `[vocab, hidden]` as `[hidden, vocab]`:
                    // its `K` is the hidden dim (the one a packed table's groups tile), the
                    // orientation a head tied to it reads.
                    [table] if first.kind == WeightKind::Embedding => match &table[..] {
                        [vocab, hidden] => ty(&[hidden.clone(), vocab.clone()], layer_codes)?,
                        _ => None,
                    },
                    [one] => ty(one, layer_codes)?,
                    // A LayerNorm's weight and bias, each its width.
                    [weight, bias] if first.kind == WeightKind::LayerNorm && weight == bias => {
                        ty(weight, None)?
                    }
                    // A packed pair is dense: packed sources fused at load are dequantized.
                    [gate, up] if first.kind == WeightKind::Linear && layer_codes.is_none() => {
                        match (ty(gate, None)?, ty(up, None)?) {
                            (Some(gate), Some(up)) => {
                                Some(quote!(<(#gate, #up) as #w::PackedN>::Out))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some(def) = handle else {
                    let ranks: Vec<usize> = shapes.iter().map(|s| s.len()).collect();
                    return Err(untypable(&format!(
                        "no handle holds weights of ranks {ranks:?} with codes {layer_codes:?}"
                    )));
                };
                def
            };
            let tensor = (ids.iter())
                .map(|id| program.weights.path(*id).join("."))
                .collect::<Vec<_>>()
                .join(" + ");
            let name = format_ident!(
                "{}",
                scratchy_forward_compiler_frontend::typed_emit::marker(&g.base)
            );
            let ty = quote!(__handles::#name);
            // The DSL weights the field stands in for, each by its path's marker; a field of more
            // than one (a packed pair, a bundle) has its own marker holding each.
            let weight_marker = |id: &WeightId| {
                scratchy_forward_compiler_frontend::typed_emit::marker(
                    &program.weights.path(*id).join("_"),
                )
            };
            let held: std::collections::BTreeSet<String> = ids.iter().map(weight_marker).collect();
            for id in &ids {
                dims.weight_markers.insert(id.0, weight_marker(id));
            }
            let family = match held.iter().collect::<Vec<_>>().as_slice() {
                [one] => one.to_string(),
                _ => name.to_string(),
            };
            let handle = TypedHandle {
                ty,
                weights: format_ident!("{family}"),
                held,
                name,
                def,
                tensor,
            };
            dims.handles.insert(g.base.clone(), handle);
        }
        Ok(dims)
    }

    pub fn handle(&self, base: &str) -> Option<&TypedHandle> {
        self.handles.get(base)
    }

    /// What field family `base` is held as: its `__stored` type's name and the structs its
    /// layers are held as (one, or the variants of that type, an enum); `None` for a family held
    /// at no storage.
    pub fn held(&self, base: &str) -> Option<(Ident, &[crate::stored::Held])> {
        let held = self.held.get(base)?;
        let alias = crate::weight_bindings::stored_alias(base);
        Some((format_ident!("{alias}"), held.as_slice()))
    }

    /// The field whose tensors the field `base` holds: its own, or, for a field that loads none
    /// of its own (a tied head), the field it reads them from. Two fields that hold one tensor
    /// name one field here.
    pub fn tensors_of<'a>(&'a self, base: &'a str) -> &'a str {
        self.tied.get(base).map_or(base, String::as_str)
    }

    /// Note that a layer of field family `base` is held as `held`.
    fn hold(&mut self, base: String, held: crate::stored::Held) {
        let family = self.held.entry(base).or_default();
        if !family.contains(&held) {
            family.push(held);
        }
    }

    /// `__weights`: a marker per DSL weight a typed field holds and per field of more than one,
    /// and what each field's holds (`HoldsWeight`), one concrete impl a weight.
    fn weights_module(&self) -> Option<TokenStream> {
        if self.handles.is_empty() {
            return None;
        }
        // Each DSL weight's marker, and each field's of more than one; each impl once (two
        // fields may hold one weight: a tied head and its embedding).
        let names: std::collections::BTreeSet<String> = (self.weight_markers.values().cloned())
            .chain(self.handles.values().map(|h| h.weights.to_string()))
            .collect();
        let markers = names.iter().map(|n| format_ident!("{n}"));
        let held: std::collections::BTreeSet<(String, &String)> = (self.handles.values())
            .flat_map(|h| h.held.iter().map(move |w| (h.weights.to_string(), w)))
            .collect();
        let holds = held.iter().map(|(field, w)| {
            let (field, w) = (format_ident!("{field}"), format_ident!("{w}"));
            quote!(impl ::scratchy_tensors::typed::HoldsWeight<#w> for #field {})
        });
        Some(quote! {
            /// The DSL weights the typed fields of `Weights` stand in for, as types, and what each
            /// field holds.
            pub mod __weights {
                #(pub enum #markers {})*
                #(#holds)*
            }
        })
    }

    /// Declare, beside the handles', every bound a tile output of `fuf` names that `model`
    /// states: the arena's extents (`arena_extent`) are spelled in `__dims` too, so a model has
    /// one marker per bound. A bucket's own bounds (`num_tokens`, `sk_bucket`: its rows, which
    /// [`arena_extent`] spells as types of their own) are no model's.
    pub(crate) fn declare_tile_bounds(&mut self, fuf: &crate::fuf::Fuf, model: &ModelParams) {
        fn named(dim: &crate::dim::Dim, out: &mut dyn FnMut(&str)) {
            use crate::dim::Dim;
            match dim {
                Dim::Bound(name) => out(name),
                Dim::Lit(_) => {}
                Dim::Mul(parts) | Dim::Add(parts) => parts.iter().for_each(|p| named(p, out)),
                Dim::Div(n, d) | Dim::FloorDiv(n, d) | Dim::CeilDiv(n, d) | Dim::Min(n, d) => {
                    named(n, out);
                    named(d, out);
                }
            }
        }
        let shapes = fuf.nodes.iter().flat_map(|n| n.outputs.iter().flatten());
        for dim in shapes {
            named(dim, &mut |name| {
                if model.bounds.contains_key(name) {
                    self.bounds.insert(name.to_string());
                }
            });
        }
    }

    /// `__dims`: one marker per bound the handles name, carrying `model`'s number for it. A bound
    /// the loader derived (`ModelParams::derived`) is spelled as its derivation over the bounds it
    /// reads, each a marker too, so the derivation's law is the type's: `head_dim` derived as
    /// `hidden_size / num_attention_heads` is that exact quotient, which rustc refuses where the
    /// heads do not divide the width. A derivation the bound's value is no longer (a later step
    /// restated it) is not the bound's, and its number is stated instead. Every bound the loader
    /// derived is declared, whether or not a handle names it (`vision_head_dim` as
    /// `vision_embed_dim / vision_num_heads`), so each derivation's law is a type of the model's.
    pub(crate) fn module(&self, model: &ModelParams) -> Result<TokenStream, String> {
        let dims = dim_markers(model, self.bounds.clone())?;
        let handles = (self.handles.values())
            .map(|TypedHandle { name, def, .. }| quote!(pub type #name = #def;));
        let stored = self.stored.then(|| {
            quote!(
                use super::__stored;
            )
        });
        let handles = (!self.handles.is_empty()).then(|| {
            quote! {
                /// The handle each typed field of `Weights` holds, by the field's name.
                pub mod __handles {
                    use super::__dims;
                    #stored
                    #(#handles)*
                }
            }
        });
        let weights = self.weights_module();
        Ok(quote! {
            /// The model's dims, as types: each bound its weights' shapes name, with its number.
            pub mod __dims {
                #dims
            }
            #handles
            #weights
        })
    }
}

/// Every bound `model`'s config states, as a dim marker with its number ([`dim_markers`]): the
/// model's facts as types, for a stage that reads them before any handle names them.
pub fn all_dim_markers(model: &ModelParams) -> Result<TokenStream, String> {
    dim_markers(model, model.bounds.keys().cloned().collect())
}

/// The markers of `named` and of every bound the loader derived, each carrying `model`'s number for
/// it — the body of a `__dims` module. A bound the loader derived (`ModelParams::derived`) is
/// spelled as its derivation over the bounds it reads, each a marker too, so the derivation's law
/// is the type's: `head_dim` derived as `hidden_size / num_attention_heads` is that exact quotient,
/// which rustc refuses where the heads do not divide the width. A derivation the bound's value is no
/// longer (a later step restated it) is not the bound's, and its number is stated instead.
fn dim_markers(
    model: &ModelParams,
    mut named: std::collections::BTreeSet<String>,
) -> Result<TokenStream, String> {
    {
        named.extend(
            model
                .derived
                .keys()
                .filter(|b| model.bounds.contains_key(*b))
                .cloned(),
        );
        let mut todo: Vec<String> = named.iter().cloned().collect();
        let mut markers = std::collections::BTreeMap::new();
        let mut spelled = false;
        while let Some(b) = todo.pop() {
            let n = *model.bounds.get(&b).ok_or_else(|| {
                format!("a weight's shape names `{b}`, which the model's config does not state")
            })?;
            u32::try_from(n).map_err(|_| format!("`{b}` = {n} exceeds u32"))?;
            let derived = (model.derived.get(&b))
                .filter(|d| crate::shape::eval_closed_dim(d, &model.bounds) == Some(n));
            let num = match derived {
                Some(dim) => {
                    let mut reads = std::collections::BTreeSet::new();
                    let t = dim_tokens(dim, &mut reads)?;
                    todo.extend(reads.into_iter().filter(|r| named.insert(r.clone())));
                    spelled = true;
                    quote!(<#t as ::scratchy_tensors::typed::Dim>::Num)
                }
                None => unsigned_tokens(n),
            };
            let marker = format_ident!(
                "{}",
                scratchy_forward_compiler_frontend::typed_emit::marker(&b)
            );
            markers.insert(
                b,
                quote! {
                    pub enum #marker {}
                    impl ::scratchy_tensors::typed::Dim for #marker {
                        type Num = #num;
                    }
                },
            );
        }
        let markers = markers.into_values();
        // A derivation names its reads as `__dims::<marker>`, as a handle does: the markers live
        // in a module of that name.
        let reads = spelled.then(|| {
            quote!(
                use super::__dims;
            )
        });
        Ok(quote! {
            #reads
            #(#markers)*
        })
    }
}

/// `n` as its type-level number: a literal dim is the number itself
/// (`scratchy_tensors::typed::unsigned_path`).
pub fn unsigned_tokens(n: u64) -> TokenStream {
    (scratchy_tensors::typed::unsigned_path(n).parse()).expect("a typenum path is Rust tokens")
}

/// `dim` as a type in the model's `__dims`, each bound it names into `bounds`.
fn dim_tokens(
    dim: &crate::dim::Dim,
    bounds: &mut std::collections::BTreeSet<String>,
) -> Result<TokenStream, String> {
    dim_type(dim, &mut |name| {
        bounds.insert(name.to_string());
        let marker = bound_marker(name);
        Ok(quote!(__dims::#marker))
    })
}

/// A config bound's marker type's name.
pub fn bound_marker(name: &str) -> Ident {
    format_ident!(
        "{}",
        scratchy_forward_compiler_frontend::typed_emit::marker(name)
    )
}

/// `dim` as a type, each bound it names spelled by `bound`: a product, sum or quotient over the
/// shared `scratchy_tensors::typed` operators, in the order the dim states it.
pub fn dim_type<F: FnMut(&str) -> Result<TokenStream, String>>(
    dim: &crate::dim::Dim,
    bound: &mut F,
) -> Result<TokenStream, String> {
    use crate::dim::Dim;
    let w = quote!(::scratchy_tensors::typed);
    match dim {
        Dim::Bound(name) => bound(name),
        Dim::Lit(n) => {
            u32::try_from(*n).map_err(|_| format!("literal dim {n} exceeds u32"))?;
            Ok(unsigned_tokens(*n))
        }
        Dim::Mul(parts) | Dim::Add(parts) => {
            let op = match dim {
                Dim::Mul(_) => quote!(Mul),
                _ => quote!(Add),
            };
            let types = (parts.iter())
                .map(|p| dim_type(p, bound))
                .collect::<Result<Vec<_>, _>>()?;
            let (last, rest) = types
                .split_last()
                .ok_or_else(|| format!("an empty {op} in a shape"))?;
            Ok((rest.iter().rev()).fold(last.clone(), |acc, t| quote!(#w::#op<#t, #acc>)))
        }
        Dim::Div(n, d) => {
            let (n, d) = (dim_type(n, bound)?, dim_type(d, bound)?);
            Ok(quote!(#w::Div<#n, #d>))
        }
        Dim::FloorDiv(n, d) => {
            let (n, d) = (dim_type(n, bound)?, dim_type(d, bound)?);
            Ok(quote!(#w::FloorDiv<#n, #d>))
        }
        Dim::CeilDiv(n, d) => {
            let (n, d) = (dim_type(n, bound)?, dim_type(d, bound)?);
            Ok(quote!(#w::CeilDiv<#n, #d>))
        }
        Dim::Min(a, b) => {
            let (a, b) = (dim_type(a, bound)?, dim_type(b, bound)?);
            Ok(quote!(#w::Min<#a, #b>))
        }
    }
}

/// Group `accessors` by their `(base, layer)` split.
///
/// Outcomes:
/// - Single unindexed accessor → `AccessorGroup { kind: Unindexed }`.
/// - Layered family covering `0..N` contiguously →
///   `AccessorGroup { kind: LayeredContiguous }` (Vec compression).
/// - Layered family with gaps or non-zero start →
///   `AccessorGroup { kind: LayeredSparse }` (per-layer fallback).
///
/// Panics on:
/// - a base mixing layered and unindexed entries;
/// - a base whose entries declare conflicting `rust_type`s.
pub fn group_accessors_by_base(accessors: &[WeightAccessor]) -> Vec<AccessorGroup<'_>> {
    use std::collections::BTreeMap;

    struct Bucket<'a> {
        rust_type: TokenStream,
        rust_type_str: String,
        layered_entries: BTreeMap<UnrollIndex, &'a WeightAccessor>,
        unindexed: Option<&'a WeightAccessor>,
    }

    let mut by_base: BTreeMap<String, Bucket<'_>> = BTreeMap::new();
    for acc in accessors {
        let (base, layer) = accessor_base_layer(acc);
        let ty_str = acc.rust_type.to_string();
        let entry = by_base.entry(base.clone()).or_insert_with(|| Bucket {
            rust_type: acc.rust_type.clone(),
            rust_type_str: ty_str.clone(),
            layered_entries: BTreeMap::new(),
            unindexed: None,
        });
        if entry.rust_type_str != ty_str {
            panic!(
                "Weights accessor base `{base}` has mismatched types across layers: \
                 `{}` vs `{ty_str}`",
                entry.rust_type_str,
            );
        }
        match layer {
            Some(n) => {
                if entry.layered_entries.insert(n, acc).is_some() {
                    panic!("Weights accessor base `{base}` has duplicate layer index {n}",);
                }
            }
            None => {
                if entry.unindexed.is_some() {
                    panic!("Weights accessor base `{base}` has multiple unindexed entries",);
                }
                entry.unindexed = Some(acc);
            }
        }
    }

    by_base
        .into_iter()
        .map(|(base, tape_index)| {
            match (tape_index.unindexed, tape_index.layered_entries.is_empty()) {
                (Some(acc), true) => AccessorGroup {
                    base,
                    rust_type: tape_index.rust_type,
                    kind: AccessorGroupKind::Unindexed,
                    entries: vec![(None, acc)],
                },
                (None, false) => {
                    let layers: Vec<UnrollIndex> =
                        tape_index.layered_entries.keys().copied().collect();
                    let starts_at_zero = layers.first().copied() == Some(UnrollIndex(0));
                    let contiguous = layers.iter().enumerate().all(|(i, l)| l.0 == i as u64);
                    let kind = if starts_at_zero && contiguous {
                        AccessorGroupKind::LayeredContiguous
                    } else {
                        // Real-world examples: DeepSeek MoE (layers
                        // 1..N), per-window-size attention overrides,
                        // any future per-layer-conditional accessor.
                        // Keep the legacy `match layer { … }` shape so
                        // these compile without forcing a Vec
                        // representation that doesn't fit.
                        AccessorGroupKind::LayeredSparse
                    };
                    let entries: Vec<(Option<UnrollIndex>, &WeightAccessor)> = layers
                        .iter()
                        .map(|l| (Some(*l), tape_index.layered_entries[l]))
                        .collect();
                    AccessorGroup {
                        base,
                        rust_type: tape_index.rust_type,
                        kind,
                        entries,
                    }
                }
                _ => panic!("Weights accessor base `{base}` mixes layered and non-layered fields",),
            }
        })
        .collect()
}

/// The checkpoint name of the tensor whose layer-0 name is `layer0`, at each of `layers` layers:
/// `<root>.<layer>.<tail>`, its root the decoder's (`model.layers`), the vision tower's or an
/// MM decoder's.
fn layer_names(
    layer0: &str,
    layers: u32,
    vision_layered_root_with_zero: Option<&str>,
    decoder_layered_root_with_zero: Option<&str>,
) -> Vec<String> {
    let (root, tail) = match layer0.strip_prefix("model.layers.0.") {
        Some(tail) => ("model.layers", tail),
        None => {
            let (zero, tail) = [
                vision_layered_root_with_zero,
                decoder_layered_root_with_zero,
            ]
            .into_iter()
            .flatten()
            .find_map(|zero| Some((zero, layer0.strip_prefix(zero)?)))
            .unwrap_or_else(|| {
                panic!(
                    "layered tensor `{layer0}` doesn't start with `model.layers.0.` or the \
                         per-arch vision/decoder layered root"
                )
            });
            let root =
                (zero.strip_suffix(".0.").or_else(|| zero.strip_suffix(".0"))).unwrap_or(zero);
            (root, tail)
        }
    };
    (0..layers)
        .map(|layer| format!("{root}.{layer}.{tail}"))
        .collect()
}

/// Emit the unindexed accessor's let-binding (the prefix is a baked `&str` literal, so no runtime
/// `format!` machinery is needed). The returned tokens include the trailing `;` and the leading
/// `let #name = …`.
fn emit_unindexed_let(name: &syn::Ident, plan: &FieldLoad) -> TokenStream {
    match plan {
        FieldLoad::Norm(load) => {
            let expr = crate::stored::norm_load_expr(load, &|path: &str| vec![path.to_string()]);
            quote! {
                let #name = #expr?;
            }
        }
        FieldLoad::Tensor(load) => {
            let expr = crate::stored::tensor_load_expr(load, &|path: &str| vec![path.to_string()]);
            quote! {
                let #name = #expr?;
            }
        }
        FieldLoad::Stored(load) => {
            let expr = crate::stored::load_expr(load, &|path: &str| vec![path.to_string()]);
            quote! {
                let #name = #expr?;
            }
        }
        FieldLoad::Bundle(load) => {
            let expr = crate::stored::bundle_load_expr(load, &|path: &str| vec![path.to_string()]);
            quote! {
                let #name = #expr?;
            }
        }
    }
}

/// What a layered plan holds one layer at, if it is held at a storage: a stored weight's or
/// bundle's struct. A family whose layers differ in it (an OptiQ map's per-layer widths) is
/// loaded per layer.
fn layer_holding(plan: &FieldLoad) -> Option<crate::stored::Held> {
    match plan {
        FieldLoad::Stored(load) => Some(load.held()),
        FieldLoad::Bundle(load) => Some(load.held()),
        _ => None,
    }
}

/// Emit the let-binding(s) for one [`AccessorGroup`].
///
/// - `Unindexed` → one `let <base> = <load_call>;` (delegates to
///   [`emit_unindexed_let`]).
/// - `LayeredContiguous` → one `let <base>: Vec<T> = (0..N).map(|layer|
///   { … }).collect()?;`. The per-iteration body comes from
///   [`emit_layered_load_body`], which rewrites the layer-0-baked
///   prefix(es) into runtime `format!()` calls.
/// - `LayeredSparse` → one `let <base>_<L> = …;` per entry — same
///   shape as the legacy pre-Vec-compression let chain. Used when
///   the layered family has gaps or doesn't start at layer 0
///   (e.g. DeepSeek MoE on layers 1..N), since `Vec[layer as usize]`
///   would be off-by-one without an offset.
fn emit_group_let(
    group: &AccessorGroup<'_>,
    plans: &std::collections::BTreeMap<String, &FieldLoad>,
    model: &ModelParams,
    is_vision: bool,
) -> TokenStream {
    match group.kind {
        AccessorGroupKind::Unindexed => {
            let base_ident = syn::Ident::new(&group.base, proc_macro2::Span::call_site());
            let acc = group.entries[0].1;
            let plan = plans
                .get(&acc.name.to_string())
                .copied()
                .expect("unindexed accessor missing from plan map");
            emit_unindexed_let(&base_ident, plan)
        }
        AccessorGroupKind::LayeredSparse => {
            // Each entry keeps its per-layer field name and gets
            // its own per-FieldLoad let — same as the pre-grouping
            // codegen. Order follows `entries`'s sort by layer
            // index.
            let lets: Vec<TokenStream> = group
                .entries
                .iter()
                .map(|(_, acc)| {
                    let plan = plans
                        .get(&acc.name.to_string())
                        .copied()
                        .expect("sparse-layered accessor missing from plan map");
                    emit_unindexed_let(&acc.name, plan)
                })
                .collect();
            quote! { #(#lets)* }
        }
        AccessorGroupKind::LayeredContiguous => {
            let base_ident = syn::Ident::new(&group.base, proc_macro2::Span::call_site());
            // Plan from the first entry (layer 0). All entries share
            // this plan modulo their names, which emit_layered_load_body
            // derives per layer.
            let l0 = group.entries[0].1;
            let plan = plans
                .get(&l0.name.to_string())
                .copied()
                .expect("layered group's layer-0 accessor missing from plan map");
            // MLX-native mixed/dynamic quant (OptiQ): each per-layer accessor was planned at its
            // own layer index, so a group whose layers are held apart yields differing holdings.
            // Every layer's plan, only when they differ (a uniform group keeps the one plan).
            let per_layer: Option<Vec<&FieldLoad>> = {
                let layer_plans: Vec<&FieldLoad> = (group.entries.iter())
                    .map(|(_, acc)| {
                        plans
                            .get(&acc.name.to_string())
                            .copied()
                            .expect("a layered group's accessor missing from the plan map")
                    })
                    .collect();
                let first = layer_holding(plan);
                (layer_plans.iter())
                    .any(|p| layer_holding(p) != first)
                    .then_some(layer_plans)
            };
            // `n_layers` may be less than `num_hidden_layers` — a
            // contiguous-from-zero group can be partial (e.g.
            // DeepSeek's `mlp_down_proj` is layer 0 only; layers 1..N
            // use `moe` instead). The helper is parameterized by
            // `entries.len()`, and the static-slice rows only ever
            // index 0..n_layers, so partial coverage is fine.
            let n_layers = group.entries.len() as u32;
            // Vision-side layered root: `<default_root>.<layered_subpath>`
            // baked from `vision_safetensors_layout` in the per-arch config.
            // Examples: `visual.blocks` (Qwen), `vision_tower.vision_model
            // .encoder.layers` (Gemma3-MM). `None` for decoder bodies.
            let vision_root_owned: Option<String> = if is_vision {
                let layout = model
                    .arch
                    .safetensors
                    .clone()
                    .expect("vision safetensors layout enforced at config parse");
                Some(format!(
                    "{}.{}",
                    layout.default_root, layout.layered_subpath
                ))
            } else {
                None
            };
            // Decoder-side layered root, from the one decoder-root
            // resolution [`safetensors_prefix`] also keys by.
            let decoder_root_owned = under_root(&model.arch.decoder_root(), "layers");
            let call = emit_layered_load_body(
                plan,
                n_layers,
                vision_root_owned.as_deref(),
                &decoder_root_owned,
                per_layer.as_deref(),
            );
            quote! {
                let #base_ident = #call;
            }
        }
    }
}

/// Emit the full `Result<Vec<T>>` expression for a layered accessor's load: each layer's, at
/// its tensors' names.
///
/// A tied head is unindexed, so never a layered group's.
fn emit_layered_load_body(
    plan: &FieldLoad,
    n_layers: u32,
    // A vision body's per-model layered root; `None` for a decoder body.
    vision_layered_root: Option<&str>,
    decoder_layered_root: &str,
    // `Some(each layer's plan)` when this layered group's layers are held apart (MLX-native
    // mixed/dynamic quant, OptiQ); the held arms then load each layer at its own. `None` = uniform.
    per_layer: Option<&[&FieldLoad]>,
) -> TokenStream {
    let n_lit = proc_macro2::Literal::u32_unsuffixed(n_layers);
    // Build the `<root>.0.` form for `layer_names`. `None` for decoder bodies.
    let vision_zero_prefix: Option<String> = vision_layered_root.map(|r| format!("{r}.0."));
    let vision_zero_prefix_ref: Option<&str> = vision_zero_prefix.as_deref();
    // `<decoder_root>.0.` form for `layer_names` under decoder bodies
    // whose variant overrides the default `model.layers.<L>.<suffix>`
    // template (Gemma3-MM nests under `language_model.<...>`). Empty
    // when the root is the canonical `model.layers` (no override).
    let decoder_zero_prefix: Option<String> = if decoder_layered_root != "model.layers" {
        Some(format!("{decoder_layered_root}.0."))
    } else {
        None
    };
    let decoder_zero_prefix_ref: Option<&str> = decoder_zero_prefix.as_deref();
    match plan {
        FieldLoad::Norm(load) => {
            let names = |path: &str| {
                layer_names(
                    path,
                    n_layers,
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                )
            };
            let expr = crate::stored::norm_load_expr(load, &names);
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> { #expr })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::Stored(load) => {
            assert!(
                per_layer.is_none(),
                "a stored linear's layers are held at one storage, one struct"
            );
            let names = |path: &str| {
                layer_names(
                    path,
                    n_layers,
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                )
            };
            let expr = crate::stored::load_expr(load, &names);
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> { #expr })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::Tensor(load) => {
            let names = |path: &str| {
                layer_names(
                    path,
                    n_layers,
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                )
            };
            let expr = crate::stored::tensor_load_expr(load, &names);
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> { #expr })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
        FieldLoad::Bundle(load) => {
            let path = |path: &str| {
                layer_names(
                    path,
                    n_layers,
                    vision_zero_prefix_ref,
                    decoder_zero_prefix_ref,
                )
            };
            // Layers held apart load each at its own struct, into their family's enum: one load
            // per struct, the layers it holds matched to it (the last struct's, every other).
            let expr = match per_layer {
                None => crate::stored::bundle_load_expr(load, &path),
                Some(layers) => {
                    let mut structs: Vec<(&crate::stored::BundleLoad, Vec<u32>)> = Vec::new();
                    for (layer, plan) in (0u32..).zip(layers) {
                        let FieldLoad::Bundle(at) = plan else {
                            panic!("a bundle family's layer {layer} is planned as no bundle");
                        };
                        match structs.iter_mut().find(|(s, _)| s.held() == at.held()) {
                            Some((_, held)) => held.push(layer),
                            None => structs.push((at, vec![layer])),
                        }
                    }
                    let last = structs.len() - 1;
                    let arms = structs.iter().enumerate().map(|(i, (at, held))| {
                        let expr = crate::stored::bundle_load_expr(at, &path);
                        let held = held
                            .iter()
                            .map(|&l| proc_macro2::Literal::u32_unsuffixed(l));
                        match i == last {
                            true => quote!(_ => #expr,),
                            false => quote!(#(#held)|* => #expr,),
                        }
                    });
                    quote!(match layer { #(#arms)* })
                }
            };
            quote! {
                (0u32..#n_lit)
                    .map(|layer: u32| -> ::anyhow::Result<_> { #expr })
                    .collect::<::anyhow::Result<::std::vec::Vec<_>>>()?
            }
        }
    }
}

/// Emit one accessor method per base name on the per-arch `Weights`
/// struct. Layered bases (`input_layernorm_0`, `input_layernorm_1`,
/// …) — backed by a single `Vec<T>` field — produce
/// `pub fn input_layernorm(&self, layer: u32) -> &RmsNorm { &self.input_layernorm[layer as usize] }`.
/// Non-layered bases get the same signature for caller uniformity;
/// the body returns `&self.<base>` and ignores the layer arg.
///
/// Compresses what used to be a 40-arm `match layer` per accessor
/// into a single slice index — the 578-line `impl Weights { … }`
/// block on commandr collapses to ~50 lines, and llama's 28k-line
/// equivalent collapses by the same proportion.
///
/// Returns an `impl Weights { ... }` block. Empty (zero accessors)
/// is fine — the impl block is then elided entirely.
fn emit_weights_accessor_methods(accessors: &[WeightAccessor], dims: &ModelDims) -> TokenStream {
    let groups = group_accessors_by_base(accessors);
    if groups.is_empty() {
        return TokenStream::new();
    }
    // Per-method `#[cfg]` / `#[inline]` / `#[allow(dead_code)]` are
    // redundant — the impl block carries the cfg, the methods are
    // trivial enough that LLVM inlines them in release without the
    // hint, and the unused-warning is suppressed at the impl level.
    // Dropping per-method attrs collapses each accessor from ~7
    // lines to ~3.
    let methods: Vec<TokenStream> = groups
        .iter()
        .map(|g| {
            let base_ident = syn::Ident::new(&g.base, proc_macro2::Span::call_site());
            let ty = dims.handle(&g.base).map_or(&g.rust_type, |h| &h.ty);
            match g.kind {
                AccessorGroupKind::LayeredContiguous => quote! {
                    pub fn #base_ident(&self, layer: u32) -> &#ty {
                        unsafe { self.#base_ident.get_unchecked(layer as usize) }
                    }
                },
                AccessorGroupKind::Unindexed => quote! {
                    pub fn #base_ident(&self, _: u32) -> &#ty { &self.#base_ident }
                },
                AccessorGroupKind::LayeredSparse => {
                    // Per-layer fields → match arms. Codegen-issued
                    // static rows only ever pass layers that exist
                    // (guaranteed by fan_out's per-claim layer
                    // plumbing), so `unreachable_unchecked()` on non-
                    // emitted layers is safe.
                    let arms: Vec<TokenStream> = g
                        .entries
                        .iter()
                        .map(|(layer, acc)| {
                            let layer_lit = proc_macro2::Literal::u32_unsuffixed(
                                layer.expect("LayeredSparse entry has Some(layer)").0 as u32,
                            );
                            let fname = &acc.name;
                            quote! { #layer_lit => &self.#fname, }
                        })
                        .collect();
                    quote! {
                        pub fn #base_ident(&self, layer: u32) -> &#ty {
                            match layer {
                                #(#arms)*
                                _ => unsafe { ::core::hint::unreachable_unchecked() },
                            }
                        }
                    }
                }
            }
        })
        .collect();
    quote! {
        #[allow(dead_code)]
        impl Weights {
            #(#methods)*
        }
    }
}

/// The accessor RETURN TYPE for a weight kind: the type of the `Weights` field the tape-derived
/// accessor set binds it to (adding a variant without a row in the table is a
/// non-exhaustive-match build error).
pub(crate) fn weight_kind_rust_type(kind: &crate::weight_vocab::WeightKind) -> Option<TokenStream> {
    // The mapping itself lives on `WeightKind` (`scratchy_subtile::handoff`) so a target's
    // compiler reads the SAME table when it compares accessor group signatures. Here it only
    // becomes tokens.
    kind.rust_type_name().map(|ty| {
        ty.parse()
            .expect("weight kind rust type is a valid type path")
    })
}

/// Ident for a per-workload-point `static <PREFIX>_<m>`: `METAL_TAPES_M_64` /
/// `METAL_TAPES_M_64_SK_2048`.
pub fn bucket_static_ident(prefix: &str, wp: WorkloadPoint) -> proc_macro2::Ident {
    if wp.sk_bucket == 0 {
        format_ident!("{}_{}", prefix, wp.num_tokens)
    } else {
        format_ident!("{}_{}_SK_{}", prefix, wp.num_tokens, wp.sk_bucket)
    }
}

/// Walk the FUF from the end, skipping nodes appended by lowering
/// passes that aren't the body's terminal output:
///
/// - `OpKind::MmEmbedSplice` — `tp_lowering::insert_mm_splices`
///   pushes one per image-bearing batch; semantically adjacent to
///   the Embed, lives at array tail for `push`-based insertion.
/// - `OpKind::LoadRows` — `rows_lowering::materialize_rows`
///   pushes one per row extern the body reads (`pixels`, `pos_embeds`,
///   `target_hidden`) to materialize it as a tile; semantically the FIRST
///   ops (everything reads from them), but they live at array tail for
///   the same `push`-based reason. Mistaking one for the terminal would
///   return its tile instead of the body's output.
///
/// The "last node" for backbone-output / terminal-subgraph
/// identification must be the body's actual terminal — the lm_head
/// Gemm (tp=1) or its AllGather wrapper (tp>1) for decoders, the
/// merger MLP's bias_add for vision encoders.
pub fn last_non_splice_node(fuf: &Fuf) -> Option<&crate::fuf::FufNode> {
    fuf.nodes.iter().rev().find(|n| {
        !matches!(
            n.op,
            crate::classified::OpKind::MmEmbedSplice | crate::classified::OpKind::LoadRows(_)
        )
    })
}

/// How the FUF's terminal node maps onto the backbone/lm_head split.
///
/// - [`BackboneLayout::Decoder`] — the FUF ends in `gemm(<tile>,
///   lm_head)` (or that gemm followed by an `AllGather` at tp>1).
///   The backbone is everything except the lm_head Gemm, whose
///   hidden-state input is what `forward_backbone` returns.
/// - [`BackboneLayout::Encoder`] — the FUF's terminal is NOT
///   `gemm(_, lm_head)`. Covers text-side encoders (ModernBERT)
///   AND every `#[vision_forward]` body (Qwen2-VL / Qwen2.5-VL /
///   SigLIP / …) since vision bodies don't have a trainable
///   lm_head. The whole pipeline is the backbone, the lm_head slice
///   is empty, and `forward` returns the FUF's last-node output
///   directly.
#[derive(Clone, Copy, Debug)]
pub enum BackboneLayout {
    Decoder,
    Encoder,
}

/// Classify the FUF's terminal as decoder vs encoder: a decoder reads its logits through the
/// head weight ([`head_weight`]); an encoder reads them through no such weight.
pub fn backbone_layout(fuf: &Fuf, program: &Program) -> BackboneLayout {
    match head_weight(fuf, program) {
        Some(_) => BackboneLayout::Decoder,
        None => BackboneLayout::Encoder,
    }
}

/// The head weight a decoder's logits read: the terminal `gemm(<tile>, <head weight>)`'s weight
/// — the [`LM_HEAD_ROLE`] weight — optionally behind an `AllGather` (tp>1's vocab-parallel head
/// Gemm) and terminal post-ops (granite's `logits_scaling` multiply, gemma2's
/// `final_logit_softcapping`). `None` for an encoder: a terminal reading no head weight — text
/// encoders (ModernBERT) and every `#[vision_forward]` body — or one whose Gemm does not read
/// the `LM_HEAD_ROLE` weight.
///
/// The one statement of which weight the head is: the loader plan, the terminal classification
/// ([`backbone_layout`]) and the metal tape's vote facts all take this walk, never their own.
/// Misreading a decoder as an encoder bakes a logits width of `hidden_size`, and the argmax
/// kernel then scans only the first `hidden_size` of `vocab_size` logits — greedy decode picks
/// low-id tokens (asterisks and single characters) while sampling, which does not use that
/// kernel, stays clean.
pub fn head_weight(fuf: &Fuf, program: &Program) -> Option<WeightId> {
    let last_node = last_non_splice_node(fuf).expect("FUF must be non-empty to emit a forward fn");
    // Walk back over any chain of terminal post-ops; gemma2 has BOTH a softcap and (via other
    // stems) a scale, and a decoder must not be misread because its logits get post-processed.
    let mut last_node = last_node;
    loop {
        let terminal_postop = match last_node.op {
            // granite `logits_scaling`, commandr `logit_scale`
            crate::classified::OpKind::Mul => last_node
                .inputs
                .iter()
                .any(|i| matches!(i, FufInput::Scalar(_))),
            // gemma2 `final_logit_softcapping`
            crate::classified::OpKind::TanhSoftCap => true,
            _ => false,
        };
        if !terminal_postop {
            break;
        }
        match last_node
            .inputs
            .iter()
            .find(|i| matches!(i, FufInput::Tile { .. }))
        {
            Some(FufInput::Tile { id, .. }) => last_node = fuf.get(*id),
            _ => break,
        }
    }
    let lm_head_node = if last_node.op == crate::classified::OpKind::AllGather {
        // tp>1: walk past the AllGather to the underlying Gemm.
        // AllGather has exactly one tile input by construction.
        match last_node.inputs.first() {
            Some(FufInput::Tile { id, .. }) => fuf.get(*id),
            _ => return None,
        }
    } else {
        last_node
    };

    // Decoder shape: `gemm(<tile>, <lm_head weight>)`.
    if lm_head_node.op != crate::classified::OpKind::Gemm {
        return None;
    }
    let head = match lm_head_node.inputs.get(1) {
        Some(FufInput::Weight { id, .. })
            if program.weights.path(*id).first().map(|s| s.as_str())
                == Some(crate::config::LM_HEAD_ROLE) =>
        {
            *id
        }
        _ => return None,
    };
    matches!(lm_head_node.inputs.first(), Some(FufInput::Tile { .. })).then_some(head)
}

/// Build the workload-point bounds map the tape lowering consumes —
/// model.bounds + the workload-specific `num_tokens` and `sk_bucket`
/// overrides.
pub fn bounds_for_wp(
    model: &ModelParams,
    wp: WorkloadPoint,
    tp_world_size: u8,
) -> BTreeMap<String, u64> {
    let mut bounds = model.bounds.clone();
    bounds.insert("num_tokens".to_string(), wp.num_tokens);
    bounds.insert("sk_bucket".to_string(), wp.sk_bucket);
    // At tp>1, runtime weights are per-rank shards; the codegen
    // `gemm_nk_from_fuf` evaluates the FUF's symbolic `Shape`
    // against this bounds map and bakes the resulting (n, k) into
    // the emitted `Instruction` for `assert_weight_shape` to check
    // at runtime. Per-rank weights ⇒ per-rank bounds, or the
    // assertion (added in 812452cff) panics with a sharded/unsharded
    // K mismatch on the first row-parallel gemm.
    if tp_world_size > 1 {
        let tp = tp_world_size as u64;
        for k in [
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
        ] {
            if let Some(v) = bounds.get_mut(k) {
                *v = (*v / tp).max(1);
            }
        }
    }
    bounds
}

/// Whether this model uses rotary position embeddings — any `Rotary` extern
/// input in the Fuf. Drives `CanonicalParams::ROPE_ON_READ` (rope-on-read is
/// the universal default for rope models) and the matching
/// `ScratchyWeights::rope_on_read()` the worker reads. Same predicate as the
/// rotary-cache detection in `emit_weights_struct`.
pub fn fuf_uses_rotary(fuf: &Fuf) -> bool {
    fuf.nodes.iter().any(|n| {
        n.inputs.iter().any(|i| {
            matches!(
                i,
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::Rotary,
                    ..
                }
            )
        })
    })
}

/// How a forward's rope ops pair a head's lanes ([`OpKind::ropes_adjacent_lanes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanePairs {
    /// The halves of the rot window (NeoX).
    Halves,
    /// Adjacent lanes `(2i, 2i + 1)`.
    Adjacent,
}

/// How a forward's rope ops pair a head's lanes. `None` for a forward without rotary.
pub fn fuf_rope(fuf: &Fuf) -> Option<LanePairs> {
    fuf_uses_rotary(fuf).then(
        || match fuf.nodes.iter().any(|n| n.op.ropes_adjacent_lanes()) {
            true => LanePairs::Adjacent,
            false => LanePairs::Halves,
        },
    )
}

/// The layers whose ops read or write the paged KV cache, ascending: every layer of a uniform
/// decoder, a recurrent hybrid's attention layers only (its Mamba / Gated-DeltaNet layers hold
/// none), no layer of an encoder or a vision tower. The KV pool holds these layers' tensors.
#[derive(Default)]
pub struct KvCacheLayers(Vec<u32>);

impl KvCacheLayers {
    /// The layer index of every `kv_cache[layer]` the unrolled graph names.
    pub fn of(fuf: &Fuf) -> Self {
        let layers: std::collections::BTreeSet<u32> = fuf
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .filter_map(|i| match i {
                crate::fuf::FufInput::Extern {
                    kind: crate::classified::ExternKind::KvCache,
                    index,
                } => Some(index.map_or(0, |l| u32::try_from(l.0).expect("a u32 layer index"))),
                _ => None,
            })
            .collect();
        Self(layers.into_iter().collect())
    }

    /// The model reads or writes a paged KV cache at all.
    pub fn any(&self) -> bool {
        !self.0.is_empty()
    }

    /// How many layers hold KV.
    pub fn count(&self) -> usize {
        self.0.len()
    }

    /// The layers, when they are not all `num_hidden_layers` of them (nor none).
    pub fn proper_subset(&self, num_hidden_layers: usize) -> Option<&[u32]> {
        (self.any() && self.count() < num_hidden_layers).then_some(self.0.as_slice())
    }
}

/// ⭐ A FLOAT8 CACHE'S SCALES, from the config's own statement (its scheme's `kv_cache`,
/// [`crate::quantization::KvCacheScheme`]) — the reference's `_k_scale_float` / `_v_scale_float`
/// (spyre-inference `spyre_attn.py:1993-2002`, set by vLLM's `BaseKVCacheMethod` from the
/// checkpoint). A config that states no scheme stores K and V unscaled. A config that states one
/// holds its per-layer values only in the checkpoint's tensors, which no build-time path reads, so
/// its cache stays dense ([`scratchy_ir::DenseReason::StatedKvScales`]), never at an assumed scale.
fn kv_cache_scales(
    scheme: Option<crate::quantization::KvCacheScheme>,
) -> Result<scratchy_forward_compiler::KvCacheScales, scratchy_ir::DenseReason> {
    match scheme {
        None | Some(crate::quantization::KvCacheScheme::Absent) => {
            Ok(scratchy_forward_compiler::KvCacheScales::Unscaled)
        }
        Some(crate::quantization::KvCacheScheme::Stated) => {
            Err(scratchy_ir::DenseReason::StatedKvScales)
        }
    }
}

/// The model's KV codec, at the target's store (`store`, [`crate::target::KvStore`]): the coded
/// store's codec wherever its head table takes the model's rows (`codec_for`) — int8 at the heads a
/// target's kernels code, float8 at whole sticks of its float8 format and the scales its config
/// states — and dense everywhere else. A model a target would code but can't is named in the build
/// output. `operands` states where each class's values sit ([`attention_operands`]).
fn kv_codec_for(
    model: &ModelParams,
    head_dim: u32,
    global_head_dim: u32,
    kv_layers: &KvCacheLayers,
    operands: AttentionOperands,
    store: crate::target::KvStore,
) -> scratchy_forward_compiler::KvCodec {
    use scratchy_ir::model_facts::Values;
    use scratchy_ir::{DenseReason, KvRows, codec_for};
    let key_row_values = [operands.sliding, operands.full]
        .into_iter()
        .flatten()
        .any(|c| matches!(c.values, Values::KeyLeading(_)));
    let rows = match (kv_layers.any(), key_row_values) {
        (false, _) => KvRows::None,
        (true, true) => KvRows::KeyRowValues,
        (true, false) => KvRows::Heads {
            head_dim,
            global_head_dim,
        },
    };
    let (name, coded) = match store {
        crate::target::KvStore::Dense => return scratchy_forward_compiler::KvCodec::Dense,
        crate::target::KvStore::Int8(coded) => (
            "int8",
            codec_for(rows, coded).map(|()| scratchy_forward_compiler::KvCodec::Int8),
        ),
        crate::target::KvStore::Fp8E4m3(heads) => (
            "fp8",
            codec_for(rows, heads)
                .and_then(|()| {
                    kv_cache_scales(model.quantization.as_ref().map(|q| q.kv_cache_scheme))
                })
                .map(scratchy_forward_compiler::KvCodec::Fp8E4m3),
        ),
    };
    coded.unwrap_or_else(|reason| {
        if reason != DenseReason::NoKvCache {
            println!(
                "cargo:warning={name} KV: {} keeps a dense KV cache: {reason}",
                model.source_stem
            );
        }
        scratchy_forward_compiler::KvCodec::Dense
    })
}

/// A canonical's facts as the expression its generated `CanonicalParams::FACTS` states: every
/// group through its own constructor (an attention through `Attention::of`, a GDN through
/// `Gdn::of`: their laws bounds on their numbers as types), so the emitted const re-checks each
/// law when rustc type-checks it. The one serializer of the value the fill built (and a target's
/// bake read).
fn model_facts_tokens(f: scratchy_ir::model_facts::ModelFacts) -> TokenStream {
    use scratchy_ir::model_facts::{
        Attention, AttnClass, RopePairing, TargetRouting, TargetWidth, Vision, VisionRopePairing,
    };
    let m = quote! { ::scratchy_forward_compiler::model_facts };
    let u32_ = |v: u32| proc_macro2::Literal::u32_unsuffixed(v);
    let usize_ = |v: usize| proc_macro2::Literal::usize_unsuffixed(v);
    // Every float through its bits: the emitted value is the fill's value exactly.
    let f32_ = |v: f32| {
        let b = proc_macro2::Literal::u32_suffixed(v.to_bits());
        quote! { f32::from_bits(#b) }
    };
    let opt = |t: Option<TokenStream>| match t {
        Some(t) => quote! { ::core::option::Option::Some(#t) },
        None => quote! { ::core::option::Option::None },
    };
    let n = |v: u32| unsigned_tokens(u64::from(v));
    let class = |g: scratchy_ir::model_facts::HeadGeometry| {
        let (kv, hd, rot_start, rot_width, page) = (
            n(g.kv_heads().get()),
            n(g.head_dim().get()),
            n(g.rot().start().get()),
            n(g.rot().width().get()),
            n(g.page().get()),
        );
        let values = match g.values() {
            scratchy_ir::model_facts::Values::Own(d) => {
                let d = n(d.get());
                quote! { #m::OwnValues<#d> }
            }
            scratchy_ir::model_facts::Values::KeyLeading(d) => {
                let d = n(d.get());
                quote! { #m::KeyLeading<#d> }
            }
        };
        quote! { #m::Class<#kv, #hd, #values, #m::Rotates<#rot_start, #rot_width>, #page> }
    };
    let attention = opt(f.attention().map(|a: Attention| {
        let (q, base, global) = (
            n(a.q_heads().get()),
            class(a.class(AttnClass::Sliding)),
            class(a.class(AttnClass::Full)),
        );
        let scale = f32_(a.scale().get());
        let softcap = opt(a.softcap().map(|c| {
            let c = f32_(c.get());
            quote! { #m::SoftCap::new(#c) }
        }));
        let window = opt(a.window().map(|w| {
            let w = u32_(w.get());
            quote! { #m::AttnWindow::new(#w) }
        }));
        let rope = opt(a.rope().map(|r| match r.pairing() {
            RopePairing::Standard => quote! { #m::RopePairing::Standard },
            RopePairing::Proportional => quote! { #m::RopePairing::Proportional },
            RopePairing::Interleaved => quote! { #m::RopePairing::Interleaved },
        }));
        let mrope = match a.mrope() {
            Some(s) => {
                let s = s.get().map(n);
                quote! { #m::Mrope<#(#s),*> }
            }
            None => quote! { #m::NoMrope },
        };
        quote! {
            #m::Attention::of::<#q, #base, #global, #mrope>(
                #m::AttnScale::new(#scale),
                #softcap,
                #window,
                #rope,
            )
        }
    }));
    let vision = opt(f.vision().map(|v: Vision| {
        let (heads, hd, inf) = (
            u32_(v.heads().get()),
            u32_(v.head_dim().get()),
            usize_(v.in_features().get()),
        );
        let pairing = match v.pairing() {
            VisionRopePairing::RotateHalf => quote! { #m::VisionRopePairing::RotateHalf },
            VisionRopePairing::Interleaved => quote! { #m::VisionRopePairing::Interleaved },
        };
        let scale = f32_(v.scale().get());
        let grid = opt(v.patch_grid_side().map(|s| {
            let s = u32_(s.get());
            quote! { #m::PatchGridSide::new(#s) }
        }));
        let pool = opt(v.pool_kernel().map(|k| {
            let k = u32_(k.get());
            quote! { #m::PoolKernel::new(#k) }
        }));
        quote! {
            #m::Vision::new(
                #m::QueryHeads::new(#heads),
                #m::HeadDim::new(#hd),
                #m::InFeatures::new(#inf),
                #pairing,
                #m::AttnScale::new(#scale),
                #grid,
                #pool,
            )
        }
    }));
    let gdn = opt(f.gdn().map(|g| {
        let (kh, vh, kd, vd, ck, cd) = (
            n(g.k_heads().get()),
            n(g.v_heads().get()),
            n(g.k_dim().get()),
            n(g.v_dim().get()),
            n(g.conv_kernel().get()),
            unsigned_tokens(g.conv_dim().get() as u64),
        );
        quote! {
            ::scratchy_state_decoder_gdn::geometry::Gdn::of::<#kh, #vh, #kd, #vd, #ck, #cd>()
        }
    }));
    let drafter = opt(f.drafter().map(|d| {
        let (g, r, t) = (
            u32_(d.conv_group().get()),
            u32_(d.selector_rank().get()),
            u32_(d.mask_token().get()),
        );
        quote! {
            #m::Drafter::new(#m::ConvGroup::new(#g), #m::SelectorRank::new(#r), #m::TokenId::new(#t))
        }
    }));
    let target = opt(f.target().map(|t| {
        let hidden = usize_(t.hidden().get());
        let routing = match t.routing() {
            TargetRouting::Dense => quote! { #m::TargetRouting::Dense },
            TargetRouting::Experts => quote! { #m::TargetRouting::Experts },
        };
        let ctor = match t.width() {
            TargetWidth::Own => quote! { new },
            TargetWidth::Lent => quote! { lent },
        };
        quote! { #m::Target::#ctor(#m::HiddenSize::new(#hidden), #routing) }
    }));
    let kv_layers = opt(f.kv_layers().map(|l| {
        let l = l.get().iter().map(|&v| u32_(v));
        quote! { #m::KvLayers::new(&[#(#l),*]) }
    }));
    let kv_codec = match f.kv_codec() {
        scratchy_ir::KvCodec::Dense => quote! { ::scratchy_forward_compiler::KvCodec::Dense },
        scratchy_ir::KvCodec::Int8 => quote! { ::scratchy_forward_compiler::KvCodec::Int8 },
        scratchy_ir::KvCodec::Fp8E4m3(scratchy_ir::KvCacheScales::Unscaled) => quote! {
            ::scratchy_forward_compiler::KvCodec::Fp8E4m3(
                ::scratchy_forward_compiler::KvCacheScales::Unscaled
            )
        },
    };
    let act_dtype = match f.act_dtype() {
        scratchy_ir::model_facts::ActDtype::Bf16 => quote! { #m::ActDtype::Bf16 },
        scratchy_ir::model_facts::ActDtype::F16 => quote! { #m::ActDtype::F16 },
    };
    let scale_dtype = match f.scale_dtype() {
        scratchy_ir::model_facts::ScaleDtype::Bf16 => quote! { #m::ScaleDtype::Bf16 },
        scratchy_ir::model_facts::ScaleDtype::F16 => quote! { #m::ScaleDtype::F16 },
    };
    let hidden = usize_(f.hidden().get());
    let intermediate = opt(f.intermediate().map(|i| {
        let i = usize_(i.get());
        quote! { #m::IntermediateSize::new(#i) }
    }));
    let vocab = opt(f.vocab().map(|v| {
        let v = usize_(v.get());
        quote! { #m::VocabSize::new(#v) }
    }));
    let (eps, offset) = (f32_(f.eps().get()), f32_(f.norm_offset().get()));
    let final_softcap = opt(f.final_softcap().map(|c| {
        let c = f32_(c.get());
        quote! { #m::SoftCap::new(#c) }
    }));
    let spec_drafts = opt(f.spec_drafts().map(|d| {
        let d = u32_(d.get());
        quote! { #m::NumDrafts::new(#d) }
    }));
    let capture_slots = opt(f.capture_slots().map(|s| {
        let s = u32_(s.get());
        quote! { #m::CaptureSlots::new(#s) }
    }));
    quote! {
        #m::ModelFacts::new(#m::FactsParts {
            act_dtype: #act_dtype,
            scale_dtype: #scale_dtype,
            hidden: #m::HiddenSize::new(#hidden),
            intermediate: #intermediate,
            vocab: #vocab,
            eps: #m::RmsNormEps::new(#eps),
            norm_offset: #m::NormWeightOffset::new(#offset),
            final_softcap: #final_softcap,
            kv_codec: #kv_codec,
            kv_layers: #kv_layers,
            attention: #attention,
            vision: #vision,
            gdn: #gdn,
            drafter: #drafter,
            spec_drafts: #spec_drafts,
            capture_slots: #capture_slots,
            target: #target,
        })
    }
}

/// How a head's width stands to its target's, from its program's `as_dim` casts: a head that
/// states its rows at its target's width (`as_dim(<head-wide>, backbone_hidden_size)`) is lent it,
/// and [`ModelFacts::new`](scratchy_ir::model_facts::ModelFacts::new) holds the two equal; a head
/// with no cast reads its target through its own projection. A cast of any other two widths has
/// no fact for that law to read, so it is refused.
pub(crate) fn target_width(
    program: &Program,
    inferred: &crate::shape::Inferred,
) -> scratchy_ir::model_facts::TargetWidth {
    use crate::classified::{Expr, LocalId, Stmt};
    use crate::dim::Dim;
    let bound = |d: &Dim, name: &str| matches!(d, Dim::Bound(b) if b == name);
    // Each cast's source: the local `x = as_dim(y, ..)` reads.
    fn sources(
        stmts: &[Stmt],
        casts: &std::collections::HashSet<LocalId>,
        out: &mut Vec<(LocalId, LocalId)>,
    ) {
        for s in stmts {
            match s {
                Stmt::Assign {
                    target,
                    value: Expr::Local(source),
                } if casts.contains(target) => out.push((*target, *source)),
                Stmt::For { body, .. } => sources(body, casts, out),
                Stmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    sources(then_body, casts, out);
                    sources(else_body, casts, out);
                }
                _ => {}
            }
        }
    }
    let casts = program.dim_casts.keys().copied().collect();
    let mut cast_sources = Vec::new();
    sources(&program.statements, &casts, &mut cast_sources);
    assert_eq!(
        cast_sources.len(),
        program.dim_casts.len(),
        "as_dim: every cast reads one local"
    );
    for (local, source) in cast_sources {
        let stated = &program.dim_casts[&local];
        let own = (inferred.locals.get(&source)).and_then(|shape| shape.last());
        assert!(
            own.is_some_and(|d| bound(d, "hidden_size")) && bound(stated, "backbone_hidden_size"),
            "as_dim: `{}` (line {}) states {own:?} as {stated:?}; the one cast a model's facts \
             hold is a head's hidden width as its target's (`hidden_size` as \
             `backbone_hidden_size`)",
            program.locals.name(local),
            (program.locals.line(local)).map_or("?".to_string(), |l| l.to_string()),
        );
    }
    match program.dim_casts.is_empty() {
        true => scratchy_ir::model_facts::TargetWidth::Own,
        false => scratchy_ir::model_facts::TargetWidth::Lent,
    }
}

/// Whether a body reads its target's final hidden rows (`RowsExtern::TargetHidden`): a head.
pub fn fuf_reads_target_hidden(fuf: &Fuf) -> bool {
    fuf.nodes.iter().any(|n| {
        n.op == crate::classified::OpKind::LoadRows(
            scratchy_forward_compiler::RowsExtern::TargetHidden,
        )
    })
}

/// A canonical's facts at `tp_world_size`, from its config.
pub(crate) fn fill_canonical_params(
    model: &ModelParams,
    tp_world_size: u8,
    // The forward the facts are of: its attention classes ([`attention_operands`]), where its
    // rope ops pair lanes ([`fuf_rope`]) and the layers that cache any KV
    // ([`KvCacheLayers::of`]).
    fuf: &Fuf,
    // For a body that reads its target's hidden rows (a head), how its width stands to its
    // target's ([`target_width`]): the facts state its target then.
    target: Option<scratchy_ir::model_facts::TargetWidth>,
    // How the target stores a KV cache (`TargetEmitter::kv_store`).
    kv_store: crate::target::KvStore,
) -> scratchy_ir::model_facts::ModelFacts {
    let tp = tp_world_size as u32;
    let tp_us = tp_world_size as usize;
    let rope = fuf_rope(fuf);
    let kv_layers = &KvCacheLayers::of(fuf);
    // The attention classes as the forward's attention ops state them. A forward with no such op
    // (a vision tower's, one with no attention) reads its head from the config.
    let operands = attention_operands(fuf, model);
    let (base, global) = (operands.base(), operands.global());
    let head_dim = base.map_or(*model.bounds.get("head_dim").unwrap_or(&0) as u32, |c| {
        c.head_dim
    });
    let num_q_heads = (*model.bounds.get("num_attention_heads").unwrap_or(&0) as u32) / tp;
    let num_kv_heads = base.map_or(
        *model.bounds.get("num_key_value_heads").unwrap_or(&0) as u32,
        |c| c.kv_heads,
    ) / tp;
    // For text bodies this comes straight off `intermediate_size`. For
    // vision-only bodies (like Qwen2.5-VL) the bound is absent, but
    // `vision_intermediate_size_padded` carries the SwiGLU intermediate
    // width that `silu_and_mul_fused`'s split-point reads out of
    // `W::INTERMEDIATE_SIZE` at runtime — so fall back to that. Vision
    // is replicated per-rank, so don't divide by tp.
    let intermediate_size = if let Some(v) = model.bounds.get("intermediate_size") {
        (*v as usize) / tp_us
    } else if let Some(v) = model.bounds.get("vision_intermediate_size_padded") {
        *v as usize
    } else {
        0
    };
    let q_size = (num_q_heads as usize) * (head_dim as usize);

    let spec_drafts = *model.bounds.get("spec_drafts").unwrap_or(&0) as u32;
    // A DFlash2 drafter's geometry (its arch.json params), and the blocks of the rows a target
    // captures for one.
    let draft_conv_group = *model.bounds.get("conv_group_size").unwrap_or(&0) as u32;
    let draft_selector_rank = *model.bounds.get("selector_rank").unwrap_or(&0) as u32;
    let draft_mask_token = *model.bounds.get("mask_token_id").unwrap_or(&0) as u32;
    let draft_capture_slots = (model
        .layer_sets
        .get(crate::draft_capture::DRAFT_CAPTURE_LAYERS))
    .map_or(0, |s| s.members().len() as u32);

    // Vision-tower constants. Set in `#[vision_forward]` configs via
    // `vision_num_heads` / `vision_head_dim` bounds; absent in text
    // configs so the defaults (0 / 0.0) match the trait defaults
    // declared in `scratchy_forward_compiler::CanonicalParams`. Q_SIZE is the
    // rank-2 last-dim (`H*D`) the FUF carries; VISION_ATTN_SCALE is
    // `1/sqrt(head_dim)`.
    let vision_num_heads = *model.bounds.get("vision_num_heads").unwrap_or(&0) as u32;
    let vision_head_dim = *model.bounds.get("vision_head_dim").unwrap_or(&0) as u32;
    let vision_q_size = (vision_num_heads as usize) * (vision_head_dim as usize);
    let vision_in_features = *model.bounds.get("vision_in_features").unwrap_or(&0) as usize;
    let vision_attn_scale: f32 = if vision_head_dim > 0 {
        1.0_f32 / (vision_head_dim as f32).sqrt()
    } else {
        0.0
    };
    // Vision 2D-RoPE pairing convention (`vision_rope_style` config
    // key, validated at parse): absent/"neox_hw" → false (Qwen),
    // "interleaved_xy" → true (MoonViT / LocateAnything). Selects the
    // interleaved or split 2D vision rope at lowering.
    let vision_rope_interleaved =
        matches!(model.arch.rope_style.as_deref(), Some("interleaved_xy"));

    // SigLIP-style patch grid side (square); zero for arches that
    // don't carry an image-tower patch grid. `Instruction::AvgPool2d`
    // reads this to fold flat-row index → (row, col) on the encoder's
    // pooling pass.
    let vision_patch_grid_side = *model.bounds.get("vision_patch_grid_side").unwrap_or(&0) as u32;
    let vision_pool_kernel = *model.bounds.get("vision_pool_kernel").unwrap_or(&0) as u32;

    // The softmax scale: `attention_multiplier` (Granite) → `query_pre_attn_scalar` (Gemma2) →
    // 1/sqrt of a query head's key width as its config states it — its `head_dim`, explicit or
    // derived (`derive_implicit_bounds`: the DeepSeek family's un-rotated then rotated parts, which
    // an absorbed attention's key row, its latent then its rope part, is not) — with YaRN's
    // `mscale_all_dim` correction squared in where the config states one. 0.0 with no attention
    // path.
    let qk_width = (model.bounds.get("head_dim")).map_or(head_dim, |&d| {
        u32::try_from(d).expect("a head dim fits u32")
    });
    let attn_scale: f32 = if let Some(s) = model.scalars.get("attention_multiplier") {
        *s as f32
    } else if let Some(q) = model.scalars.get("query_pre_attn_scalar") {
        (*q as f32).powf(-0.5)
    } else if qk_width > 0 {
        let mscale = match &model.rope_scaling {
            Some(crate::config::RopeScaling::Yarn {
                factor,
                mscale_all_dim: Some(mscale_all_dim),
                ..
            }) if *factor > 1.0 => 0.1 * mscale_all_dim * factor.ln() + 1.0,
            _ => 1.0_f64,
        };
        1.0_f32 / (qk_width as f32).sqrt() * (mscale * mscale) as f32
    } else {
        0.0
    };
    let attn_softcap: f32 = model
        .scalars
        .get("attn_logit_softcapping")
        .copied()
        .unwrap_or(0.0) as f32;
    let sliding_window: i32 = model
        .bounds
        .get("sliding_window")
        .map(|w| *w as i32)
        .unwrap_or(-1);
    let final_logit_softcapping: f32 = model
        .scalars
        .get("final_logit_softcapping")
        .copied()
        .unwrap_or(0.0) as f32;

    // Vision-only bodies (the `#[vision_forward]` crates — qwen2-vl,
    // qwen2.5-vl, qwen3.5-vl, locateanything) carry NO text
    // `head_dim` / `num_attention_heads` / `hidden_size` bounds, so the
    // text-named consts above resolved to 0 (Q_SIZE = 0·0, HIDDEN_SIZE
    // fell back to q_size = 0). That's invisible for towers that read
    // only the `VISION_*` consts — but qwen2.5-vl's dense SwiGLU lowers
    // to `FusedGateUpSiluMul`, whose gate/up gemm K-dim is `W::HIDDEN_SIZE`
    // and inner width `W::INTERMEDIATE_SIZE`; a K=0 gemm zeros the whole
    // MLP. Re-derive the residual-stream consts from the vision bounds so
    // any `W::`-const reader on a vision Weights sees the tower's real
    // width. Vision attention itself reads `VISION_*` and is unchanged;
    // text crates (`num_q_heads > 0`) skip this branch entirely, so no
    // committed text/VL-text decoder shifts.
    let vision_embed_dim = *model.bounds.get("vision_embed_dim").unwrap_or(&0) as usize;
    let is_vision_only = num_q_heads == 0 && vision_num_heads > 0;
    let head_dim = if is_vision_only {
        vision_head_dim
    } else {
        head_dim
    };
    let num_q_heads = if is_vision_only {
        vision_num_heads
    } else {
        num_q_heads
    };
    let q_size = if is_vision_only {
        vision_q_size
    } else {
        q_size
    };

    // HIDDEN_SIZE = residual stream width = config.json `hidden_size`.
    // Distinct from Q_SIZE on GQA arches with head_dim != hidden/num_heads.
    // Vision-only bodies fall back to `vision_embed_dim` (not q_size) so
    // the SwiGLU K-dim above is the tower width even when H·D != embed.
    let hidden_size_for_const: usize = model
        .bounds
        .get("hidden_size")
        .copied()
        .map(|v| v as usize)
        .unwrap_or(if is_vision_only {
            vision_embed_dim
        } else {
            q_size
        });
    // A head's `target_hidden` rows: a DFlash2 drafter's captured layers side by side, else its
    // target's hidden width.
    let target_hidden_width =
        (model.bounds.get("backbone_hidden_size")).map_or(hidden_size_for_const, |&w| w as usize);
    let target_routes_experts = model
        .bounds
        .get("target_num_experts")
        .is_some_and(|&n| n > 0);
    // VOCAB_SIZE: lm_head output dim. Read from the verbatim HF config
    // (`vocab_size` bound). Used by the generic `Instruction::Gemm` arm
    // to identify lm_head and apply the last-token-per-seq narrow
    // before the GEMM. 0 → not set, the runtime falls back to the
    // legacy `n > INTERMEDIATE_SIZE` heuristic.
    let vocab_size_for_const: usize = model
        .bounds
        .get("vocab_size")
        .copied()
        .map(|v| v as usize)
        .unwrap_or(0);
    // Rotary dim for the rope kernel's `ROT_DIM` fn-const. Mirrors
    // the rope-cache builder (codegen.rs ~2758): `partial_rotary_factor
    // * head_dim` for partial-rope arches (Qwen3.5: 0.25*256 = 64), else
    // the full `head_dim`. Without this the impl falls back to the trait
    // default `ROT_DIM = HEAD_DIM`, so the kernel rotates head_dim dims
    // against a rotary_dim-wide cos/sin cache → partial-rope arches break.
    let rot_dim_val: u32 = model
        .scalars
        .get("partial_rotary_factor")
        .copied()
        .filter(|&f| (f - 1.0).abs() > 1e-9)
        .map(|f| (f * head_dim as f64).round() as u32)
        .unwrap_or(head_dim);
    // The global class's geometry, for hybrid sliding/global arches whose classes differ in dims
    // (Gemma4: sliding 256×8kv full-rope vs global 512×1kv proportional-rope-128): its full
    // attention ops' operands; a forward with one class has the same.
    // `global_partial_rotary_factor` sets its rot window below.
    let global_head_dim: u32 = global.map_or(head_dim, |c| c.head_dim);
    let num_global_kv_heads: u32 = global.map_or(num_kv_heads, |c| c.kv_heads / tp);
    let global_rot_dim: u32 = model
        .scalars
        .get("global_partial_rotary_factor")
        .copied()
        .filter(|&f| (f - 1.0).abs() > 1e-9)
        .map(|f| (f * global_head_dim as f64).round() as u32)
        // Fallback must honor the BASE partial factor on uniform
        // models (global_head_dim == head_dim): Qwen3.5's full-
        // attention layers lower through the is_global arm, and the
        // old `global_head_dim` fallback rotated the FULL 256-dim
        // head against the 64-wide partial cos/sin table — rows past
        // the table read zeros and zeroed Q/K for every token beyond
        // ~4 (the "rambling, input-blind thinker" failure). Hybrid
        // arches with distinct global dims and genuinely full global
        // rope (no factor) keep the old fallback.
        .unwrap_or(if global_head_dim == head_dim {
            rot_dim_val
        } else {
            global_head_dim
        });
    // A forward with no sliding-window op attends one class, so its base class is its global one,
    // rotated as that one is.
    let rot_dim_val = match operands.sliding {
        Some(_) => rot_dim_val,
        None => global_rot_dim,
    };
    // A class whose key row is a concat its rope rotates the last part of rotates that part's
    // lanes alone ([`ClassOperands::rot`]).
    let ops_rot = |of: Option<ClassOperands>, otherwise: u32| {
        of.and_then(|c| c.rot)
            .map_or(otherwise, |r| r.width().get())
    };
    let (rot_dim_val, global_rot_dim) =
        (ops_rot(base, rot_dim_val), ops_rot(global, global_rot_dim));
    // GUARD: the rope cos/sin table is
    // rotary_dim wide; a kernel-side rot const that disagrees reads
    // past the table into zeros and silently zeroes Q/K for every
    // token whose row falls outside it (the Qwen3.5 "input-blind
    // rambling thinker" regression). On uniform-geometry models the
    // global lowering arm serves the same heads as the base arm, so
    // the two rot consts MUST agree — enforced at expansion time.
    assert!(
        global_head_dim != head_dim || global_rot_dim == rot_dim_val,
        "model `{}`: GLOBAL_ROT_DIM {} != ROT_DIM {} on uniform geometry          (head_dim {}) — the is_global rope arm would rotate against a          mismatched cos/sin table width",
        model.source_stem,
        global_rot_dim,
        rot_dim_val,
        head_dim,
    );
    // Proportional rope marker — same predicate that routes the
    // rotary cache builder to `new_proportional_from_gpuweights`.
    // Drives the rope kernel's pairing offset (lane i pairs
    // with i + head_dim/2, not i + rot_dim/2).
    let rope_proportional = global_rot_dim != global_head_dim
        && model.scalars.contains_key("global_partial_rotary_factor");
    // GLOBAL_BLOCK_SIZE override — vLLM's hybrid-KV page-size unification
    // (`unify_kv_cache_spec_page_size`, kv_cache_utils.py:944:
    // `new_block_size = block_size * ratio`). When the full (global) and
    // sliding classes have different per-token KV footprints, vLLM scales
    // the SMALLER-page class's block_size UP by `max_page / its_page` so both
    // classes' blocks occupy identical bytes and share one physical tensor.
    // Gemma4: sliding `8·256 = 2048` vs global `2·512 = 1024` per token →
    // global is smaller → GLOBAL_BLOCK_SIZE = BLOCK_SIZE · (2048/1024) = 32.
    // Emitted only when the global class is the smaller page (the gemma4
    // direction); equal pages → no emit (default = BLOCK_SIZE). The reverse
    // direction (sliding smaller) would scale BLOCK_SIZE instead and is not
    // emitted by any current arch — guarded loudly below.
    // The base class's KV page is the paged pool's (`DEFAULT_KV_PAGE`, the runtime's
    // `BLOCK_SIZE`): a page is how the pool slices its cache, and no checkpoint states it. A
    // config's `block_size` is the model's own field: LocateAnything's (`"block_size": 6`) is its
    // SDLM block-diffusion generation window (nvidia/LocateAnything-3B `modeling_qwen2.py:1168`,
    // read only by `mask_sdpa_utils.py`'s attention masks), not a KV page.
    let base_block_size: u32 = scratchy_ir::model_facts::DEFAULT_KV_PAGE.get();
    let sliding_per_token = num_kv_heads * head_dim; // base class == sliding on gemma4
    let global_per_token = num_global_kv_heads * global_head_dim;
    let uniform_page =
        global_per_token == sliding_per_token || num_global_kv_heads == 0 || global_per_token == 0;
    let resolved_global_block_size: u32 = if uniform_page {
        base_block_size
    } else if global_per_token < sliding_per_token {
        // Global is the smaller page → scale its block_size up (gemma4). The two classes' pages
        // then hold the same elements: `Attention::of`'s bound, which the model's `FACTS` states,
        // so a ratio with a remainder (vLLM raises the same) fails the model's build (E0277).
        base_block_size * (sliding_per_token / global_per_token)
    } else {
        // Sliding is the smaller page — vLLM would scale BLOCK_SIZE (sliding)
        // up, leaving GLOBAL_BLOCK_SIZE == BLOCK_SIZE. No current arch hits
        // this; fail loud rather than silently mis-unify.
        panic!(
            "model `{}`: sliding page {} < global page {} — page unification \
             must scale the SLIDING block_size up (not yet wired; no arch needs it)",
            model.source_stem, sliding_per_token, global_per_token,
        );
    };

    // SCALE_DTYPE override — only matters to a target whose kernels read it.
    // mlx-community 4bit convention (probed across cached HF snapshots):

    let kv_codec = kv_codec_for(
        model,
        head_dim,
        global_head_dim,
        kv_layers,
        operands,
        kv_store,
    );

    let num_hidden_layers = model.text.layers.get();

    {
        use scratchy_ir::model_facts as mf;
        use scratchy_state_decoder_gdn::geometry::{
            ConvDim, ConvKernel, Gdn, GdnHeadDim, GdnHeads,
        };
        let positive = |v: u32| (v > 0).then_some(v);
        // A decoder's attention: a forward's when an attention op attends a cache
        // ([`attention_operands`]). A vision tower's (its tower is `vision`) or an
        // every-layer-recurrent forward's attends none.
        let attention = base.is_some().then(|| {
            // A class as its ops state it (`operands`): its values, and its rot window where its
            // key row is a concat whose last part its rope rotates; else a head's own values and
            // its leading `rot_dim` lanes.
            let class = |of: Option<ClassOperands>,
                         kv_heads: u32,
                         head_dim: u32,
                         rot_dim: u32,
                         page: u32| {
                let geometry = mf::HeadGeometry::new(
                    mf::QueryHeads::new(num_q_heads),
                    mf::KvHeads::new(kv_heads),
                    mf::HeadDim::new(head_dim),
                    mf::RotDim::new(rot_dim),
                    mf::BlockSize::new(page),
                )
                .with_values(of.map_or(mf::Values::Own(mf::ValueDim::new(head_dim)), |c| c.values));
                match of.and_then(|c| c.rot) {
                    Some(rot) => geometry.with_rot(rot),
                    None => geometry,
                }
            };
            let (base_class, global_class) = (
                class(base, num_kv_heads, head_dim, rot_dim_val, base_block_size),
                class(
                    global,
                    num_global_kv_heads,
                    global_head_dim,
                    global_rot_dim,
                    resolved_global_block_size,
                ),
            );
            mf::Attention::new(
                base_class,
                global_class,
                mf::AttnScale::new(attn_scale),
                (attn_softcap != 0.0).then(|| mf::SoftCap::new(attn_softcap)),
                (u32::try_from(sliding_window).ok())
                    .and_then(positive)
                    .map(mf::AttnWindow::new),
                // How a roped model's lanes pair ([`fuf_rope`]); a model without rope states none.
                rope.map(|pairs| {
                    mf::Rope::new(
                        // Its rope ops' pairing: adjacent lanes, else the halves (across the head
                        // for a proportional rope).
                        match (pairs, rope_proportional) {
                            (LanePairs::Adjacent, _) => mf::RopePairing::Interleaved,
                            (LanePairs::Halves, true) => mf::RopePairing::Proportional,
                            (LanePairs::Halves, false) => mf::RopePairing::Standard,
                        },
                        model.mrope_section.map(mf::MropeSection::new),
                    )
                }),
            )
        });
        let vision = positive(vision_num_heads).map(|heads| {
            mf::Vision::new(
                mf::QueryHeads::new(heads),
                mf::HeadDim::new(vision_head_dim),
                mf::InFeatures::new(vision_in_features),
                match vision_rope_interleaved {
                    true => mf::VisionRopePairing::Interleaved,
                    false => mf::VisionRopePairing::RotateHalf,
                },
                mf::AttnScale::new(vision_attn_scale),
                positive(vision_patch_grid_side).map(mf::PatchGridSide::new),
                positive(vision_pool_kernel).map(mf::PoolKernel::new),
            )
        });
        let gdn = RecurrentDims::of(model).map(|d| {
            Gdn::new(
                GdnHeads::new(d.num_k_heads),
                GdnHeads::new(d.num_v_heads),
                GdnHeadDim::new(d.head_k_dim),
                GdnHeadDim::new(d.head_v_dim),
                ConvKernel::new(d.conv_kernel),
                ConvDim::new(d.conv_dim as usize),
            )
        });
        let drafter = positive(draft_selector_rank).map(|rank| {
            mf::Drafter::new(
                mf::ConvGroup::new(draft_conv_group),
                mf::SelectorRank::new(rank),
                mf::TokenId::new(draft_mask_token),
            )
        });
        let target = target.map(|width| {
            let (hidden, routing) = (
                mf::HiddenSize::new(target_hidden_width),
                match target_routes_experts {
                    true => mf::TargetRouting::Experts,
                    false => mf::TargetRouting::Dense,
                },
            );
            match width {
                mf::TargetWidth::Own => mf::Target::new(hidden, routing),
                mf::TargetWidth::Lent => mf::Target::lent(hidden, routing),
            }
        });
        // The layers holding KV, when a proper subset: leaked once, in this build-script process,
        // so the bake's facts hold the same `'static` table the emitted const states.
        let kv_layers = (kv_layers.proper_subset(num_hidden_layers))
            .map(|layers| mf::KvLayers::new(Vec::leak(layers.to_vec())));
        mf::ModelFacts::new(mf::FactsParts {
            act_dtype: ACT_DTYPE,
            scale_dtype: scale_dtype(model),
            hidden: mf::HiddenSize::new(hidden_size_for_const),
            intermediate: (intermediate_size > 0)
                .then(|| mf::IntermediateSize::new(intermediate_size)),
            vocab: (vocab_size_for_const > 0).then(|| mf::VocabSize::new(vocab_size_for_const)),
            eps: mf::RmsNormEps::new(rms_norm_eps(model)),
            norm_offset: mf::NormWeightOffset::new(norm_weight_runtime_offset(model)),
            final_softcap: (final_logit_softcapping != 0.0)
                .then(|| mf::SoftCap::new(final_logit_softcapping)),
            kv_codec,
            kv_layers,
            attention,
            vision,
            gdn,
            drafter,
            spec_drafts: positive(spec_drafts).map(mf::NumDrafts::new),
            capture_slots: positive(draft_capture_slots).map(mf::CaptureSlots::new),
            target,
        })
    }
}

/// A canonical's `CanonicalParams` impl: its `facts` serialized as `FACTS`.
fn emit_canonical_params_impl(facts: scratchy_ir::model_facts::ModelFacts) -> TokenStream {
    let facts_tokens = model_facts_tokens(facts);
    quote! {
        // `CanonicalParams` is backend-agnostic — the trait, its
        // associated `const`s, and every callsite (`<W as
        // CanonicalParams>::HEAD_DIM`) live in `scratchy-forward-compiler` with
        // no backend gating. So this impl applies under every
        // backend feature.
        impl ::scratchy_forward_compiler::CanonicalParams for Weights {
            const FACTS: ::scratchy_forward_compiler::model_facts::ModelFacts = #facts_tokens;
        }
    }
}

/// The one-slot-per-sequence recurrent-state geometry of a hybrid arch's
/// recurrent mixer, in the GDN state pool's terms — read from the config
/// once for both the `W::GDN_*` consts and the `GdnRuntimeConfig`.
///
/// A Mamba-2 mixer fills the same pool: its conv ring spans `xBC`
/// (`mamba_conv_dim`), its groups are the key heads (`n_groups`), its heads
/// the value heads (`mamba_num_heads`), each holding a `[head_dim, state]`
/// state matrix — `head_v_dim = mamba_head_dim`, `head_k_dim =
/// ssm_state_size`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RecurrentDims {
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub head_k_dim: u32,
    pub head_v_dim: u32,
    pub conv_kernel: u32,
    pub conv_dim: u32,
}

impl RecurrentDims {
    /// `None` for an arch with no recurrent mixer.
    pub(crate) fn of(model: &ModelParams) -> Option<Self> {
        let get = |k: &str| model.bounds.get(k).map(|&v| v as u32);
        let gdn = || {
            Some(Self {
                num_k_heads: get("linear_num_key_heads")?,
                num_v_heads: get("linear_num_value_heads")?,
                head_k_dim: get("linear_key_head_dim")?,
                head_v_dim: get("linear_value_head_dim")?,
                conv_kernel: get("linear_conv_kernel_dim")?,
                conv_dim: get("gdn_conv_dim")?,
            })
        };
        let mamba = || {
            Some(Self {
                num_k_heads: get("n_groups")?,
                num_v_heads: get("mamba_num_heads")?,
                head_k_dim: get("ssm_state_size")?,
                head_v_dim: get("mamba_head_dim")?,
                conv_kernel: get("conv_kernel")?,
                conv_dim: get("mamba_conv_dim")?,
            })
        };
        gdn().or_else(mamba)
    }
}

/// Emit a per-variant arm body — the `GdnRuntimeConfig` literal for one
/// specialization. Returns `None` if the variant has no recurrent mixer
/// (`OpKind::GatedDeltaNet` / `OpKind::Mamba2`) — caller emits a `None` arm.
pub fn emit_recurrent_state_arm_body(
    fuf: &Fuf,
    model: &ModelParams,
) -> Option<proc_macro2::TokenStream> {
    let num_hidden_layers = model.text.layers.get();
    let mut linear = vec![false; num_hidden_layers];
    let mut is_hybrid = false;
    for node in &fuf.nodes {
        if !matches!(node.op, OpKind::GatedDeltaNet | OpKind::Mamba2) {
            continue;
        }
        is_hybrid = true;
        for inp in &node.inputs {
            if let FufInput::Weight { index: Some(l), .. } = inp {
                let l = l.0 as usize;
                if l < num_hidden_layers {
                    linear[l] = true;
                }
            }
        }
    }
    if !is_hybrid {
        return None;
    }
    let RecurrentDims {
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_kernel,
        conv_dim,
    } = RecurrentDims::of(model).unwrap_or_else(|| {
        panic!(
            "model `{}` runs a recurrent mixer but its config declares no GDN \
             (`linear_*`) or Mamba-2 (`mamba_*`, `n_groups`, `ssm_state_size`, \
             `conv_kernel`) state geometry",
            model.source_stem
        )
    });
    let spec_drafts = u8::try_from(*model.bounds.get("spec_drafts").unwrap_or(&0))
        .expect("spec_drafts: a slot's checkpoints count in a u8");
    let bits = linear.iter().copied();
    Some(quote! {
        ::core::option::Option::Some(
            ::scratchy_state_decoder_gdn::layout::GdnRuntimeConfig {
                conv_dim: #conv_dim,
                conv_kernel: #conv_kernel,
                num_k_heads: #num_k_heads,
                num_v_heads: #num_v_heads,
                head_k_dim: #head_k_dim,
                head_v_dim: #head_v_dim,
                linear_layers: ::std::vec![ #(#bits),* ],
                spec_drafts: #spec_drafts,
            },
        )
    })
}

/// Emit the body for the per-arch `ScratchyWeights::kv_layer_geometry` override: every layer's
/// KV geometry for an arch with sliding-window layers, whatever its two classes' dims — a sliding
/// layer at the base class's KV heads and head dim and the model's `sliding_window`, a full layer
/// at the global class's (`global_head_dim`, `num_global_key_value_heads`; the base where the
/// config states none) — or for a forward whose class stores a V narrower than its keys (none,
/// where its values are its key rows' leading lanes). `None` (trait default: one uniform pool) for
/// an arch with neither.
///
/// The per-layer class mask is read straight off the unrolled FUF: every sliding tile
/// ([`OpKind::slides`]) carries its layer as the KvCache extern index, so the mask is exactly the
/// per-layer dispatch the `#[forward]` `if` resolved at unroll time (IR-driven, not re-derived).
pub fn emit_kv_layer_geometry_arm_body(
    fuf: &Fuf,
    model: &ModelParams,
) -> Option<proc_macro2::TokenStream> {
    let num_hidden_layers = model.text.layers.get();
    let mut sliding = vec![false; num_hidden_layers];
    let mut has_sliding = false;
    for node in &fuf.nodes {
        if !node.op.slides() {
            continue;
        }
        has_sliding = true;
        for l in kv_cache_layers_of(node) {
            if l < num_hidden_layers {
                sliding[l] = true;
            }
        }
    }
    // Each class's KV heads, key lanes and V-store lanes, as its attention ops state them: a class
    // whose values are its key rows' leading lanes stores no V ([`Values::store_lanes`]).
    let operands = attention_operands(fuf, model);
    let row = |of: Option<ClassOperands>| {
        of.map(|c| {
            (
                c.kv_heads as usize,
                c.head_dim as usize,
                c.values.store_lanes().map(|v| v.get() as usize),
            )
        })
    };
    // One uniform pool (the trait default) serves a forward of one class whose V store is as wide
    // as its keys.
    let uniform = |c: Option<(usize, usize, Option<usize>)>| c.is_none_or(|(_, k, v)| v == Some(k));
    if !has_sliding && uniform(row(operands.base())) && uniform(row(operands.global())) {
        return None;
    }
    let (base, global) = (row(operands.base()), row(operands.global()));
    let window = || {
        (model.bounds.get("sliding_window").copied()).unwrap_or_else(|| {
            panic!(
                "{}: sliding-attention tiles, but its config states no `sliding_window`",
                model.source_stem
            )
        }) as usize
    };
    let layers = sliding.iter().map(|&is_sliding| {
        // Where a class's values sit (`LayerKvGeometry::values`): a V store as wide as its keys,
        // one of their own width, or none (its key rows hold them).
        let per_head = |class: Option<(usize, usize, Option<usize>)>| {
            let (kv_heads, k, v) = class.unwrap_or_else(|| {
                panic!(
                    "{}: a layer of a class its forward runs no attention op of",
                    model.source_stem
                )
            });
            let v = match v {
                Some(v) if v == k => quote! { ::scratchy_forward_compiler::LayerValues::KeyWide },
                Some(v) => quote! { ::scratchy_forward_compiler::LayerValues::Wide(#v) },
                None => quote! { ::scratchy_forward_compiler::LayerValues::InKeyRow },
            };
            (kv_heads, k, v)
        };
        let (kv_heads, head_size, values) = match is_sliding {
            true => per_head(base),
            false => per_head(global),
        };
        let sliding_window = match is_sliding {
            true => {
                let window = window();
                quote! { ::core::option::Option::Some(#window) }
            }
            false => quote! { ::core::option::Option::None },
        };
        quote! {
            ::scratchy_forward_compiler::LayerKvGeometry {
                is_sliding: #is_sliding,
                num_kv_heads: #kv_heads,
                head_size: #head_size,
                values: #values,
                sliding_window: #sliding_window,
            }
        }
    });
    Some(quote! {
        ::core::option::Option::Some(::std::vec![ #(#layers),* ])
    })
}

/// The layers whose paged cache node `node` names (`kv_cache[layer]`).
fn kv_cache_layers_of(node: &crate::fuf::FufNode) -> impl Iterator<Item = usize> + '_ {
    node.inputs.iter().filter_map(|i| match i {
        FufInput::Extern {
            kind: crate::classified::ExternKind::KvCache,
            index: Some(l),
        } => Some(l.0 as usize),
        _ => None,
    })
}

/// One attention class's widths, whole-model (no tensor-parallel share), as its attention ops'
/// operands state them: q `[T, Hd · H]`, k `[T, Hd · Kv]` and v `[T, Vd · Kv]` (the typed
/// signatures' law, `typed_shapes::ops::attention`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClassOperands {
    /// A head's key lanes, `Hd`.
    pub head_dim: u32,
    /// The kv heads, `Kv`.
    pub kv_heads: u32,
    /// A head's values: `Vd` lanes of a store of their own, or the leading `Vd` lanes of each key
    /// row where v is the leading part of the concat k is ([`key_parts`]).
    pub values: scratchy_ir::model_facts::Values,
    /// The key row's rotated lanes where k is a concat whose last part its rope op rotates: that
    /// part's lanes ([`key_parts`]). `None`: the class's rot window is its head's leading lanes.
    pub rot: Option<scratchy_ir::model_facts::RotWindow>,
}

/// A forward's attention classes ([`ClassOperands`]): its sliding-window ops' and its full ops'.
/// The one derivation of a class's widths: the facts' classes ([`fill_canonical_params`]), the
/// per-layer KV geometry ([`emit_kv_layer_geometry_arm_body`]) and the pool's KV row read it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AttentionOperands {
    pub sliding: Option<ClassOperands>,
    pub full: Option<ClassOperands>,
}

impl AttentionOperands {
    /// The base class: the sliding one where the forward has one, else its full one.
    pub fn base(self) -> Option<ClassOperands> {
        self.sliding.or(self.full)
    }
    /// The global class: the full one where the forward has one, else its sliding one.
    pub fn global(self) -> Option<ClassOperands> {
        self.full.or(self.sliding)
    }
}

/// How an attending op's operands state its class ([`attention_operands`]).
enum Attends {
    /// Its own q, k and v.
    OwnKv,
    /// One packed q|k|v row, `[T, Hd · H + Hd · Kv · 2]`.
    PackedQkv,
    /// A query over a cache another forward wrote: the cache's kv heads are no operand's, so the
    /// config states them.
    QueryOnly,
}

/// How `op` attends, and whether in the sliding class; `None` for an op that attends no paged
/// class (a vision tower's varlen attention).
fn attends(op: OpKind) -> Option<(Attends, bool)> {
    Some(match op {
        OpKind::Attention | OpKind::SinkAttention => (Attends::OwnKv, false),
        OpKind::SlidingAttention | OpKind::SinkSlidingAttention => (Attends::OwnKv, true),
        OpKind::DraftAttention => (Attends::PackedQkv, false),
        OpKind::SharedAttention => (Attends::QueryOnly, false),
        OpKind::SharedSlidingAttention => (Attends::QueryOnly, true),
        _ => return None,
    })
}

/// How an attention's key row is built, read off the dataflow ([`key_parts`]).
struct KeyParts {
    /// v is the leading part of the concat k is: the values are each key row's leading lanes.
    values_lead: bool,
    /// k is a concat `(lead, tail)` a rope op rotated: the rotated lanes are the tail's.
    roped_tail: Option<((TileId, u8), (TileId, u8))>,
}

/// Where an attention `node`'s k and v come from: each traced back through the KV writers that
/// pass their operands through (output `s` of a `rope_append` or `kv_append` is its input `s`),
/// k to the concat that builds it, if one does.
fn key_parts(fuf: &Fuf, node: &crate::fuf::FufNode) -> KeyParts {
    let tile = |input: &FufInput| match input {
        FufInput::Tile { id, slot } => Some((*id, *slot)),
        _ => None,
    };
    let writes_kv = |op| {
        matches!(
            op,
            OpKind::RopeAppend | OpKind::RopeAppendInterleaved | OpKind::KvAppend
        )
    };
    // A tile's source past the KV writers, and whether a rope op rotated it on the way.
    let source = |mut t: (TileId, u8)| {
        let mut roped = false;
        loop {
            let n = fuf.get(t.0);
            if !writes_kv(n.op) {
                return (t, roped);
            }
            roped |= n.op != OpKind::KvAppend;
            match n.inputs.get(t.1 as usize).and_then(tile) {
                Some(up) => t = up,
                None => return (t, roped),
            }
        }
    };
    let (Some(k), Some(v)) = (
        node.inputs.get(1).and_then(tile),
        node.inputs.get(2).and_then(tile),
    ) else {
        return KeyParts {
            values_lead: false,
            roped_tail: None,
        };
    };
    let ((k, roped), (v, _)) = (source(k), source(v));
    let concat = fuf.get(k.0);
    let parts = (concat.op == OpKind::Concat).then(|| {
        (
            concat.inputs.first().and_then(tile),
            concat.inputs.get(1).and_then(tile),
        )
    });
    match parts {
        Some((Some(lead), Some(tail))) => KeyParts {
            values_lead: source(lead).0 == v,
            roped_tail: roped.then_some((lead, tail)),
        },
        _ => KeyParts {
            values_lead: false,
            roped_tail: None,
        },
    }
}

/// The forward's attention classes, each read off its attention ops' operands: q's leading factor
/// is the head's key lanes (`canonical_mul` puts a head width first), k over it the kv heads, v
/// over those the value lanes. Every op of one class states the same widths.
pub(crate) fn attention_operands(fuf: &Fuf, model: &ModelParams) -> AttentionOperands {
    use scratchy_ir::model_facts as mf;
    let eval = |d: &crate::shape::Dim| {
        u32::try_from(
            crate::shape::eval_closed_dim(d, &model.bounds).unwrap_or_else(|| {
                panic!(
                    "{}: an attention operand's width `{d:?}` names a bound its config lacks",
                    model.source_stem
                )
            }),
        )
        .expect("an attention width fits u32")
    };
    // The width (the last dim) of a node's operand `i`.
    let width = |n: &crate::fuf::FufNode, i: usize| match &n.inputs[i] {
        FufInput::Tile { id, slot } => (fuf.get(*id).outputs[*slot as usize].last().cloned())
            .unwrap_or_else(|| panic!("{}: an attention operand has no width", model.source_stem)),
        other => panic!(
            "{}: an attention's operand {i} is {other:?}, not a tile",
            model.source_stem
        ),
    };
    let leading = |d: &crate::shape::Dim| match d {
        crate::shape::Dim::Mul(factors) => factors[0].clone(),
        other => other.clone(),
    };
    let mut classes = AttentionOperands::default();
    for node in &fuf.nodes {
        let Some((form, sliding)) = attends(node.op) else {
            continue;
        };
        let operands = match form {
            Attends::OwnKv => {
                let head_dim = eval(&leading(&width(node, 0)));
                let kv_heads = eval(&width(node, 1)) / head_dim;
                let value_dim = mf::ValueDim::new(eval(&width(node, 2)) / kv_heads);
                let parts = key_parts(fuf, node);
                let part_width = |t: (TileId, u8)| {
                    eval(
                        fuf.get(t.0).outputs[t.1 as usize]
                            .last()
                            .unwrap_or_else(|| {
                                panic!("{}: a key part has no width", model.source_stem)
                            }),
                    )
                };
                ClassOperands {
                    head_dim,
                    kv_heads,
                    values: match parts.values_lead {
                        true => mf::Values::KeyLeading(value_dim),
                        false => mf::Values::Own(value_dim),
                    },
                    rot: parts.roped_tail.map(|(lead, tail)| {
                        mf::RotWindow::new(
                            mf::RotStart::new(part_width(lead)),
                            mf::RotDim::new(part_width(tail)),
                        )
                    }),
                }
            }
            Attends::PackedQkv => {
                let crate::shape::Dim::Add(terms) = width(node, 0) else {
                    panic!("{}: a packed q|k|v row is a sum", model.source_stem)
                };
                let head_dim = eval(&leading(&terms[0]));
                ClassOperands {
                    head_dim,
                    kv_heads: eval(&terms[1]) / (2 * head_dim),
                    values: mf::Values::Own(mf::ValueDim::new(head_dim)),
                    rot: None,
                }
            }
            Attends::QueryOnly => {
                let head_dim = eval(&leading(&width(node, 0)));
                let heads = |key: &str| model.bounds.get(key).map(|&v| v as u32);
                let kv_heads = match sliding {
                    true => heads("num_key_value_heads"),
                    false => heads("num_global_key_value_heads").or(heads("num_key_value_heads")),
                }
                .unwrap_or_else(|| {
                    panic!(
                        "{}: a query over another forward's cache, and its config states no kv heads",
                        model.source_stem
                    )
                });
                ClassOperands {
                    head_dim,
                    kv_heads,
                    values: mf::Values::Own(mf::ValueDim::new(head_dim)),
                    rot: None,
                }
            }
        };
        let class = match sliding {
            true => &mut classes.sliding,
            false => &mut classes.full,
        };
        match class {
            None => *class = Some(operands),
            Some(seen) => assert_eq!(
                *seen, operands,
                "{}: two attention ops of one class state different widths",
                model.source_stem
            ),
        }
    }
    classes
}

/// The lanes a DFlash2 drafter's block draft runs in a step, each its own `spec_verify_rows` block:
/// Splash's SPLASH_MAXIMUM_BATCH_WIDTH. Its buckets through `lanes × spec_verify_rows` rows play the
/// block draft. The engine's lane cap (`scratchy_serving_engine::spec_decode::BLOCK_LANES`) is
/// asserted equal where both are in scope (`scratchy_forward_compiler::DFLASH2_BLOCK_LANES`).
pub const DFLASH2_BLOCK_LANES: u64 = scratchy_forward_compiler::DFLASH2_BLOCK_LANES as u64;

#[allow(clippy::too_many_arguments)]
pub fn emit_model(
    program: &Program,
    model: &ModelParams,
    fuf: &Fuf,
    workloads: &WorkloadPoints,
    manifest: &crate::weights_manifest::WeightsManifest,
    // The arch's traced shapes, which a target's lowering resolves weight shapes by.
    inferred: &crate::shape::Inferred,
    canonical_override: Option<&Ident>,
    tp_world_size: u8,
    emit_fingerprint: bool,
    // The canonical's packed rows, for a shim whose own accessor set
    // yields none (a shim lowers no tape, so it has no accessors) — its
    // delegated load reads the canonical's widths, so its fingerprint
    // gate must too. `None` for canonicals themselves.
    canonical_packed_rows: Option<&[PackedRow]>,
    // The build's own output directory for a `superdsc-dump` build (`compile_carrier`'s caller passes
    // it); `None` writes no dump.
    dump_dir: Option<&std::path::Path>,
    // The target this build compiles for: what it bakes per model is its own.
    emitter: &dyn crate::target::TargetEmitter,
) -> (TokenStream, Vec<PackedRow>) {
    // Vision encoders have no terminal `gemm(<tile>, lm_head)`; the
    // entire FUF is the backbone. The `BackboneLayout::Encoder` arm
    // (which already covers text-side encoders like ModernBERT)
    // handles this naturally because `backbone_layout` reports
    // Encoder when the terminal isn't `gemm(_, lm_head)`. No
    // separate vision flag needed.

    if let Some(canonical) = canonical_override {
        return emit_shim_model(
            program,
            fuf,
            model,
            manifest,
            canonical,
            emit_fingerprint,
            canonical_packed_rows,
            emitter,
        );
    }
    // The struct emitter. A target may call it more than once — with no accessors, then with its
    // tape's once it has lowered one. Returns the emitted tokens alongside the packed rows its
    // fingerprint gate carries.
    let emit_struct = |tape_accs: Option<&[WeightAccessor]>, dims: &ModelDims| {
        emit_weights_struct(
            program,
            fuf,
            tape_accs,
            dims,
            model,
            manifest,
            WeightsEmitMode::Canonical,
            emit_fingerprint,
            None,
            emitter,
        )
    };
    // The fields' typed handles, from the tape's accessor set: the struct holds them, and a
    // target's resolver reaches each through its source slot.
    // Its `__dims` declares every bound its tile outputs name too: the arena's extents' markers.
    let model_dims = |accs: Option<&[WeightAccessor]>| {
        let mut dims = accs.map_or_else(ModelDims::default, |accs| {
            // Each field's codes as its load plan keeps them: the very plan its load is emitted
            // from.
            let codes = |a: &WeightAccessor| {
                let plan = plan_field_load(a, program, fuf, model, manifest);
                packed_codes_of(&plan)
            };
            // The bundles its ops read whole, as the bundle loaders' dims derive them.
            let config = crate::bundles::BundleConfig {
                bounds: &model.bounds,
                activation: &model.expert_activation,
            };
            let bundles = crate::bundles::derive(program, &config)
                .unwrap_or_else(|e| panic!("`{}`: its bundles: {e}", model.source_stem));
            let groups = group_accessors_by_base(accs);
            let mut dims = ModelDims::of(&groups, program, inferred, &codes, &bundles)
                .unwrap_or_else(|e| {
                    panic!("[weights] {}: its weights' types: {e}", model.source_stem)
                });
            // Each field family's structs, from the very plans its load is emitted from.
            for a in accs {
                let plan = plan_field_load(a, program, fuf, model, manifest);
                if let FieldLoad::Stored(load) = &plan
                    && let crate::stored::StoredSource::Tied(table) = &load.source
                {
                    (dims.tied).insert(accessor_base_layer(a).0, table.to_string());
                }
                if let Some(held) = layer_holding(&plan) {
                    dims.hold(accessor_base_layer(a).0, held);
                }
            }
            dims
        });
        dims.declare_tile_bounds(fuf, model);
        dims
    };
    // ⭐ THE MODEL'S FACTS (#1083), computed ONCE here and handed to the target, whose every
    // consumer reads them: its weight struct, its lowering and the per-canonical
    // `CanonicalParams` impl. Every fact is a field of this one value; nothing downstream
    // re-reads a config or a bound for a fact it states.
    let model_facts = fill_canonical_params(
        model,
        tp_world_size,
        fuf,
        fuf_reads_target_hidden(fuf).then(|| target_width(program, inferred)),
        emitter.kv_store(),
    );
    let canonical_params_impl = emit_canonical_params_impl(model_facts);
    let crate::target::ModelEmission { weights, items } = emitter.model(&crate::target::ModelCx {
        program,
        model,
        facts: &model_facts,
        fuf,
        workloads,
        inferred,
        tp_world_size,
        dump_dir,
        struct_with: &emit_struct,
        dims_of: &model_dims,
    });
    let (weights, weights_packed_rows) = weights;
    // Every target's canonical states its `FACTS`: the dispatch reads them for every variant.
    let tokens = quote! {
        #weights

        #canonical_params_impl

        #items
    };
    (tokens, weights_packed_rows)
}

/// Unused — consumers used to reach this by name from tests.
/// Retained as a no-op type anchor while the trait-based shim is
/// being deleted from downstream call sites.
#[allow(dead_code)]
fn _unused(_: OpKind) {}

/// Emit a shim variant module: one whose forward-fn bodies are
/// byte-identical to a canonical sibling's. Instead of re-emitting
/// the bodies (which rustc would LLVM-optimize independently per
/// variant, compounding release-build time multiplicatively), we:
///
/// - `pub type Weights = super::<canonical>::Weights;` — share the
///   same struct layout; variants in the same equivalence class
///   end up wrapping the same concrete type at the arch-dispatcher
///   level, which is fine for `enum Outer { V1(T), V2(T) }`.
/// - `pub fn fingerprint_matches` — VARIANT-specific. The
///   tensor-suffix gate (e.g. dense `.weight` vs FP8 `.weight_scale`)
///   differs per variant, so each ships its own sniff. The packed-width gate
///   inherits the CANONICAL's rows when the shim's own accessor set
///   yields none (a shim lowers no tape, so it is empty) — the
///   shim's `load` delegates to the canonical's body, so the
///   canonical's widths are what a selected shim actually reads.
/// - `pub fn load` — delegates to the canonical's, which constructs
///   the same `Weights` struct at the end (same accessor shapes across the
///   equivalence class).
/// - `pub use super::<canonical>::{forward, forward_backbone,
///   forward_m_<N>, forward_backbone_m_<N>, ...};` — no fn-body
///   re-emit. rustc doesn't re-monomorphize `pub use` paths, so
///   the canonical's release-optimized forward is called directly
///   through this module without additional LLVM work.
#[allow(clippy::too_many_arguments)]
fn emit_shim_model(
    program: &Program,
    fuf: &Fuf,
    model: &ModelParams,
    manifest: &crate::weights_manifest::WeightsManifest,
    canonical: &Ident,
    emit_fingerprint: bool,
    // The canonical's packed rows — the fallback for this shim's
    // fingerprint gate when its own accessor set yields none.
    canonical_packed_rows: Option<&[PackedRow]>,
    emitter: &dyn crate::target::TargetEmitter,
) -> (TokenStream, Vec<PackedRow>) {
    let (weights, shim_packed_rows) = emit_weights_struct(
        program,
        fuf,
        None,
        &ModelDims::default(),
        model,
        manifest,
        WeightsEmitMode::Shim { canonical },
        emit_fingerprint,
        canonical_packed_rows,
        emitter,
    );

    // The shim's forward is its canonical's: the target re-exports whatever of the canonical's
    // emission its loaded-model surface names — variant-specific differences (quant format,
    // fingerprint) are load-time only.
    let target_shim_items = emitter.shim_items(canonical);
    let tokens = quote! {
        #weights

        // What the target re-exports from the canonical a shim shares its solve with.
        #target_shim_items
    };
    (tokens, shim_packed_rows)
}

/// No bundle loader is sized off the config: `plan_field_load` (and [`bundle_load`], which it
/// calls) reads none of the config keys a bundle's dims could come from, so every dim it emits is
/// its derived bundle's roles evaluated under the model's bounds.
#[cfg(test)]
#[test]
fn no_bundle_loader_reads_a_dim_from_the_config() {
    let src = include_str!("codegen.rs");
    let body = |name: &str| -> &str {
        let start = src
            .find(&format!("\nfn {name}("))
            .unwrap_or_else(|| panic!("fn {name}"));
        let end = src[start + 1..]
            .find("\n}\n")
            .map_or(src.len(), |e| start + 1 + e);
        &src[start..end]
    };
    let keys = [
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "n_shared_experts",
        "moe_intermediate_size",
        "intermediate_size",
        "shared_expert_intermediate_size",
        "hidden_size",
    ];
    for name in ["plan_field_load", "bundle_load"] {
        let text = body(name);
        for key in keys {
            let read = format!("get(\"{key}\")");
            assert!(
                !text.contains(&read),
                "`{name}` reads `{key}` off the config"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_vocab::WeightAccessor;
    use quote::format_ident;
    use scratchy_ir::model_facts::raw;

    /// Helper: build a minimal `ModelParams` from raw bound values
    /// for canonical-params shard tests. Only the fields
    /// `emit_canonical_params_impl` actually reads are populated;
    /// everything else gets a sensible default.
    fn shard_test_model(
        num_attention_heads: u64,
        num_key_value_heads: u64,
        head_dim: u64,
        intermediate_size: u64,
    ) -> crate::config::ModelParams {
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let mut bounds: BTreeMap<String, u64> = BTreeMap::new();
        bounds.insert("num_attention_heads".into(), num_attention_heads);
        bounds.insert("num_key_value_heads".into(), num_key_value_heads);
        bounds.insert("head_dim".into(), head_dim);
        bounds.insert("intermediate_size".into(), intermediate_size);
        bounds.insert("num_hidden_layers".into(), 1);
        let scalars = BTreeMap::from([("rope_theta".to_string(), 10_000.0)]);
        let text = crate::config::TextGeometry::of(&bounds, &scalars, &PathBuf::new())
            .expect("the shard test model states its geometry");
        crate::config::ModelParams {
            name: "shard_test".into(),
            source_stem: "shard-test".into(),
            source_path: PathBuf::new(),
            bounds,
            scalars,
            layer_sets: Default::default(),
            quantization: None,
            lender_quantization: None,
            tie_word_embeddings: false,
            architectures: Vec::new(),
            drafts_for: Vec::new(),
            drafter_repo_infix: None,
            checkpoint_prefix: None,
            head_layers_path: None,
            published: None,
            extra_tracked_paths: Vec::new(),
            rope_scaling: None,
            rope_scaling_hash: None,
            mrope_section: None,
            arch: Default::default(),
            expert_activation: crate::config::ExpertActivation::Silu,
            derived: BTreeMap::new(),
            text,
        }
    }

    /// A uniform decoder's KV layers: all of them.
    /// The shard test model's forward: a llama decoder at its numbers.
    fn shard_test_fuf(m: &ModelParams) -> Fuf {
        crate::fixtures::fuf_of_ast("llama", m, &crate::fixtures::dsl_of("llama")).1
    }

    /// ⭐ THE SCALE LAW, over EVERY checked-in config: the fill's `Attention::scale()`
    /// states main's `attention_scale_for` value BIT FOR BIT, and a DeepSeek-family config's
    /// (a query head of un-rotated and rotated parts) states main's `mla_attn_scale`. The oracles below are frozen copies of those deleted
    /// fns (the first verified identical to 64fd901475's), and the
    /// value under test is the REAL fill — `fill_canonical_params` →
    /// `attention().scale()` — over every `configs/<arch>/<stem>.json` the tree checks
    /// in, walked from the tree (never a hand list, never a named model). The loop
    /// also proves the fill's `head_dim > 0 … else 0.0` arm never fires for an
    /// attention model: the oracle has no 0.0 arm, so a config where it did would
    /// fail the bit comparison here.
    #[test]
    fn the_fill_states_the_frozen_scale_bit_for_bit_over_every_config() {
        // FROZEN: main's `weight_vocab::attention_scale_for`, transcribed expression
        // for expression. Priority, by the config key itself: `attention_multiplier`
        // (a direct override) → `query_pre_attn_scalar.powf(-0.5)` → `1/sqrt(head_dim)`.
        fn frozen_attention_scale_for(model: &ModelParams) -> f32 {
            if let Some(s) = model.scalars.get("attention_multiplier") {
                return *s as f32;
            }
            match model.scalars.get("query_pre_attn_scalar") {
                Some(q) => (*q as f32).powf(-0.5),
                None => {
                    let head_dim_f = *model
                        .bounds
                        .get("head_dim")
                        .expect("attention scale: head_dim missing from model config")
                        as f32;
                    1.0 / head_dim_f.sqrt()
                }
            }
        }
        // FROZEN: main's `codegen::mla_attn_scale`, the scale a DeepSeek-family attention
        // carried: `1/sqrt(qk_nope_head_dim + qk_rope_head_dim)`, YaRN's `mscale_all_dim`
        // correction squared in when its factor scales.
        fn frozen_mla_attn_scale(model: &ModelParams) -> f32 {
            let bound = |k: &str| *model.bounds.get(k).unwrap_or(&0) as usize;
            let qk_head_dim = bound("qk_nope_head_dim") + bound("qk_rope_head_dim");
            let base = 1.0_f32 / (qk_head_dim as f32).sqrt();
            match &model.rope_scaling {
                Some(crate::config::RopeScaling::Yarn {
                    factor,
                    mscale_all_dim: Some(mscale_all_dim),
                    ..
                }) => {
                    let mm = if *factor <= 1.0 {
                        1.0_f64
                    } else {
                        0.1 * mscale_all_dim * factor.ln() + 1.0
                    };
                    base * (mm * mm) as f32
                }
                _ => base,
            }
        }
        // Every checked-in stem config: walk the arch configs dir, keeping model
        // stems and dropping the dir's own metadata (arch spec, quantization and
        // weights manifests, drift fragments). `load_file_declared` is the loader
        // the build's walk uses for one stem — arch spec and overrides applied, so
        // what loads here is what a build compiles.
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("read the arch configs dir") {
                let path = entry.expect("config entry").path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "json")
                    && !matches!(
                        path.file_name().and_then(|n| n.to_str()),
                        Some("arch.json") | Some("quantizations.json") | Some("weights.json")
                    )
                    && !path.to_string_lossy().ends_with(".overrides.json")
                {
                    out.push(path);
                }
            }
        }
        let root =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/arch/configs");
        let mut paths = Vec::new();
        walk(&root, &mut paths);
        paths.sort();
        let mut stated = 0usize;
        for path in &paths {
            // Load-or-refuse: a config stating a per-module storage map
            // refuses under a backend that can't lower it (asserted by name
            // inside the helper) and is skipped; otherwise it loads.
            let stem = path.file_stem().unwrap().to_string_lossy().to_string();
            let Some(model) = crate::config::assert_load_or_refuse_by_name(
                &stem,
                crate::config::load_file_declared(path),
            ) else {
                continue;
            };
            let arch = (path.parent().and_then(|d| d.file_name()))
                .expect("a config sits in its arch's directory")
                .to_string_lossy();
            // A vision tower's config (no decoder carrier of its own) states no decoder scale.
            let Some(fuf) = crate::fixtures::baked_fuf(&arch, &model) else {
                continue;
            };
            let facts = fill_canonical_params(&model, 1, &fuf, None, crate::target::KvStore::Dense);
            // A body with no decoder attention (a vision tower, a drafter head) states
            // no scale — the law is over the configs that do.
            let Some(attention) = facts.attention() else {
                continue;
            };
            stated += 1;
            // The DeepSeek family's configs state a query head as its un-rotated and rotated parts.
            let frozen = match model.bounds.contains_key("qk_nope_head_dim") {
                true => frozen_mla_attn_scale(&model),
                false => frozen_attention_scale_for(&model),
            };
            assert_eq!(
                attention.scale().get().to_bits(),
                frozen.to_bits(),
                "{}: the fill states a scale the frozen formula does not",
                model.source_stem
            );
            // And both scale SITES state their law over the REAL filled value.
            assert_eq!(
                scratchy_subtile::subtile_ir::AttnScaleSite::InKernel
                    .scale(attention)
                    .to_bits(),
                attention.scale().get().to_bits(),
                "{}: InKernel states the model's own scale",
                model.source_stem
            );
            assert_eq!(
                scratchy_subtile::subtile_ir::AttnScaleSite::FoldedIntoWeights
                    .scale(attention)
                    .to_bits(),
                1.0f32.to_bits(),
                "{}: FoldedIntoWeights states exactly 1.0",
                model.source_stem
            );
        }
        // ⛔ NOT VACUOUS: the walk must find the tree's attention stems, or the law
        // above ran over nothing. The stated count is the MEASURED result (the floor
        // is only the trap for a broken walk).
        eprintln!(
            "scale law: {stated} attention configs of {} checked-in stems",
            paths.len()
        );
        assert!(
            stated >= 100,
            "the scale law ran over only {stated} attention configs of {} stems — the walk \
             is wrong, not the tree",
            paths.len()
        );
    }

    /// `emit_canonical_params_impl` at `tp_world_size = 1` is
    /// identity — bounds flow through unchanged. Pinning this so
    /// task #7's outer-loop fanout cannot accidentally regress the
    /// single-rank build (which is every per-arch-crate build under
    /// `--features cuda` until activation lands).
    #[test]
    fn the_generated_impl_states_facts_and_no_derived_const() {
        // Every const `CanonicalParams` derives from `FACTS` (`model_facts::raw`): a generated impl
        // that restated one would be a second source beside `FACTS`, overriding the default.
        const DERIVED: &[&str] = &[
            "HEAD_DIM",
            "NUM_Q_HEADS",
            "NUM_KV_HEADS",
            "Q_SIZE",
            "INTERMEDIATE_SIZE",
            "ATTN_SCALE",
            "SLIDING_WINDOW",
            "FINAL_LOGIT_SOFTCAPPING",
            "MROPE_SECTION",
            "KV_CODEC",
            "RMS_NORM_EPS",
            "BLOCK_SIZE",
            "TARGET_HIDDEN_WIDTH",
            "TARGET_ROUTES_EXPERTS",
            "ROT_DIM",
            "ROPE_ON_READ",
            "ACT_DTYPE",
            "HIDDEN_SIZE",
            "SCALE_DTYPE",
        ];
        let m = shard_test_model(32, 8, 128, 11008);
        let facts = fill_canonical_params(
            &m,
            1,
            &shard_test_fuf(&m),
            None,
            crate::target::KvStore::Dense,
        );
        let ts = emit_canonical_params_impl(facts).to_string();
        assert!(ts.contains("const FACTS"), "the impl states FACTS: {ts}");
        for name in DERIVED {
            assert!(
                !ts.contains(&format!("const {name} :")),
                "the generated impl restates {name}, which CanonicalParams derives from FACTS: {ts}"
            );
        }
    }

    #[test]
    fn canonical_params_at_tp_eq_1_is_identity() {
        // Llama-2-7B-ish numbers: 32 q heads, 32 kv heads,
        // head_dim=128, intermediate=11008.
        let m = shard_test_model(32, 32, 128, 11008);
        let facts = fill_canonical_params(
            &m,
            1,
            &shard_test_fuf(&m),
            None,
            crate::target::KvStore::Dense,
        );
        // Q size = 32 * 128 = 4096; KV size = 32 * 128 = 4096.
        assert!(
            raw::num_q_heads(facts) == 32,
            "tp=1 must keep NUM_Q_HEADS = 32; got {}",
            raw::num_q_heads(facts)
        );
        assert!(
            raw::num_kv_heads(facts) == 32,
            "tp=1 must keep NUM_KV_HEADS = 32; got {}",
            raw::num_kv_heads(facts)
        );
        assert!(
            raw::intermediate_size(facts) == 11008,
            "tp=1 must keep INTERMEDIATE_SIZE = 11008; got {}",
            raw::intermediate_size(facts)
        );
        assert!(
            raw::q_size(facts) == 4096,
            "tp=1 must keep Q_SIZE = 4096; got {}",
            raw::q_size(facts)
        );
    }

    /// `emit_canonical_params_impl` at `tp_world_size = 2` shards
    /// every column-parallel dim by 2. The kernel-launch sizes that
    /// flow through `<W as CanonicalParams>::…` constants in the
    /// emitted `Instruction::eval` body MUST be the per-rank values
    /// — nothing else in the compiled body is tp-aware.
    #[test]
    fn canonical_params_at_tp_eq_2_shards_column_parallel_dims() {
        let m = shard_test_model(32, 32, 128, 11008);
        let facts = fill_canonical_params(
            &m,
            2,
            &shard_test_fuf(&m),
            None,
            crate::target::KvStore::Dense,
        );
        assert!(
            raw::num_q_heads(facts) == 16,
            "tp=2 must shard NUM_Q_HEADS to 16; got {}",
            raw::num_q_heads(facts)
        );
        assert!(
            raw::num_kv_heads(facts) == 16,
            "tp=2 must shard NUM_KV_HEADS to 16; got {}",
            raw::num_kv_heads(facts)
        );
        assert!(
            raw::intermediate_size(facts) == 5504,
            "tp=2 must shard INTERMEDIATE_SIZE to 5504; got {}",
            raw::intermediate_size(facts)
        );
        // Q_SIZE = (32/2) * 128 = 2048
        assert!(
            raw::q_size(facts) == 2048,
            "tp=2 must compute Q_SIZE from sharded heads to 2048; got {}",
            raw::q_size(facts)
        );
        let kv_width = facts
            .attention()
            .expect("a decoder's attention")
            .base()
            .kv_width();
        assert!(
            kv_width == 2048,
            "tp=2 must compute one K or V projection's width from sharded heads to 2048; got {kv_width}"
        );
        // HEAD_DIM is per-head and never sharded.
        assert!(
            raw::head_dim(facts) == 128,
            "tp=2 must keep HEAD_DIM = 128; got {}",
            raw::head_dim(facts)
        );
    }

    /// `emit_canonical_params_impl` at `tp_world_size = 8` shards
    /// every column-parallel dim by 8. Pins the floor-divide
    /// behavior on a value that's the upper bound of the compile-
    /// time set — the compile() outer-loop fanout in task #7 stops
    /// at tp=8 by default, so this is the largest case that ever
    /// reaches emit.
    #[test]
    fn canonical_params_at_tp_eq_8_shards_column_parallel_dims() {
        // Llama-3-8B-ish numbers: 32 q heads, 8 kv heads,
        // head_dim=128, intermediate=14336.
        let m = shard_test_model(32, 8, 128, 14336);
        let facts = fill_canonical_params(
            &m,
            8,
            &shard_test_fuf(&m),
            None,
            crate::target::KvStore::Dense,
        );
        // 32 / 8 = 4
        assert!(
            raw::num_q_heads(facts) == 4,
            "tp=8 must shard NUM_Q_HEADS to 4; got {}",
            raw::num_q_heads(facts)
        );
        // 8 / 8 = 1
        assert!(
            raw::num_kv_heads(facts) == 1,
            "tp=8 must shard NUM_KV_HEADS to 1; got {}",
            raw::num_kv_heads(facts)
        );
        // 14336 / 8 = 1792
        assert!(
            raw::intermediate_size(facts) == 1792,
            "tp=8 must shard INTERMEDIATE_SIZE to 1792; got {}",
            raw::intermediate_size(facts)
        );
    }

    #[test]
    fn accessor_methods_compress_layered_fields_to_slice_index() {
        // Three layers' worth of `input_layernorm_<n>` fields collapse
        // into ONE `pub fn input_layernorm(&self, layer: u32) ->
        // &RmsNorm` whose body is a single slice index — no per-layer
        // arms, no 40-arm match. This is the load-bearing invariant
        // for the impl Weights compression: 40 arms × 5+ accessors
        // worth of Rust tokens disappear.
        let ty: TokenStream = quote! { crate::__gpu::layers::RmsNorm };
        let accessors = (0u64..3)
            .map(|n| WeightAccessor {
                name: format_ident!("input_layernorm_{}", n),
                rust_type: ty.clone(),
                kind: crate::weight_vocab::WeightKind::RmsNorm,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(n)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            })
            .collect::<Vec<_>>();
        let ts = emit_weights_accessor_methods(&accessors, &ModelDims::default()).to_string();
        assert!(ts.contains("impl Weights"));
        assert!(ts.contains("fn input_layernorm"));
        assert!(ts.contains("layer : u32"));
        // Single slice index — no match arm bloat. The body is
        // `unsafe { self.input_layernorm.get_unchecked(layer as usize) }`.
        assert!(ts.contains("self . input_layernorm . get_unchecked"));
        assert!(ts.contains("layer as usize"));
        // No 40-arm match anymore — the per-layer arms are gone.
        assert!(!ts.contains("match layer"));
        // No per-layer field references — the data lives in a single
        // `Vec<T>` field with the base name.
        assert!(!ts.contains("input_layernorm_0"));
        assert!(!ts.contains("input_layernorm_1"));
        assert!(!ts.contains("input_layernorm_2"));
        // No format-args bloat.
        assert!(!ts.contains("out of range"));
        assert!(!ts.contains("panic"));
    }

    #[test]
    fn accessor_methods_emit_unit_arm_for_unlayered_fields() {
        // `embed_tokens` has no trailing layer index; the method
        // ignores its layer arg and returns the field directly. Same
        // shape as before the Vec compression — unindexed accessors
        // never had a match.
        let accessors = vec![WeightAccessor {
            name: format_ident!("embed_tokens"),
            rust_type: quote! { __stored::EmbedTokens },
            kind: crate::weight_vocab::WeightKind::Embedding,
            source_weights: vec![],
            leaf: crate::weight_vocab::Leaf::Weight,
        }];
        let ts = emit_weights_accessor_methods(&accessors, &ModelDims::default()).to_string();
        assert!(ts.contains("fn embed_tokens"));
        // Unindexed accessor's layer arg is `_: u32` — the underscore
        // prefix on `_layer` was unnecessary chars, dropped along
        // with per-method `#[cfg]` / `#[inline]` / `#[allow]` attrs.
        assert!(ts.contains("_ : u32"));
        assert!(ts.contains("& self . embed_tokens"));
        // No `match` block for non-layered accessors — the body is
        // a direct field reference, branchless. No slice index either.
        assert!(!ts.contains("match layer"));
        assert!(!ts.contains("get_unchecked"));
    }

    #[test]
    #[should_panic(expected = "mixes layered and non-layered")]
    fn accessor_methods_panic_on_mixed_layered_and_unlayered() {
        // Pathological: an accessor base with both an indexed and
        // an un-indexed field. Codegen must refuse — there's no
        // sensible single method body for the mix, and silently
        // picking one would mask a solver / Impl bug.
        let ty: TokenStream = quote! { crate::__gpu::layers::RmsNorm };
        let accessors = vec![
            WeightAccessor {
                name: format_ident!("norm"),
                rust_type: ty.clone(),
                kind: crate::weight_vocab::WeightKind::RmsNorm,
                source_weights: vec![],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
            WeightAccessor {
                name: format_ident!("norm_0"),
                rust_type: ty.clone(),
                kind: crate::weight_vocab::WeightKind::RmsNorm,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(0)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
        ];
        let _ = emit_weights_accessor_methods(&accessors, &ModelDims::default());
    }

    #[test]
    #[should_panic(expected = "mismatched types")]
    fn accessor_methods_panic_on_type_disagreement_within_a_base() {
        // Two layers under the same base claim different `rust_type`s
        // — codegen invariant violation, not a recoverable case.
        let accessors = vec![
            WeightAccessor {
                name: format_ident!("input_layernorm_0"),
                rust_type: quote! { crate::__gpu::layers::RmsNorm },
                kind: crate::weight_vocab::WeightKind::RmsNorm,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(0)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
            WeightAccessor {
                name: format_ident!("input_layernorm_1"),
                rust_type: quote! { __stored::InputLayernorm },
                kind: crate::weight_vocab::WeightKind::Linear,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(1)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
        ];
        let _ = emit_weights_accessor_methods(&accessors, &ModelDims::default());
    }

    #[test]
    fn accessor_methods_empty_input_yields_empty_tokens() {
        // No accessors → no impl block. (Empty `impl Weights {}`
        // would be valid Rust but pointless; the codegen elides it.)
        let ts = emit_weights_accessor_methods(&[], &ModelDims::default()).to_string();
        assert!(ts.is_empty());
    }

    // ── group_accessors_by_base / Vec compression invariants ────────

    fn ln_acc(layer: Option<u64>) -> WeightAccessor {
        let name = match layer {
            Some(n) => format_ident!("input_layernorm_{}", n),
            None => format_ident!("input_layernorm"),
        };
        WeightAccessor {
            name,
            rust_type: quote! { crate::__gpu::layers::RmsNorm },
            kind: crate::weight_vocab::WeightKind::RmsNorm,
            // The layer rides the source weight, as `accessor_base_layer`
            // reads it in production.
            source_weights: vec![(crate::classified::WeightId(0), layer.map(UnrollIndex))],
            leaf: crate::weight_vocab::Leaf::Weight,
        }
    }

    #[test]
    fn group_accessors_layered_collapses_to_one_group() {
        let accs: Vec<_> = (0u64..4).map(|n| ln_acc(Some(n))).collect();
        let groups = group_accessors_by_base(&accs);
        assert_eq!(groups.len(), 1, "all 4 layers share one base group");
        let g = &groups[0];
        assert_eq!(g.base, "input_layernorm");
        assert!(
            matches!(g.kind, AccessorGroupKind::LayeredContiguous),
            "all entries are indexed and start at layer 0 → LayeredContiguous"
        );
        assert_eq!(g.entries.len(), 4);
        for (i, (layer_opt, _acc)) in g.entries.iter().enumerate() {
            assert_eq!(
                *layer_opt,
                Some(UnrollIndex(i as u64)),
                "contiguous layers 0..N"
            );
        }
    }

    #[test]
    fn group_accessors_unindexed_is_one_entry_with_none() {
        let accs = vec![WeightAccessor {
            name: format_ident!("embed_tokens"),
            rust_type: quote! { __stored::EmbedTokens },
            kind: crate::weight_vocab::WeightKind::Embedding,
            source_weights: vec![],
            leaf: crate::weight_vocab::Leaf::Weight,
        }];
        let groups = group_accessors_by_base(&accs);
        assert_eq!(groups.len(), 1);
        let g = &groups[0];
        assert_eq!(g.base, "embed_tokens");
        assert!(matches!(g.kind, AccessorGroupKind::Unindexed));
        assert_eq!(g.entries.len(), 1);
        assert_eq!(g.entries[0].0, None);
    }

    #[test]
    fn group_accessors_orders_groups_alphabetically() {
        // Order matters: a tied `lm_head` references `embed_tokens`,
        // so `embed_tokens`'s let-binding must precede `lm_head`'s in
        // the load body. Alphabetical ordering preserves that without
        // a special sort.
        let accs = vec![
            WeightAccessor {
                name: format_ident!("lm_head"),
                rust_type: quote! { __stored::LmHead },
                kind: crate::weight_vocab::WeightKind::Linear,
                source_weights: vec![],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
            WeightAccessor {
                name: format_ident!("embed_tokens"),
                rust_type: quote! { __stored::EmbedTokens },
                kind: crate::weight_vocab::WeightKind::Embedding,
                source_weights: vec![],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
            ln_acc(Some(0)),
            ln_acc(Some(1)),
        ];
        let groups = group_accessors_by_base(&accs);
        let bases: Vec<_> = groups.iter().map(|g| g.base.as_str()).collect();
        assert_eq!(bases, vec!["embed_tokens", "input_layernorm", "lm_head"]);
    }

    #[test]
    #[should_panic(expected = "mixes layered and non-layered")]
    fn group_accessors_panics_on_mixed_layered_unindexed() {
        let accs = vec![ln_acc(None), ln_acc(Some(0))];
        let _ = group_accessors_by_base(&accs);
    }

    #[test]
    #[should_panic(expected = "mismatched types")]
    fn group_accessors_panics_on_type_disagreement() {
        let accs = vec![
            WeightAccessor {
                name: format_ident!("input_layernorm_0"),
                rust_type: quote! { crate::__gpu::layers::RmsNorm },
                kind: crate::weight_vocab::WeightKind::RmsNorm,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(0)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
            WeightAccessor {
                name: format_ident!("input_layernorm_1"),
                rust_type: quote! { __stored::InputLayernorm },
                kind: crate::weight_vocab::WeightKind::Linear,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(1)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
        ];
        let _ = group_accessors_by_base(&accs);
    }

    #[test]
    fn group_accessors_sparse_layered_falls_back_to_per_layer_fields() {
        // Layered group with a gap (layers 0 and 2, missing 1) →
        // LayeredSparse, not a Vec. Real-world archs hit sparse
        // layouts (DeepSeek MoE on layers 1..N, future per-window-
        // size attention overrides), so codegen must accept them
        // and emit per-layer fields + match-arm accessors.
        let accs = vec![ln_acc(Some(0)), ln_acc(Some(2))];
        let groups = group_accessors_by_base(&accs);
        assert_eq!(groups.len(), 1);
        let g = &groups[0];
        assert!(matches!(g.kind, AccessorGroupKind::LayeredSparse));
        // Entries preserve the layer indices the group originally
        // had — no padding/None at the gap.
        assert_eq!(
            g.entries.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
            vec![Some(UnrollIndex(0)), Some(UnrollIndex(2))]
        );
    }

    #[test]
    fn group_accessors_layered_starting_above_zero_is_sparse() {
        // DeepSeek-V2's `moe` accessor: layer 0 is dense FFN, layers
        // 1..N are MoE — `moe` only exists for 1..N. The Vec-compressed
        // path would be off-by-one (Vec[layer as usize] reads layer
        // L from index L instead of L-1), so non-zero-starting groups
        // also take the sparse fallback.
        let accs = vec![ln_acc(Some(1)), ln_acc(Some(2))];
        let groups = group_accessors_by_base(&accs);
        assert_eq!(groups.len(), 1);
        let g = &groups[0];
        assert!(matches!(g.kind, AccessorGroupKind::LayeredSparse));
    }

    #[test]
    fn accessor_methods_emit_match_for_sparse_layered_groups() {
        // The sparse path emits per-layer fields and a match-arm
        // accessor that's identical in shape to the legacy
        // pre-Vec-compression emit. Codegen-issued static rows only
        // pass layers that exist, so the catch-all is
        // `unreachable_unchecked`.
        let accs = vec![
            WeightAccessor {
                name: format_ident!("moe_1"),
                rust_type: quote! { __stored::Moe },
                kind: crate::weight_vocab::WeightKind::GptOssMoe,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(1)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
            WeightAccessor {
                name: format_ident!("moe_2"),
                rust_type: quote! { __stored::Moe },
                kind: crate::weight_vocab::WeightKind::GptOssMoe,
                source_weights: vec![(crate::classified::WeightId(0), Some(UnrollIndex(2)))],
                leaf: crate::weight_vocab::Leaf::Weight,
            },
        ];
        // No typed dims: a MoE bundle is no handle kind, so its accessor returns the bare layer.
        let ts = emit_weights_accessor_methods(&accs, &ModelDims::default()).to_string();
        assert!(ts.contains("fn moe"));
        assert!(ts.contains("match layer"));
        // `Literal::u32_unsuffixed` emits the bare integer; the
        // arm body resolves to it via the inferred match-arm type.
        assert!(ts.contains("1 => & self . moe_1"));
        assert!(ts.contains("2 => & self . moe_2"));
        assert!(ts.contains("unreachable_unchecked"));
        // Sparse groups don't take the Vec path.
        assert!(!ts.contains("get_unchecked"));
    }

    // ── Vec compression: layered prefix templating ──────────────────

    #[test]
    fn layer_names_name_every_layer_literally() {
        let names = layer_names("model.layers.0.input_layernorm", 32, None, None);
        assert_eq!(names.len(), 32);
        assert_eq!(names[0], "model.layers.0.input_layernorm");
        assert_eq!(names[31], "model.layers.31.input_layernorm");
    }

    #[test]
    #[should_panic(expected = "doesn't start with `model.layers.0.`")]
    fn layer_names_reject_an_unindexed_tensor() {
        // `lm_head` and `model.embed_tokens` are unindexed; they must never reach a layered
        // load. A panic here surfaces a `default_required_weights` bug instead of silently
        // emitting malformed names.
        let _ = layer_names("model.embed_tokens", 2, None, None);
    }

    /// A layered norm takes each layer's gain at its literal name, checked against its one
    /// extent, at the target's gain rule, with its eps baked in: no name is formatted at load.
    #[test]
    fn a_layered_norm_takes_each_layers_gain_at_its_literal_name() {
        let plan = FieldLoad::Norm(crate::stored::NormLoad {
            form: crate::stored::NormForm::Rms,
            gain: "model.layers.0.input_layernorm.weight".to_string(),
            len: 2048,
            eps: 1e-5,
        });
        let ts = emit_layered_load_body(&plan, 32, None, "model.layers", None).to_string();
        for layer in [0, 31] {
            let name = format!("\"model.layers.{layer}.input_layernorm.weight\"");
            assert!(ts.contains(&name), "{name} in {ts}");
        }
        assert!(ts.contains("RmsNorm :: new"), "{ts}");
        assert!(ts.contains("< __stored :: Gain as :: core :: default :: Default > :: default ()"));
        assert!(ts.contains("[2048]"), "{ts}");
        assert!(ts.contains("0.00001"), "{ts}");
        assert!(!ts.contains("format !"), "{ts}");
    }

    /// A LayerNorm takes its gain and its bias, each at the activation rule.
    #[test]
    fn a_layer_norm_takes_its_gain_and_bias() {
        let plan = FieldLoad::Norm(crate::stored::NormLoad {
            form: crate::stored::NormForm::Layer {
                bias: "visual.merger.ln_q.bias".to_string(),
            },
            gain: "visual.merger.ln_q.weight".to_string(),
            len: 1280,
            eps: 1e-6,
        });
        let ts = emit_unindexed_let(&format_ident!("ln_q"), &plan).to_string();
        for name in [
            "\"visual.merger.ln_q.weight\"",
            "\"visual.merger.ln_q.bias\"",
        ] {
            assert!(ts.contains(name), "{name} in {ts}");
        }
        assert_eq!(ts.matches("< __stored :: Act as").count(), 2, "{ts}");
        assert!(ts.contains("LayerNorm :: new"), "{ts}");
    }

    /// A dense linear packed from its sources' rows (a fused q|k|v) takes each role's rows, its
    /// bias's included, from every layer's parts in order: one take per role, checked against the
    /// rows the parts hold together and the width each row holds.
    #[test]
    fn a_layered_packed_linear_takes_each_roles_rows_from_its_parts() {
        let plan = FieldLoad::Stored(Box::new(crate::stored::StoredLoad {
            storage: crate::quantization::Storage::dense(),
            source: crate::stored::StoredSource::Checkpoint(crate::stored::Checkpoint {
                prefixes: ["q_proj", "k_proj", "v_proj"]
                    .map(|p| format!("model.layers.0.self_attn.{p}"))
                    .to_vec(),
                rows: 3072,
                k: 2048,
                bias: true,
            }),
        }));
        let ts = emit_layered_load_body(&plan, 32, None, "model.layers", None).to_string();
        assert_eq!(ts.matches("take_rows").count(), 2, "{ts}");
        // Every layer's part of every role, a literal of the field's table.
        for p in ["q_proj", "k_proj", "v_proj"] {
            for (layer, role) in [(0, "weight"), (31, "weight"), (0, "bias"), (31, "bias")] {
                let name = format!("\"model.layers.{layer}.self_attn.{p}.{role}\"");
                assert_eq!(ts.matches(&name).count(), 1, "{name} in {ts}");
            }
        }
        assert!(!ts.contains("format !"), "{ts}");
        assert!(ts.contains("3072 , [2048]"), "{ts}");
        assert!(ts.contains("3072 , []"), "{ts}");
        assert!(
            ts.contains("< __stored :: Act as :: core :: default :: Default > :: default () ,"),
            "{ts}"
        );
        assert!(ts.contains("DenseBiased"), "{ts}");
    }

    /// ⭐ THE FLOAT8 STORE'S RULE, ON THE CHECKED-IN CONFIGS — a float8 store of 128-element sticks
    /// (spyre's) gives granite-3.1-8b-instruct (head_dim 128) a float8 cache and
    /// granite-3.1-2b-instruct (head_dim 64) a dense one; a dense store gives both dense; metal's
    /// int8 store gives the 8b int8 as before.
    #[test]
    fn a_float8_store_takes_whole_stick_heads_and_leaves_the_rest_dense() {
        let configs = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/arch/configs/granite");
        let codec = |stem: &str, store: crate::target::KvStore| {
            let path = configs.join(format!("{stem}.json"));
            let model = crate::config::load_file_declared(&path)
                .unwrap_or_else(|e| panic!("{stem} loads: {e:?}"));
            let (_, fuf) = crate::fixtures::fuf_of("granite", &model);
            fill_canonical_params(&model, 1, &fuf, None, store).kv_codec()
        };
        let fp8 = crate::target::KvStore::Fp8E4m3(scratchy_ir::Fp8Heads::new(
            std::num::NonZeroU32::new(128).expect("a stick holds elements"),
        ));
        let int8 = crate::target::KvStore::Int8(scratchy_ir::CodedHeads::new(64, 512));
        assert_eq!(
            codec("granite-3.1-8b-instruct", fp8),
            scratchy_ir::KvCodec::Fp8E4m3(scratchy_ir::KvCacheScales::Unscaled)
        );
        assert_eq!(
            codec("granite-3.1-2b-instruct", fp8),
            scratchy_ir::KvCodec::Dense
        );
        assert_eq!(
            codec("granite-3.1-8b-instruct", crate::target::KvStore::Dense),
            scratchy_ir::KvCodec::Dense
        );
        assert_eq!(
            codec("granite-3.1-8b-instruct", int8),
            scratchy_ir::KvCodec::Int8
        );
    }

    /// A config that states a `kv_cache_scheme` keeps a dense cache: its scales live only in the
    /// checkpoint's tensors. One that states none stores K and V unscaled.
    #[test]
    fn a_stated_kv_cache_scheme_keeps_the_cache_dense() {
        use crate::quantization::KvCacheScheme;
        assert_eq!(
            kv_cache_scales(Some(KvCacheScheme::Stated)),
            Err(scratchy_ir::DenseReason::StatedKvScales)
        );
        assert_eq!(
            kv_cache_scales(Some(KvCacheScheme::Absent)),
            Ok(scratchy_forward_compiler::KvCacheScales::Unscaled)
        );
        assert_eq!(
            kv_cache_scales(None),
            Ok(scratchy_forward_compiler::KvCacheScales::Unscaled)
        );
    }
}

#[cfg(test)]
mod fingerprint_tests {
    use super::*;
    use crate::fixtures::{arch_configs, config_of, dsl_of, fuf_of, fuf_of_ast, variant_of};

    /// The row of a weight at `stem` held at `schemes.json`'s `storage` at `params`.
    fn row_at(stem: &str, storage: &str, params: Vec<(String, u32)>) -> PackedRow {
        let storage = Storage::instantiate(storage, params).expect("a storage of schemes.json");
        PackedRow {
            stem: stem.to_string(),
            width: storage.packed_width().expect("a storage packing its codes"),
        }
    }

    /// The row of a weight at `stem` held MLX-affine at `bits` in groups of `group`.
    fn affine_row(stem: &str, bits: u32, group: u32) -> PackedRow {
        let params = vec![("bits".into(), bits), ("group_size".into(), group)];
        row_at(stem, "mlx-affine", params)
    }

    /// The row of a weight at `stem` held MLX-MXFP4.
    fn mxfp4_row(stem: &str) -> PackedRow {
        row_at(stem, "mlx-mxfp4", Vec::new())
    }

    /// The three fp8 checkpoints' layer-0 and layer-3 tensors, from their safetensors headers
    /// (`tests/fixtures/fp8_checkpoint_layer_dtypes.json`): each resolves to fp8 iff the header
    /// stores it F8_E4M3. A tensor that is a model weight's own reads `storage_for_weight`;
    /// one inside a MoE bundle (a router's projection, an expert's) reads its bundle's format, unless
    /// an `ignore` entry names its module, the way a target's loader must read each bundle tensor.
    /// Only a Linear's `.weight` is ever quantized (compressed-tensors `targets: ["Linear"]`).
    #[test]
    fn fp8_storage_follows_each_checkpoints_header() {
        use crate::quantization::{ignore_entry_matches, storage_for_weight};
        use scratchy_subtile::handoff::{BUNDLE_PREFIX_REWRITES, PER_EXPERT_TENSOR_LEAVES};
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fp8_checkpoint_layer_dtypes.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        // Every expert tensor leaf the fixture holds is one the shared table names.
        let expert_leaves: Vec<&str> = PER_EXPERT_TENSOR_LEAVES.iter().map(|&(_, l)| l).collect();
        for (arch, stem) in [
            ("qwen3-5", "qwen3.8-27b"),
            ("qwen3-5-moe", "qwen3.6-35b-a3b"),
            ("gemma4-moe", "gemma-4-26b-a4b-it"),
        ] {
            let model = variant_of(arch, stem, "fp8-dynamic-per-channel")
                .unwrap_or_else(|| panic!("{stem}: the declared fp8 preset was refused"));
            let ignore = &model.quantization.as_ref().unwrap().modules_to_not_convert;
            let (program, fuf) = fuf_of(arch, &model);
            // Each layer-0/3 weight's checkpoint prefix (a bundle's as its tensors sit on disk).
            let mut weights: Vec<(String, String, Storage)> = Vec::new();
            for input in fuf.nodes.iter().flat_map(|n| &n.inputs) {
                if let crate::fuf::FufInput::Weight { id, index, storage } = input
                    && matches!(index.map(|i| i.0), Some(0 | 3))
                {
                    let prefix =
                        safetensors_prefix(program.weight_naming(), &model.arch, *id, *index);
                    let prefix = (BUNDLE_PREFIX_REWRITES.iter())
                        .find_map(|&(from, to)| Some(format!("{}{to}", prefix.strip_suffix(from)?)))
                        .unwrap_or(prefix);
                    let dotted = program.weights.path(*id).join(".");
                    let fmt = storage_for_weight(&program, &fuf, *id, *index, &model);
                    assert_eq!(&fmt, &**storage, "{stem}: {prefix}'s annotated storage");
                    weights.push((prefix, dotted, fmt));
                }
            }
            let tensors = fixture["models"][stem]["tensors"].as_object().unwrap();
            assert!(tensors.len() > 20, "{stem}: the fixture's layers 0 and 3");
            let mut experts = 0;
            for (name, dtype) in tensors {
                // The loader reads HF's `model.language_model.` decoder under ours.
                let name = name.replace("model.language_model.", "language_model.model.");
                let (prefix, dotted, fmt) = (weights.iter())
                    .filter(|(p, ..)| name == *p || name.starts_with(&format!("{p}.")))
                    .max_by_key(|(p, ..)| p.len())
                    .unwrap_or_else(|| panic!("{stem}: no model weight loads {name}"));
                let leaf = name[prefix.len()..].trim_start_matches('.');
                let fp8 = match leaf {
                    "" | "weight" => *fmt == model.quantization.as_ref().unwrap().default,
                    sub => {
                        let Some(sub) = sub.strip_suffix(".weight") else {
                            assert_eq!(dtype, "BF16", "{stem}: {name} is no Linear's weight");
                            continue;
                        };
                        // An expert's own tensor: `….{e}.<leaf>`, the leaf the shared table names.
                        let segs: Vec<&str> = sub.split('.').collect();
                        if let Some(e) = segs.iter().position(|s| s.parse::<u32>().is_ok()) {
                            let leaf = format!("{}.weight", segs[e + 1..].join("."));
                            assert!(expert_leaves.contains(&leaf.as_str()), "{stem}: {name}");
                            experts += 1;
                        }
                        let (role, module) = (format!("{dotted}.{sub}"), format!("{prefix}.{sub}"));
                        *fmt == model.quantization.as_ref().unwrap().default
                            && !(ignore.iter())
                                .any(|e| ignore_entry_matches(e, &role, || module.clone()))
                    }
                };
                assert_eq!(
                    fp8,
                    dtype == "F8_E4M3",
                    "{stem}: {name} is {dtype}, resolved {fmt:?}"
                );
            }
            // The MoE checkpoints' expert 0, gate, up and down, at both layers.
            assert_eq!(
                experts,
                if arch == "qwen3-5" { 0 } else { 6 },
                "{stem}'s expert tensors"
            );
        }
    }

    /// An fp8 checkpoint's expert banks (Qwen3.6's `moe_block`, Gemma 4's SwitchGLU) lower at the
    /// fp8 scheme their storage states, each binding its scale as operand 3, for a target that
    /// lowers every bank (`ExpertBanks::Lower`); read as dense, their e4m3 bytes would be taken for
    /// bf16. A target whose rows compute no fp8 bank refuses both, Gemma's as Qwen's.
    #[test]
    fn an_fp8_expert_bank_lowers_at_its_scheme_only_where_its_target_computes_it() {
        use crate::to_wavefront::{ExpertBanks, KvPool, PrefixCapacity, lower_decode_to_wavefront};
        use scratchy_subtile::subtile_ir::SubOp;
        let prefix = KvPool::at_context(PrefixCapacity::new(
            std::num::NonZeroU32::new(8192).unwrap(),
        ));
        let fp8 = crate::quantization::Storage::instantiate("fp8-per-channel-dynamic", Vec::new())
            .expect("reads")
            .scheme();
        for (arch, stem) in [
            ("qwen3-5-moe", "qwen3.6-35b-a3b"),
            ("gemma4-moe", "gemma-4-26b-a4b-it"),
        ] {
            let model = variant_of(arch, stem, "fp8-dynamic-per-channel")
                .unwrap_or_else(|| panic!("{stem}: the declared fp8 preset was refused"));
            let ast = crate::draft_capture::insert(&dsl_of(arch));
            let (_, fuf, inferred) = crate::fixtures::inferred_fuf_of_ast(arch, &model, &ast);
            let lower = |experts| {
                let wp = crate::workload::WorkloadPoint {
                    num_tokens: 1,
                    sk_bucket: 256,
                };
                let bounds = bounds_for_wp(&model, wp, 1);
                // #1093: the bridge takes the config params and the typed facts together.
                let facts =
                    fill_canonical_params(&model, 1, &fuf, None, crate::target::KvStore::Dense);
                let bridge = crate::to_wavefront::BridgeModel {
                    params: &model,
                    facts: &facts,
                };
                lower_decode_to_wavefront(&fuf, &inferred, &bounds, &bridge, prefix, 1, experts)
            };
            let lowered = lower(ExpertBanks::Lower).expect("the fp8 model lowers");
            let banks: Vec<_> = (lowered.input.ops.iter())
                .filter_map(|o| match o.op {
                    SubOp::ExpertMatmul { weight, .. } => Some((*weight.scheme(), o.inputs.len())),
                    _ => None,
                })
                .collect();
            assert!(!banks.is_empty(), "{stem}: no expert matmul");
            for bank in banks {
                assert_eq!(bank, (fp8, 4), "{stem}");
            }
            let refused = lower(ExpertBanks::Rows(&[])).map(|_| ());
            let no_kernel = refused.as_ref().is_err_and(|e| e.is_no_kernel());
            assert!(
                no_kernel,
                "{stem}: a bank no row computes lowered: {refused:?}"
            );
        }
    }

    /// A shim's `load` delegates to its canonical's body — the affine
    /// bit-widths are baked into THAT body, and the shim's own accessor
    /// set is empty (a shim lowers no tape). So a rowless shim
    /// must inherit its canonical's rows or its fingerprint gate is
    /// vacuous and it selects any affine-compatible checkpoint (the
    /// gpt-oss b2/b3-attn4 collision: the b2 shim passed selection and
    /// its delegated bits-2 load died in the element-count assert).
    /// Own rows win when present; canonicals never inherit.
    #[test]
    fn a_rowless_shim_inherits_its_canonicals_packed_rows() {
        let canonical_rows = vec![
            affine_row("model.layers.*.mlp.experts.gate_proj", 2, 64),
            affine_row("model.layers.*.mlp.router", 8, 64),
        ];
        let empty: Vec<PackedRow> = Vec::new();
        let canonical_mod = Ident::new("canonical_mod", proc_macro2::Span::call_site());
        let shim = WeightsEmitMode::Shim {
            canonical: &canonical_mod,
        };

        // Rowless shim → the canonical's rows.
        assert_eq!(
            effective_fingerprint_rows(&shim, &empty, Some(&canonical_rows)),
            canonical_rows.as_slice()
        );
        // Shim with its own rows keeps them.
        let own = vec![affine_row("model.layers.*.mlp.router", 2, 64)];
        assert_eq!(
            effective_fingerprint_rows(&shim, &own, Some(&canonical_rows)),
            own.as_slice()
        );
        // A canonical never inherits.
        assert_eq!(
            effective_fingerprint_rows(&WeightsEmitMode::Canonical, &empty, Some(&canonical_rows)),
            empty.as_slice()
        );
    }

    /// Non-MLA arches (Llama / Qwen / etc.) keep the historical
    /// `q_proj` leaf — the fp_leaf selection is purely opt-in for
    /// archs whose manifest declares `q_a_proj`. (The MLA and flat-Q
    /// MLA variants of this pin left with their deepseek-v3 configs,
    /// #721.)
    #[test]
    fn fp8_block_disambiguation_uses_q_proj_for_non_mla_archs() {
        let dir = arch_configs("qwen3");
        let configs = crate::config::load_dir(
            &dir,
            &Default::default(),
            &crate::config::Scope::all(),
            &crate::target::Shared,
        )
        .expect("load qwen3 configs");
        let manifest =
            crate::weights_manifest::load_or_empty(&dir).expect("load qwen3 weights manifest");
        // A scale per block of more than one row: a block-scaled variant.
        let blocked = |qc: &crate::quantization::QuantizationConfig| {
            matches!(
                &qc.default.scale,
                crate::quantization::Blocks::Stored(b)
                    if matches!(b.block[0], crate::quantization::Extent::Count(rows) if rows > 1)
            )
        };
        let model = configs
            .iter()
            .find(|c| c.quantization.as_ref().is_some_and(blocked))
            .expect("at least one Qwen3 FP8-block variant");
        let ts = emit_fingerprint_check(model, &manifest, &[], None, &Storage::dense()).to_string();
        assert!(
            ts.contains("q_proj.weight_scale_inv"),
            "non-MLA FP8-block fingerprint should still use q_proj, got:\n{ts}",
        );
    }

    /// The `rope_theta` literal a variant's fingerprint gates on, if any.
    /// Parsed back out of the emitted token stream so the assertion is about
    /// what the generated code will actually compare, not about our intent.
    fn emitted_rope_theta(model: &crate::config::ModelParams, arch: &str) -> Option<f64> {
        let manifest = crate::weights_manifest::load_or_empty(&arch_configs(arch))
            .expect("load weights manifest");
        let ts = emit_fingerprint_check(model, &manifest, &[], None, &Storage::dense()).to_string();
        // `quote`'s stringification spaces tokens out: `theta - 100000.0`.
        let tail = ts.split("theta - ").nth(1)?;
        let lit: String = tail
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'e')
            .collect();
        Some(lit.parse().expect("emitted theta literal parses"))
    }

    /// ⛔ THE REGRESSION THIS GATE EXISTS FOR. `granite-3.0-2b-instruct` and
    /// `granite-3.1-2b-instruct` are byte-identical on every other fingerprint
    /// axis — same hidden/layers/vocab/heads/kv-heads, same (absent) quant
    /// config, and neither declares `rope_scaling`, so the type and hash checks
    /// cannot see them apart. They differ ONLY in `rope_theta` (10⁴ vs 5×10⁶),
    /// which is baked as a literal into each one's `RotaryCache`. Before the
    /// theta gate, a build carrying both — `model/granite`, or `model/all`,
    /// which is CI's scope — served whichever `inventory` registered first, and
    /// a mismatch is silent: shapes agree, the load succeeds, and the model
    /// emits fluent-looking token soup.
    #[test]
    fn granite_3_0_and_3_1_are_separated_by_the_rope_theta_gate() {
        let v30 = config_of("granite", "granite-3.0-2b-instruct");
        let v31 = config_of("granite", "granite-3.1-2b-instruct");

        // The premise: they really are indistinguishable without theta.
        for key in [
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
        ] {
            assert_eq!(
                v30.bounds.get(key),
                v31.bounds.get(key),
                "premise broken: granite 3.0 and 3.1 2b-instruct differ in {key}, so this test \
                 is no longer exercising the collision the theta gate was added for",
            );
        }
        assert!(
            v30.rope_scaling.is_none() && v31.rope_scaling.is_none(),
            "premise broken: one of these declares rope_scaling, so the pre-existing \
             rope_scaling checks would already separate them",
        );

        let t30 = emitted_rope_theta(&v30, "granite").expect("granite 3.0 must gate on rope_theta");
        let t31 = emitted_rope_theta(&v31, "granite").expect("granite 3.1 must gate on rope_theta");
        assert_ne!(
            t30, t31,
            "granite 3.0 and 3.1 2b-instruct must gate on DIFFERENT rope_theta literals — \
             equal literals mean both variants accept the other's checkpoint and the \
             collision is back",
        );
    }

    /// Every checked-in config of an arch whose body reads a LOCAL rotary table states the local
    /// class's base itself — the fact `TextGeometry::rope_local_for` takes, never defaulted to the
    /// global θ. A config that stopped stating it would be a build error; this names it first.
    #[test]
    fn every_local_rotary_config_states_its_local_base() {
        for arch in [
            "gemma3",
            "gemma4",
            "gemma4-moe",
            "gemma4-assistant",
            "modernbert",
        ] {
            let dir = arch_configs(arch);
            let mut n = 0;
            for e in std::fs::read_dir(&dir).expect("arch configs") {
                let path = e.expect("entry").path();
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default();
                if !name.ends_with(".json")
                    || ["arch.json", "quantizations.json", "weights.json"].contains(&name)
                    || name.ends_with(".overrides.json")
                {
                    continue;
                }
                let stem = path.file_stem().unwrap().to_string_lossy().to_string();
                let Some(model) = crate::config::assert_load_or_refuse_by_name(
                    &stem,
                    crate::config::load_file_declared(&path),
                ) else {
                    continue;
                };
                assert!(
                    model.text.rope_local.is_some(),
                    "{arch}/{stem}: no local rotary base stated"
                );
                n += 1;
            }
            assert!(n > 0, "{arch}: no config checked");
        }
    }

    /// A config that omits `rope_theta` computes with its ARCH's default (llama: `LlamaConfig`'s
    /// 10⁴, `configs/llama/arch.json`), and the gate compares against that value — the one the
    /// model runs at — never against nothing.
    #[test]
    fn a_config_omitting_rope_theta_gates_on_its_arch_default() {
        let path = arch_configs("llama").join("llama-2-70b.json");
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
        assert!(
            raw.get("rope_theta").is_none(),
            "premise broken: llama-2-70b now states a rope_theta, so it no longer exercises the \
             arch default — repoint this test at another config that omits it",
        );
        let model = config_of("llama", "llama-2-70b");
        assert_eq!(model.text.rope_theta.get(), 10_000.0);
        assert_eq!(emitted_rope_theta(&model, "llama"), Some(10_000.0));
    }

    /// The code width of a role's storage, resolved against a variant's own config — the single
    /// resolver the load calls and the fingerprint table both go through.
    fn resolved_role_bits(model: &crate::config::ModelParams, role: &str) -> Option<u32> {
        let program = layout_test_program(&[]);
        crate::quantization::role_storage_in(
            &program,
            model.quantization.as_ref().expect("a quant variant"),
            role,
            None,
        )
        .and_then(Storage::packed_width)
        .map(|w| w.code_bits)
    }

    /// ⛔ THE REGRESSION THIS GATE EXISTS FOR (#202), at the layer that decides
    /// it. The two in-tree qwen3-5-moe stems are byte-identical on every other
    /// fingerprint axis — same hidden size, layer count, expert count, vocab, no
    /// `rope_scaling` and no top-level `rope_theta` — and their real checkpoints
    /// differ only in the router gates' width, which 3.6 declares through its
    /// `.overrides.json`. If both resolve the same width, both variants claim
    /// both checkpoints and the loser dequantizes with the wrong stride.
    #[test]
    fn the_two_qwen3_5_moe_stems_resolve_different_gate_widths() {
        let (Some(v3_5), Some(v3_6)) = (
            variant_of("qwen3-5-moe", "qwen3.5-35b-a3b", "mlx-affine-b4-g64-qembed"),
            variant_of("qwen3-5-moe", "qwen3.6-35b-a3b", "mlx-affine-b4-g64-qembed"),
        ) else {
            return;
        };

        // The premise: nothing else can tell them apart.
        for key in [
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "num_experts",
        ] {
            assert_eq!(
                v3_5.bounds.get(key),
                v3_6.bounds.get(key),
                "premise broken: the two stems now differ in {key}, so this test is no longer \
                 exercising the collision the width gate was added for",
            );
        }

        for role in ["mlp.gate", "mlp.shared_expert_gate"] {
            assert_eq!(
                resolved_role_bits(&v3_5, role),
                Some(4),
                "3.5 is uniformly 4-bit; {role} must resolve to 4",
            );
            assert_eq!(
                resolved_role_bits(&v3_6, role),
                Some(8),
                "3.6 ships {role} at 8-bit — that is what its `.overrides.json` declares, and \
                 what `packed_tensors_of` puts in the fingerprint table",
            );
        }
    }

    /// Gemma-4-MoE's router is 8-bit while the rest of the checkpoint is 4-bit.
    /// That width must come from the arch's DECLARED override, so the loader and
    /// the fingerprint read one value.
    #[test]
    fn the_gemma4_moe_router_width_comes_from_the_declared_override() {
        let Some(v) = variant_of("gemma4-moe", "gemma-4-26b-a4b-it", "mlx-affine-b4-g64") else {
            return;
        };
        assert_eq!(
            resolved_role_bits(&v, "router.proj"),
            Some(8),
            "router.proj must resolve to the 8 bits the checkpoint ships; without the declared \
             override it falls back to the 4-bit section default and the gate rejects \
             gemma-4-26b-a4b-it-4bit",
        );
        assert_eq!(
            resolved_role_bits(&v, "self_attn.q_proj"),
            Some(4),
            "the override must be scoped to the router, not widen the whole model",
        );
    }

    /// A drafter's capture is the compiler's (`draft_capture`), not an arch's, so every decoder
    /// arch hosts one: a target with no drafter beside it unrolls to the tiles its DSL alone does,
    /// and one whose drafter reads layer 1 captures that layer and no other.
    #[test]
    fn every_decoder_arch_hosts_a_drafter_capture() {
        use crate::config::LayerSet;
        use crate::draft_capture::DRAFT_CAPTURE_LAYERS;
        for (arch, stem) in [
            ("commandr", "c4ai-command-r-v01"),
            ("gemma2", "gemma2-27b"),
            ("gemma3", "gemma-3-12b-it"),
            ("gemma4", "gemma-4-12b-it"),
            ("gemma4-moe", "gemma-4-26b-a4b-it"),
            ("glm4-moe", "glm-4.5-air"),
            ("gpt-oss", "gpt-oss-20b"),
            ("granite", "granite-3.0-2b-base"),
            ("llama", "llama-3.2-1b"),
            ("mistral", "mistral-7b-instruct-v0.3"),
            ("mixtral", "mixtral-8x7b-instruct-v0.1"),
            ("nemotron-h", "nemotron-3-nano-30b-a3b"),
            ("nemotron-h-latent", "nemotron-3-super-120b-a12b"),
            ("phi3", "phi-3-5-mini-instruct"),
            ("qwen2", "qwen2.5-0.5b"),
            ("qwen2-moe", "slimed-qwen-3"),
            ("qwen3", "qwen3-0.6b"),
            ("qwen3-5", "qwen3.5-0.8b"),
            ("qwen3-5-moe", "qwen3.6-35b-a3b"),
            ("qwen3-moe", "qwen3-30b-a3b-instruct-2507"),
        ] {
            let path = arch_configs(arch).join(format!("{stem}.json"));
            let mut model = crate::config::load_file_declared(&path).expect("load");
            let (_, written) = fuf_of_ast(arch, &model, &dsl_of(arch));
            let (_, compiled) = fuf_of(arch, &model);
            assert_eq!(
                format!("{:?}", written.nodes),
                format!("{:?}", compiled.nodes),
                "{arch}: a target with no drafter must unroll as its DSL does",
            );
            let set = LayerSet::of([1]);
            model
                .layer_sets
                .insert(DRAFT_CAPTURE_LAYERS.to_string(), set);
            let (_, captured) = fuf_of(arch, &model);
            let captures = (captured.nodes.iter())
                .filter(|n| n.op == OpKind::CaptureHidden)
                .count();
            assert_eq!(
                captures, 1,
                "{arch}: a drafter reading layer 1 captures it alone"
            );
        }
    }

    /// The emitted body for one Nemotron-H variant, rows as given.
    fn nemotron_fingerprint(
        arch: &str,
        model: &crate::config::ModelParams,
        rows: &[PackedRow],
    ) -> String {
        let manifest =
            crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("manifest");
        let (program, fuf) = fuf_of(arch, model);
        let probe = expert_input_probe(&program, &fuf, model);
        let table = fingerprint_table_storage(&program, &fuf, &manifest);
        emit_fingerprint_check(model, &manifest, rows, probe.as_ref(), &table).to_string()
    }

    /// A recurrent hybrid holds KV in its attention layers only: its KV layers are exactly its
    /// `attention_layers`, a proper subset the pool compacts to (`KV_CACHE_LAYERS`). Layers that
    /// all hold KV are no subset.
    #[test]
    fn a_recurrent_hybrids_kv_layers_are_its_attention_layers() {
        let preset = "mlx-affine-b4-g64-qembed";
        for (arch, stem) in [
            ("nemotron-h", "nemotron-3-nano-30b-a3b"),
            ("nemotron-h-latent", "nemotron-3-super-120b-a12b"),
            ("nemotron-h", "nemotron-3-nano-30b-a3b-parity-tiny"),
            ("nemotron-h", "nemotron-3-nano-30b-a3b-mamba-parity-tiny"),
        ] {
            let Some(model) = variant_of(arch, stem, preset) else {
                continue;
            };
            let (_, fuf) = fuf_of(arch, &model);
            let kv = KvCacheLayers::of(&fuf);
            let attention: Vec<u32> = model.layer_sets["attention_layers"]
                .members()
                .iter()
                .map(|&l| l as u32)
                .collect();
            let layers = model.bounds["num_hidden_layers"] as usize;
            assert!(!attention.is_empty() && attention.len() < layers, "{stem}");
            assert_eq!(
                kv.proper_subset(layers),
                Some(attention.as_slice()),
                "{stem}"
            );
            assert_eq!(
                kv.proper_subset(kv.count()),
                None,
                "{stem}: every layer holds KV"
            );
        }
    }

    /// Nemotron-H (plain) and Nemotron-H with LatentMoE report ONE architecture string, so the
    /// fingerprint must tell them apart by tensors alone — and at EQUAL hidden size, where the
    /// embedding shape cannot (the two parity-tiny stems: hidden 128, vocab 512 both). The
    /// experts' input width does: the latent bank's `fc1` packs `moe_latent_size`, the plain
    /// one's `hidden_size`. Probed at the last MoE layer, at that layer's resolved `fc1` width.
    #[test]
    fn the_latent_and_plain_nemotron_moe_probe_different_expert_input_widths() {
        let preset = "mlx-affine-b4-g64-qembed";
        let probe = |arch: &str, stem: &str| -> Option<_> {
            let model = variant_of(arch, stem, preset)?;
            let (program, fuf) = fuf_of(arch, &model);
            let last_moe = *model.layer_sets["moe_layers"].members().last().unwrap();
            let probe = expert_input_probe(&program, &fuf, &model).expect("an ungated bank");
            assert_eq!(
                probe.tensors,
                vec![
                    format!("backbone.layers.{last_moe}.mixer.switch_mlp.fc1.weight"),
                    format!("backbone.layers.{last_moe}.mixer.experts.0.fc1.weight"),
                    format!("backbone.layers.{last_moe}.mixer.experts.0.up_proj.weight"),
                ],
                "{stem}: probed at the last MoE layer, in the loaders' spelling order"
            );
            Some((model.bounds["hidden_size"], probe.packed_cols))
        };
        let (Some((nano_h, nano)), Some((super_h, sup))) = (
            probe("nemotron-h", "nemotron-3-nano-30b-a3b-parity-tiny"),
            probe(
                "nemotron-h-latent",
                "nemotron-3-super-120b-a12b-parity-tiny",
            ),
        ) else {
            return;
        };
        assert_eq!(
            nano_h, super_h,
            "premise: the tiny pair shares its hidden size"
        );
        assert_eq!(nano, 128 * 4 / 32, "plain: hidden 128 at 4-bit");
        assert_eq!(
            sup,
            64 * 4 / 32,
            "latent: moe_latent_size 64 at layer 7's 4-bit fc1"
        );

        // The real checkpoints: Nano-4bit is uniform; Super's last MoE layer (87) is a 4/4 bundle
        // on the 1024-wide latent.
        assert_eq!(
            probe("nemotron-h", "nemotron-3-nano-30b-a3b")
                .expect("uniform variant loads")
                .1,
            2688 * 4 / 32
        );
        // Super's own checkpoint is an OptiQ mixed-bit variant: it asserts
        // under a backend that can lower it, and refuses (skipping) elsewhere.
        if let Some((_, sup_real)) = probe("nemotron-h-latent", "nemotron-3-super-120b-a12b") {
            assert_eq!(sup_real, 1024 * 4 / 32);
        }
        assert!(
            variant_of("qwen3-5-moe", "qwen3.5-35b-a3b", preset)
                .map(|model| {
                    expert_input_probe(
                        &layout_test_program(&[]),
                        &Fuf { nodes: Vec::new() },
                        &model,
                    )
                })
                .is_none_or(|probe| probe.is_none()),
            "a gated bank's leaf names live in the loaders; no probe is claimed for it",
        );
    }

    /// The Super OptiQ variant's fingerprint as emitted: the format-marker probes read a layer
    /// that HAS the fingerprint leaf (layer 0 is a Mamba block, so a `layers.0` probe was inert),
    /// the embedding gate expects the table packed at the per-module map's 4 bits (the map names
    /// `backbone.embeddings`, not `embed_tokens`), and the experts' input width is checked.
    #[test]
    fn the_super_optiq_fingerprint_probes_tensors_the_checkpoint_has() {
        let arch = "nemotron-h-latent";
        let Some(model) = variant_of(
            arch,
            "nemotron-3-super-120b-a12b",
            "mlx-affine-b4-g64-qembed",
        ) else {
            return;
        };
        let first_attn = *model.layer_sets["attention_layers"]
            .members()
            .first()
            .unwrap();
        let last_attn = *model.layer_sets["attention_layers"]
            .members()
            .last()
            .unwrap();
        assert_ne!(first_attn, 0, "premise: layer 0 is not an attention block");
        let q_rows = vec![affine_row("backbone.layers.*.mixer.q_proj", 4, 64)];
        let ts = nemotron_fingerprint(arch, &model, &q_rows);
        let squash = ts.replace(' ', "");
        assert!(
            squash.contains(&format!(
                "\"backbone.layers.{last_attn}.mixer.q_proj.scales\""
            )),
            "the group-size probe reads the last attention layer's q_proj: {ts}"
        );
        assert!(
            squash.contains("\"backbone.embeddings.weight\"")
                && squash.contains(&format!("shape[1]=={}", 4096 * 4 / 32)),
            "the embedding table is gated packed at 4 bits: {ts}"
        );
        assert!(
            squash.contains("\"backbone.layers.87.mixer.switch_mlp.fc1.weight\"")
                && squash.contains(&format!("Some(&{})", 1024 * 4 / 32)),
            "the experts' input width is gated: {ts}"
        );
        assert!(
            squash.contains("\"backbone.layers.87.mixer.experts.0.up_proj.weight\"")
                && squash.contains("__EXPERT_INPUT_SEEN"),
            "the width gate falls through to the per-expert spellings (Nemotron-3 Super's MTP \
             sidecar ships `experts.<e>.up_proj`, no pre-stacked `switch_mlp`): {ts}"
        );
        assert!(
            !squash.contains("ships_packed_row"),
            "q_proj is packed, so its group-size probe is the positive sniff already"
        );

        // The dense base rejects an MLX checkpoint by the `.scales` marker, at the FIRST layer
        // that has the leaf.
        let dense = config_of(arch, "nemotron-3-super-120b-a12b");
        let manifest =
            crate::weights_manifest::load_or_empty(&arch_configs(arch)).expect("manifest");
        let ts =
            emit_fingerprint_check(&dense, &manifest, &[], None, &Storage::dense()).to_string();
        let marker = format!("layers.{first_attn}.");
        assert!(
            ts.contains("q_proj.scales") && ts.contains(&marker) && !ts.contains("layers.0."),
            "no format marker may probe the Mamba layer 0: {ts}"
        );
    }

    /// The Nemotron-3 Super head's config is its target's verbatim, so its own block schedule
    /// restores through its dir's per-stem override, all three facts at once: the target's
    /// `hybrid_override_pattern` replaced by the checkpoint's `mtp_hybrid_override_pattern`
    /// (`*E`, an attention layer then a LatentMoE one), the head's layer count as
    /// `num_hidden_layers` — the schedule's length must equal it while the sets derive, and
    /// the schema's replacing param reads the same value back from `mtp_num_hidden_layers`,
    /// so the post-schema comparison KEEPS the derived sets instead of dropping them as
    /// another model's — and the target's count preserved as `target_num_hidden_layers`
    /// (the head's KV pool is the target's; the gemma4-assistant override carries its
    /// target's the same way). Its probe then names the sidecar's own layout: bare
    /// per-layer names (the worker lends `mtp.*` under them), per-expert spelling included.
    ///
    /// The 120B is the head's one target: its lm_head read spans the target's own vocabulary
    /// (no qwen-style prefix constant), so a second target of a different vocabulary cannot
    /// share the head arch — the head-facts registration refuses variants that disagree on
    /// `lm_head_rows` — which is why the parity-tiny (512 tokens) declares no
    /// `mtp_num_hidden_layers` and compiles no head.
    #[test]
    fn the_nemotron_head_restores_its_own_schedule_through_its_override() {
        let stem = "nemotron-3-super-120b-a12b";
        let model = crate::config::load_head_file(
            &arch_configs("nemotron-h-latent").join(format!("{stem}.json")),
            &arch_configs("nemotron-h-mtp"),
        )
        .unwrap_or_else(|e| panic!("load {stem} as a head: {e}"));
        assert_eq!(model.bounds["num_hidden_layers"], 2);
        assert_eq!(model.bounds["target_num_hidden_layers"], 88);
        assert_eq!(
            model.layer_sets["attention_layers"].members(),
            &[0u64],
            "the head's schedule is `*E`"
        );
        assert_eq!(model.layer_sets["moe_layers"].members(), &[1u64]);
        assert!(
            model.layer_sets["mamba_layers"].members().is_empty()
                && model.layer_sets["mlp_layers"].members().is_empty()
        );
        let (program, fuf) = fuf_of("nemotron-h-mtp", &model);
        let probe = expert_input_probe(&program, &fuf, &model).expect("an ungated bank");
        assert_eq!(
            probe.tensors,
            vec![
                "layers.1.mixer.switch_mlp.fc1.weight",
                "layers.1.mixer.experts.0.fc1.weight",
                "layers.1.mixer.experts.0.up_proj.weight",
            ],
            "the head's MoE layer is layer 1, its tensors bare post-lend"
        );
    }

    /// An MLX per-module variant whose fingerprint leaf is DENSE (the experts-only parity map)
    /// skips the group-size probe, and then must positively see one of its tensors packed
    /// — else a dense checkpoint satisfies its width gate vacuously (`NoVariantMatched` is the
    /// right answer, not a loader failure).
    #[test]
    fn an_experts_only_per_module_variant_sniffs_its_packed_tensors_positively() {
        let arch = "nemotron-h";
        let Some(model) = variant_of(
            arch,
            "nemotron-3-nano-30b-a3b-parity-tiny",
            "mlx-affine-b4-g64-qembed",
        ) else {
            return;
        };
        let expert_rows = vec![affine_row("backbone.layers.1.mixer.switch_mlp.fc1", 4, 64)];
        let squash = nemotron_fingerprint(arch, &model, &expert_rows).replace(' ', "");
        assert!(
            squash.contains("ships_packed_row(__PACKED_ROWS)"),
            "{squash}"
        );
        assert!(
            !squash.contains("mixer.q_proj.scales\")"),
            "no group-size probe: {squash}"
        );
    }

    /// `packed_tensors_of` reports the width the load reads, so the fingerprint asserts only what
    /// the loader does: a router at its own width beside its banks', and no row for a bank whose
    /// experts are each their own.
    #[test]
    fn packed_tensors_of_reports_the_width_the_load_call_receives() {
        use crate::bundles::{BundleKind, BundleRole};
        use crate::quantization::Storage;
        use crate::stored::{Bank, BankLayout, BundleLoad, RoleLoad};
        let affine = |bits: u32| {
            Storage::instantiate(
                "mlx-affine",
                vec![("bits".into(), bits), ("group_size".into(), 64)],
            )
            .expect("an mlx-affine storage")
        };
        let bank = |stem: &str, role, leaf, storage| {
            RoleLoad::Bank(Bank {
                role,
                storage,
                layout: BankLayout::Stacked,
                stem: stem.to_string(),
                leaf,
                experts: 8,
                rows: 128,
                k: 128,
            })
        };
        // A quantized router and its pre-stacked bank, each at its own width.
        let stem = "model.layers.0.mlp.switch_mlp";
        let moe = FieldLoad::Bundle(BundleLoad {
            kind: BundleKind::RoutedExperts,
            roles: vec![
                RoleLoad::Dense {
                    role: BundleRole::Router,
                    path: "model.layers.0.mlp.gate".to_string(),
                    storage: affine(8),
                    rows: 8,
                    k: 128,
                },
                bank(stem, BundleRole::Gate, "gate_proj", affine(4)),
                bank(stem, BundleRole::Up, "up_proj", affine(4)),
                bank(stem, BundleRole::Down, "down_proj", affine(4)),
            ],
            family: format_ident!("Moe"),
        });
        assert_eq!(
            packed_tensors_of(&moe),
            vec![
                affine_row("model.layers.0.mlp.gate", 8, 64),
                affine_row(&format!("{stem}.gate_proj"), 4, 64),
                affine_row(&format!("{stem}.up_proj"), 4, 64),
                affine_row(&format!("{stem}.down_proj"), 4, 64),
            ],
            "the router gate carries its own width (8), NOT the experts' (4) — they are \
             different tensors at different widths",
        );

        // Nemotron-3-Super's 4/2 split bundle: its router is a bare parameter, claiming no
        // width, and its pre-stacked ungated experts are listed each at its own — the only rows
        // that separate the OptiQ variant from a uniform 4-bit one. A bank held per expert is
        // named per expert and lists no row.
        let stem = "backbone.layers.8.mixer.switch_mlp";
        let ungated = |layout: BankLayout| {
            let at = |role, leaf, bits| match bank(stem, role, leaf, affine(bits)) {
                RoleLoad::Bank(b) => RoleLoad::Bank(Bank {
                    layout: layout.clone(),
                    ..b
                }),
                other => other,
            };
            FieldLoad::Bundle(BundleLoad {
                kind: BundleKind::UngatedExperts,
                roles: vec![
                    RoleLoad::Dense {
                        role: BundleRole::CorrectedRouter,
                        path: "backbone.layers.8.mixer.gate".to_string(),
                        storage: Storage::dense(),
                        rows: 8,
                        k: 128,
                    },
                    RoleLoad::Tensor {
                        role: BundleRole::Correction,
                        path: "backbone.layers.8.mixer.gate.e_score_correction_bias".to_string(),
                        shape: vec![8],
                        read: scratchy_tensors::bundle_roles::TensorRead::F32,
                    },
                    at(BundleRole::Up, "fc1", 4),
                    at(BundleRole::Down, "fc2", 2),
                ],
                family: format_ident!("Moe"),
            })
        };
        assert_eq!(
            packed_tensors_of(&ungated(BankLayout::Stacked)),
            vec![
                affine_row(&format!("{stem}.fc1"), 4, 64),
                affine_row(&format!("{stem}.fc2"), 2, 64),
            ],
        );
        assert_eq!(
            packed_tensors_of(&ungated(BankLayout::PerExpert)),
            Vec::new()
        );

        let router_at = |storage| {
            FieldLoad::Bundle(crate::stored::BundleLoad {
                kind: crate::bundles::BundleKind::ScaledRouter,
                roles: vec![crate::stored::RoleLoad::Dense {
                    role: crate::bundles::BundleRole::Proj,
                    path: "model.layers.0.router.proj".to_string(),
                    storage,
                    rows: 128,
                    k: 2816,
                }],
                family: format_ident!("Router"),
            })
        };
        let router8 = crate::quantization::Storage::instantiate(
            "mlx-affine",
            vec![("bits".into(), 8), ("group_size".into(), 64)],
        )
        .expect("mlx-affine at 8 bits in groups of 64");
        let router = router_at(router8);
        assert_eq!(
            packed_tensors_of(&router),
            vec![affine_row("model.layers.0.router.proj", 8, 64)],
        );
        // A dense router (the fp8 26b's `ignore`d `router.proj`, verbatim
        // bf16) lists NOTHING — no fabricated width row, so the fingerprint's
        // positive sniff cannot demand `.scales` the checkpoint never ships.
        let dense_router = router_at(crate::quantization::Storage::dense());
        assert_eq!(packed_tensors_of(&dense_router), vec![]);

        let affine = crate::quantization::Storage::instantiate(
            "mlx-affine",
            vec![("bits".into(), 4), ("group_size".into(), 64)],
        )
        .expect("mlx-affine at 4 bits in groups of 64");
        let leaf = FieldLoad::Stored(Box::new(crate::stored::StoredLoad {
            storage: affine,
            source: crate::stored::StoredSource::Checkpoint(crate::stored::Checkpoint {
                prefixes: vec!["model.layers.0.self_attn.q_proj".to_string()],
                rows: 128,
                k: 128,
                bias: false,
            }),
        }));
        assert_eq!(
            packed_tensors_of(&leaf),
            vec![affine_row("model.layers.0.self_attn.q_proj", 4, 64)],
        );

        // gpt-oss's MXFP4 experts beside its MLX-affine router: each claims its own width, the
        // banks' codes E2M1 in groups of 32 under an E8M0 scale.
        let stem = "model.layers.0.mlp.experts";
        let mxfp4 = Storage::instantiate("mlx-mxfp4", Vec::new()).expect("an mlx-mxfp4 storage");
        let gptoss = FieldLoad::Bundle(BundleLoad {
            kind: BundleKind::BiasedExperts,
            roles: vec![
                RoleLoad::Dense {
                    role: BundleRole::GptOssRouter,
                    path: "model.layers.0.mlp.router".to_string(),
                    storage: Storage::instantiate(
                        "mlx-affine",
                        vec![("bits".into(), 8), ("group_size".into(), 64)],
                    )
                    .expect("an mlx-affine storage"),
                    rows: 8,
                    k: 128,
                },
                bank(stem, BundleRole::Gate, "gate_proj", mxfp4.clone()),
                bank(stem, BundleRole::Up, "up_proj", mxfp4.clone()),
                bank(stem, BundleRole::Down, "down_proj", mxfp4),
            ],
            family: format_ident!("Moe"),
        });
        assert_eq!(
            packed_tensors_of(&gptoss),
            [
                affine_row("model.layers.0.mlp.router", 8, 64),
                mxfp4_row(&format!("{stem}.gate_proj")),
                mxfp4_row(&format!("{stem}.up_proj")),
                mxfp4_row(&format!("{stem}.down_proj")),
            ],
        );

        // Nothing is claimed for a dense load.
        let dense = FieldLoad::Stored(Box::new(crate::stored::StoredLoad {
            storage: crate::quantization::Storage::dense(),
            source: crate::stored::StoredSource::Checkpoint(crate::stored::Checkpoint {
                prefixes: vec!["x".into()],
                rows: 8,
                k: 64,
                bias: false,
            }),
        }));
        assert!(packed_tensors_of(&dense).is_empty());

        // ⛔ EVERY row's stem is the weight's path, its tensors the stem at its suffixes. The
        // runtime matcher compares `{stem}.{codes}` against full tensor names, so a stem that
        // carried its codes suffix already would match nothing and the gate would go silently
        // dead — it fails open, so no test of the widths themselves would notice.
        for fl in [&moe, &router, &leaf, &gptoss] {
            for row in packed_tensors_of(fl) {
                assert!(
                    !row.stem.ends_with(&format!(".{}", row.width.codes)),
                    "row `{}` must name the weight, not its codes tensor",
                    row.stem,
                );
            }
        }
    }

    /// Compression keeps the table at one row per role when every layer agrees,
    /// and MUST fall back to concrete per-layer rows when they don't.
    ///
    /// ⛔ THE MLX MIXED/DYNAMIC (OptiQ) CASE. Those checkpoints give individual
    /// layers their own widths through the `per_module` map, so starring the
    /// layer index would claim layer 0's width for all of them — the exact kind
    /// of unbacked claim that makes a fingerprint false-reject. No OptiQ
    /// checkpoint is in tree today, which is why this is covered here rather
    /// than left to one.
    #[test]
    fn compression_stars_a_uniform_role_and_keeps_a_per_layer_one_concrete() {
        let uniform: Vec<PackedRow> = (0..3)
            .map(|l| affine_row(&format!("model.layers.{l}.self_attn.q_proj"), 4, 64))
            .collect();
        assert_eq!(
            compress_packed_rows(uniform),
            vec![affine_row("model.layers.*.self_attn.q_proj", 4, 64)],
            "a role every layer agrees on collapses to ONE starred row",
        );

        // Layer 1 is 8-bit (sensitivity-aware quant); 0 and 2 stay 4-bit.
        let mixed: Vec<PackedRow> = vec![
            affine_row("model.layers.0.self_attn.q_proj", 4, 64),
            affine_row("model.layers.1.self_attn.q_proj", 8, 64),
            affine_row("model.layers.2.self_attn.q_proj", 4, 64),
        ];
        let got = compress_packed_rows(mixed.clone());
        assert_eq!(
            got.len(),
            3,
            "a role whose width varies by layer must keep every concrete row — starring it \
             would claim one layer's width for all of them. Got: {got:?}",
        );
        for row in &mixed {
            assert!(got.contains(row), "missing {row:?} from {got:?}");
        }
        assert!(
            !got.iter().any(|r| r.stem.contains('*')),
            "no starred row may survive per-layer variation",
        );
    }

    /// The emitted gate calls the runtime helper with the collected rows. A
    /// variant with no packed tensors emits nothing at all.
    #[test]
    fn the_packed_width_gate_is_emitted_from_the_collected_rows() {
        let model = config_of("llama", "smollm2-135m");
        let manifest =
            crate::weights_manifest::load_or_empty(&arch_configs("llama")).expect("load manifest");

        let rows = vec![affine_row("model.layers.*.mlp.gate", 8, 64)];
        let ts =
            emit_fingerprint_check(&model, &manifest, &rows, None, &Storage::dense()).to_string();
        assert!(
            ts.contains("packed_widths_agree") && ts.contains("\"model.layers.*.mlp.gate\""),
            "the gate must pass the collected rows to the runtime helper, got:\n{ts}",
        );

        let ts_none =
            emit_fingerprint_check(&model, &manifest, &[], None, &Storage::dense()).to_string();
        assert!(
            !ts_none.contains("packed_widths_agree"),
            "a variant with no packed tensors must emit no width gate",
        );
    }

    /// The gate reads `hf.rope_theta` through `if let Some(..)`, so a caller
    /// that supplies nothing stays on the variant's baked value rather than
    /// being rejected: a `config.json` that declares no `rope_theta` keeps the
    /// variant's.
    #[test]
    fn the_theta_gate_is_permissive_when_the_caller_supplies_none() {
        let model = config_of("llama", "smollm2-135m");
        let manifest =
            crate::weights_manifest::load_or_empty(&arch_configs("llama")).expect("load manifest");
        let ts =
            emit_fingerprint_check(&model, &manifest, &[], None, &Storage::dense()).to_string();
        let gate = ts
            .split("rope_theta")
            .nth(1)
            .expect("smollm2-135m must gate on rope_theta");
        // `if let Some (theta) = hf . rope_theta && ..` — the `Some` binding is
        // what makes `None` fall through instead of rejecting.
        assert!(
            ts.contains("if let Some") && gate.contains("&&"),
            "the theta gate must be an `if let Some(..) = hf.rope_theta && ..` so a `None` \
             from the caller falls through, got:\n{ts}",
        );
    }

    /// The embed's packed-width literal the emitted fingerprint gates on,
    /// parsed back out of the token stream (same discipline as
    /// [`emitted_rope_theta`]: assert on what the generated code compares,
    /// not on our intent).
    fn emitted_embed_packed_width(model: &crate::config::ModelParams, arch: &str) -> Option<usize> {
        let manifest = crate::weights_manifest::load_or_empty(&arch_configs(arch))
            .expect("load weights manifest");
        let (program, fuf) = fuf_of(arch, model);
        let table = fingerprint_table_storage(&program, &fuf, &manifest);
        let ts = emit_fingerprint_check(model, &manifest, &[], None, &table).to_string();
        // `match gw . tensor_shape_any ("model.embed_tokens.weight") { ..
        // shape [0] == 201088usize && shape [1] == 360usize .. }`
        // — anchor on `[1]` so the `>= 2usize` rank check can't be
        // mistaken for the width literal.
        let tail = ts.split("model.embed_tokens.weight").nth(1)?;
        let after_idx1 = tail.split("[1]").nth(1)?;
        let lit: String = after_idx1
            .chars()
            .skip_while(|c| *c != '=')
            .skip_while(|c| *c == '=' || *c == ' ')
            .take_while(|c| c.is_ascii_digit())
            .collect();
        lit.parse().ok()
    }

    /// ⛔ gpt-oss's `attn4-router8` presets: the embed's packed width must
    /// come from the OVERRIDE, not the section default. The b2-attn4 preset
    /// declares a 2-bit expert default with `embed_tokens: 4`; hidden 2880
    /// packs to 2880*4/32 = 360 at 4-bit but 2880*2/32 = 180 at the default.
    /// A regression that ignores the embed override computes the 180 literal
    /// while the loader dequantizes 4-bit — the fingerprint then
    /// false-rejects every proper checkpoint (or worse, accepts at the
    /// wrong width if the shapes happened to agree).
    #[test]
    fn gpt_oss_attn4_preset_gates_the_embed_at_the_override_width() {
        let (Some(proper), Some(plain)) = (
            variant_of(
                "gpt-oss",
                "gpt-oss-120b",
                "mlx-affine-b2-g64-attn4-router8-qembed",
            ),
            variant_of("gpt-oss", "gpt-oss-120b", "mlx-affine-b2-g64-qembed"),
        ) else {
            return;
        };

        // Premise: both variants are the same model at the same group size —
        // they differ ONLY in the per-role bit map.
        assert_eq!(
            proper.bounds.get("hidden_size"),
            plain.bounds.get("hidden_size"),
            "premise broken: the two variants disagree on hidden_size",
        );
        let (Some(proper_q), Some(plain_q)) = (&proper.quantization, &plain.quantization) else {
            panic!("both variants are quantized");
        };
        assert_eq!(proper_q.default, plain_q.default);
        assert!(
            plain_q.overrides.is_empty() && !proper_q.overrides.is_empty(),
            "premise broken: the presets differ in more than their bit map",
        );

        let proper_w = emitted_embed_packed_width(&proper, "gpt-oss")
            .expect("the b2-attn4 variant must gate on the embed shape");
        let plain_w = emitted_embed_packed_width(&plain, "gpt-oss")
            .expect("the plain b2 variant must gate on the embed shape");
        assert_eq!(
            proper_w, 360,
            "the 4-bit embed override must pack 2880*4/32 = 360, got {proper_w}",
        );
        assert_eq!(
            plain_w, 180,
            "the plain b2 default must pack 2880*2/32 = 180, got {plain_w}",
        );
    }

    /// Build a minimal `Program` whose `WeightTable` carries one
    /// entry — `lm_head` — at WeightId(0). Other tests can intern
    /// additional weights to push `lm_head` off slot 0; this helper
    /// keeps the encoder/decoder layout test focused on what matters
    /// (the dotted weight name carried at the FUF terminal).
    fn layout_test_program(weight_paths: &[&[&str]]) -> crate::classified::Program {
        let mut weights = crate::classified::WeightTable::default();
        for path in weight_paths {
            let segments: Vec<String> = path.iter().map(|s| (*s).to_string()).collect();
            let _ = weights.intern_str(segments);
        }
        crate::classified::Program {
            statements: Vec::new(),
            locals: Default::default(),
            weights,
            reshape_targets: Default::default(),
            dim_casts: Default::default(),
            split_widths: Default::default(),
            prelude: crate::classified::Prelude::Decoder,
            decoder_safetensors_prefix: None,
            weight_leaf_renames: Vec::new(),
        }
    }

    fn shape_2d() -> Vec<crate::shape::Dim> {
        use crate::shape::Dim;
        vec![Dim::Lit(4), Dim::Lit(16)]
    }

    /// Decoder layout: FUF ends in `gemm(<tile>, lm_head)`.
    /// `backbone_layout` reports `Decoder` and the carried
    /// `(TileId, slot)` is the lm_head Gemm's hidden-state input.
    #[test]
    fn backbone_layout_recognizes_decoder_terminator() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::Storage;

        let program = layout_test_program(&[&["lm_head", "weight"]]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: std::sync::Arc::new(Storage::dense()),
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        match backbone_layout(&fuf, &program) {
            BackboneLayout::Decoder => {}
            BackboneLayout::Encoder => panic!("expected Decoder layout, got Encoder"),
        }
    }

    /// A decoder whose LOGITS GET POST-PROCESSED is still a decoder.
    ///
    /// granite divides logits by `logits_scaling` (terminal `Mul` with a
    /// scalar operand); gemma2/gemma-4 apply `final_logit_softcapping`
    /// (terminal `TanhSoftCap`); command-r has `logit_scale`. Reading any of
    /// them as an ENCODER bakes a logits width of `hidden_size`, and the
    /// argmax kernel then scans `hidden_size` of `vocab_size` logits — 2048
    /// of granite's 49155 — so greedy decode can only reach low-id tokens and
    /// emits `" * **P*h*o*t*o*s*y*n*t*h*e*"`. Sampling does not use that
    /// kernel, so this is invisible to any sampled test.
    #[test]
    fn backbone_layout_walks_past_logits_post_ops() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::Storage;

        // `embed -> gemm(_, lm_head) -> <post-ops...>` for each shape a real
        // arch produces. Every one must report Decoder with the Gemm's
        // hidden-state input as the backbone output.
        for (name, post) in [
            ("granite logits_scaling", vec![OpKind::Mul]),
            ("gemma final_logit_softcapping", vec![OpKind::TanhSoftCap]),
            ("softcap then scale", vec![OpKind::TanhSoftCap, OpKind::Mul]),
        ] {
            let program = layout_test_program(&[&["lm_head", "weight"]]);
            let mut nodes = vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: std::sync::Arc::new(Storage::dense()),
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ];
            for (k, op) in post.iter().enumerate() {
                let id = TileId(2 + k as u32);
                // A scalar `Mul` carries its constant as a bare Scalar input;
                // that is what distinguishes it from a tensor*tensor Mul.
                let mut inputs = vec![FufInput::Tile {
                    id: TileId(1 + k as u32),
                    slot: 0,
                }];
                if matches!(op, OpKind::Mul) {
                    inputs.push(FufInput::Scalar(0.125));
                }
                nodes.push(FufNode {
                    id,
                    op: *op,
                    inputs,
                    outputs: vec![shape_2d()],
                });
            }
            let fuf = Fuf { nodes };
            match backbone_layout(&fuf, &program) {
                BackboneLayout::Decoder => {}
                BackboneLayout::Encoder => {
                    panic!("{name}: a decoder with logits post-ops was read as an ENCODER")
                }
            }
        }
    }

    /// Encoder layout: FUF ends in something other than
    /// `gemm(_, lm_head)` (here a plain `Add` — same shape ModernBERT
    /// produces at the encoder output). `backbone_layout` returns
    /// `Encoder`; the FUF's terminal is itself the backbone output.
    #[test]
    fn backbone_layout_recognizes_encoder_terminator() {
        use crate::classified::{ExternKind, OpKind};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};

        let program = layout_test_program(&[]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Add,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        assert!(
            matches!(backbone_layout(&fuf, &program), BackboneLayout::Encoder),
            "FUF terminating in Add must classify as Encoder",
        );
    }

    /// Decoder terminator with a tp>1 AllGather appended after the
    /// lm_head Gemm. `backbone_layout` walks past the AllGather to
    /// find the underlying Gemm and reports `Decoder` with the right
    /// hidden-state input.
    #[test]
    fn backbone_layout_walks_past_allgather_to_decoder_gemm() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::Storage;

        let program = layout_test_program(&[&["lm_head", "weight"]]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: std::sync::Arc::new(Storage::dense()),
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(2),
                    op: OpKind::AllGather,
                    inputs: vec![FufInput::Tile {
                        id: TileId(1),
                        slot: 0,
                    }],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        match backbone_layout(&fuf, &program) {
            BackboneLayout::Decoder => {}
            BackboneLayout::Encoder => panic!("expected Decoder past AllGather"),
        }
    }

    /// Terminal Gemm whose second input is some non-`lm_head` weight
    /// (e.g. a plain `down_proj`) is NOT a decoder lm_head row —
    /// classify it as Encoder so the lowering doesn't try to split a
    /// nonexistent lm_head off.
    #[test]
    fn backbone_layout_non_lm_head_gemm_is_encoder() {
        use crate::classified::{ExternKind, OpKind, WeightId};
        use crate::fuf::{Fuf, FufInput, FufNode, TileId};
        use crate::quantization::Storage;

        let program = layout_test_program(&[&["mlp", "down_proj", "weight"]]);
        let fuf = Fuf {
            nodes: vec![
                FufNode {
                    id: TileId(0),
                    op: OpKind::Embed,
                    inputs: vec![FufInput::Extern {
                        kind: ExternKind::InputIds,
                        index: None,
                    }],
                    outputs: vec![shape_2d()],
                },
                FufNode {
                    id: TileId(1),
                    op: OpKind::Gemm,
                    inputs: vec![
                        FufInput::Tile {
                            id: TileId(0),
                            slot: 0,
                        },
                        FufInput::Weight {
                            id: WeightId(0),
                            index: None,
                            storage: std::sync::Arc::new(Storage::dense()),
                        },
                    ],
                    outputs: vec![shape_2d()],
                },
            ],
        };
        assert!(
            matches!(backbone_layout(&fuf, &program), BackboneLayout::Encoder),
            "Gemm whose 2nd input is not `lm_head` must classify as Encoder",
        );
    }
}
