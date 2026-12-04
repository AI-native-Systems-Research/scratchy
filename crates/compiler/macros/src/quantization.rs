// SPDX-License-Identifier: Apache-2.0
//! Parse `quantization_config` from HF `config.json` and resolve the
//! storage format of every weight the DSL references.
//!
//! Storage format is a property of the bits on disk — it's fixed by
//! the upstream HF repo and known at compile time from the model's
//! `config.json`. Compute kernels (marlin, cutlass_scaled_mm, ...)
//! are a separate decision the solver makes at solve time, over the
//! set of Impls whose `matches()` accept the source weights' storage
//! format. This module only handles the first half — what the
//! weights ARE.
//!
//! Today's coverage: `Dense` (no `quantization_config` present),
//! `Awq` (AutoAWQ's `quant_method: "awq"` shape), and `Gptq`
//! (GPTQ-for-LLMs / AutoGPTQ's `quant_method: "gptq"` shape). Both
//! honor `modules_to_not_convert`. FP8 / BnB / FP8-block land here
//! as they're wired up; each added variant must ship together with
//! its parser + per-format FieldLoad arm + at least one solver-
//! accepting Impl that emits the matching kernel call.

#![allow(dead_code)]

use crate::classified::{OpKind, Program, UnrollIndex, WeightId};
use crate::config::ModelParams;
use crate::fuf::{Fuf, FufInput};

/// How a single weight's bits are laid out on disk. Attached to
/// every `WeightId` via [`storage_format_for_weight`] once per
/// compiled model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StorageFormat {
    /// Raw bf16/fp16 matmul weights. No scales, no packing. The
    /// path every dense model takes today.
    Dense,
    /// AutoAWQ INT4 weights. Carries the config bits the loader
    /// and the kernel both need: `bits` (currently always 4 for
    /// AWQ-in-the-wild), `group_size` (scales per group-of-K
    /// rows), `zero_point` (has per-group zero points — false for
    /// symmetric), and the packing `version` (`Gemm` = AutoAWQ's
    /// default, `Gemv` = small-batch variant, `Marlin` = already
    /// repacked to marlin's tiled layout on disk).
    Awq {
        bits: u32,
        group_size: u32,
        zero_point: bool,
        version: AwqVersion,
    },
    /// GPTQ-for-LLMs / AutoGPTQ INT4 weights. `bits` (4 today for
    /// the scratchy path), `group_size` (scales per group-of-K rows,
    /// -1 → per-channel collapses to one group), `desc_act` (when
    /// `true`, the on-disk weights carry a `.g_idx` tensor encoding
    /// the activation-order permutation — the loader reads it and
    /// hands sort_indices to the Marlin repack kernel), `sym`
    /// (symmetric vs asymmetric quantization — AutoGPTQ's default
    /// is symmetric, in which case zero points are baked into the
    /// GPTQ uint4b8 scalar type and the `.qzeros` tensor is
    /// discarded at load).
    ///
    /// `layout` selects between AutoGPTQ's native on-disk layout
    /// (`.qweight [K/8, N]`, `.scales [num_groups, N]`) and
    /// compressed-tensors' repack (`.weight_packed [N, K/8]`,
    /// `.weight_scale [N, num_groups]`). Same uint4b8 bits either
    /// way; the difference is tensor names + axis order, which the
    /// loader transposes back to GPTQ-native before repack.
    Gptq {
        bits: u32,
        group_size: u32,
        desc_act: bool,
        sym: bool,
        layout: GptqLayout,
    },
    /// BitsAndBytes 4-bit weights — `.weight` is U8 packed nibbles
    /// with a sibling `.absmax` / `.quant_state.bitsandbytes__nf4` /
    /// `.nested_absmax` / `.nested_quant_map` metadata. `quant_type`
    /// picks the NF4 / FP4 LUT; `blocksize` is the default scale
    /// granularity (the actual blocksize is read from the per-tensor
    /// quant_state JSON at load time — this is the fallback when
    /// it's absent).
    Bnb4 {
        quant_type: BnbQuantType,
        blocksize: u32,
    },
    /// FP8 (E4M3) quantized weights — `.weight` is `float8_e4m3fn`
    /// `[N, K]` with a sibling `.weight_scale` (per-tensor `[1]`,
    /// per-channel `[N]` or `[N, 1]`, or per-block `[ceil(N/bn),
    /// ceil(K/bk)]` for blockwise). `scheme` selects how activation
    /// quantization happens at forward time; `block_size` picks
    /// per-tensor (`None`) vs. blockwise scales. Matches Python
    /// vLLM's `Fp8Config` / `Fp8LinearMethod`.
    Fp8 {
        scheme: Fp8ActivationScheme,
        /// `Some([bn, bk])` for blockwise (DeepSeek `[128, 128]`);
        /// `None` for per-tensor / per-channel scales.
        block_size: Option<[u32; 2]>,
    },
    /// GGML/GGUF block-quantized weights. The on-disk per-tensor
    /// dtype (Q4_0, Q4_K, Q8_0, Q6_K, …) is heterogeneous within a
    /// single GGUF — different linears can ship with different
    /// quants — and is stored in the `.gguf` file's per-tensor
    /// header rather than `config.json`. So this `StorageFormat`
    /// carries no fields: at compile time we only know "GGUF
    /// quantized, runtime-dispatched"; the actual per-weight dtype
    /// is read from the GGUF file at load time and stored in the
    /// `GgmlStorage` the `GpuWeights` hands out via
    /// `take_quantized_linear`. The runtime `GgmlLinear` kernel
    /// dispatcher already handles dtype variation.
    Ggml,
    /// An MLX storage format ([`scratchy_tensors::codes`]'s rows), at the code width and group
    /// the weight is written at. MLX-affine: the packed `<prefix>.weight` (`U32`, `[N, K·bits/32]`)
    /// beside per-group `<prefix>.scales` / `<prefix>.biases` in the checkpoint's scale dtype.
    /// MXFP4: `.weight` `U32` E2M1 codes (two a byte), `.scales` `U8` E8M0 exponents, no
    /// `.biases`, read on device as written (the exponent is a scale in the kernel).
    Mlx(scratchy_tensors::Codes),
    /// NVIDIA ModelOpt NVFP4 weights. `.weight` is `uint8` `[N, K/2]`
    /// (two packed E2M1 codes per byte: low nibble = even element,
    /// high nibble = odd; each nibble is bit3 = sign, bits0‑2 =
    /// magnitude index into `[0,0.5,1,1.5,2,3,4,6]`). `.weight_scale`
    /// is `float8_e4m3` `[N, K/group_size]` per-block scale (stored
    /// linear on disk — the CUTLASS swizzle is a post-load step we
    /// don't apply for dequant-on-read). `.weight_scale_2` is an
    /// `f32` per-tensor global scale. The load folds
    /// `f32(weight_scale)/weight_scale_2` into a single per-group F16
    /// scale (`Nvfp4Linear`), and the `qmv`/`qmm_t` kernels dequant on
    /// read — weight-only (activations stay bf16/f16). `group_size` is
    /// 16 for every ModelOpt NVFP4 checkpoint. Matches Python vLLM's
    /// `dequantize_to_dtype` (`nvfp4_emulation_utils.py`).
    Nvfp4 { group_size: u32 },
}

impl StorageFormat {
    /// The codes of an MLX storage; `None` for every other.
    pub const fn mlx(&self) -> Option<scratchy_tensors::Codes> {
        match *self {
            Self::Mlx(codes) => Some(codes),
            _ => None,
        }
    }

    /// The `(group_size, bits)` of MLX-affine storage; `None` for every other (another MLX
    /// format included).
    pub const fn affine(&self) -> Option<(u32, u32)> {
        match *self {
            Self::Mlx(codes) if codes.is_affine() => Some((codes.group(), codes.bits())),
            _ => None,
        }
    }
}

/// FP8 activation quantization scheme. Matches the runtime target's
/// `quant::Fp8ActivationScheme` one-for-one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8ActivationScheme {
    /// Per-token activation scale computed at forward time
    /// (`scaled_fp8_quant_dynamic`). Default on SM89+.
    Dynamic,
    /// Pre-calibrated per-tensor `input_scale` baked into the
    /// checkpoint (`scaled_fp8_quant_static`).
    Static,
}

/// GPTQ on-disk layout — decides which tensor names + axis order the
/// loader reads, and which fingerprint variant the compiled code
/// sniffs at runtime.
///
/// Both layouts hold the same INT4 packing (uint4b8 for symmetric).
/// `Qweight` is AutoGPTQ's native format. `WeightPacked` is Neural
/// Magic / RedHatAI's compressed-tensors repack — same bits, shapes
/// transposed to `[N, K/8]` / `[N, num_groups]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptqLayout {
    /// AutoGPTQ native: `.qweight` at `[K/8, N]`, `.scales` at
    /// `[num_groups, N]`, optional `.qzeros` (consumed+discarded for
    /// symmetric), optional `.g_idx` (for `desc_act`).
    Qweight,
    /// compressed-tensors: `.weight_packed` at `[N, K/8]`,
    /// `.weight_scale` at `[N, num_groups]`, transposed before
    /// `gptq_repack_into` so the downstream kernel call is identical.
    /// CT doesn't emit `.g_idx` (it doesn't use activation ordering).
    WeightPacked,
}

/// AutoAWQ's on-disk weight packing. The loader's repack behavior
/// depends on this — `Gemm`/`Gemv` need a runtime repack to
/// marlin's layout before a marlin kernel can consume them;
/// `Marlin` means the repack was done upstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AwqVersion {
    Gemm,
    Gemv,
    Marlin,
}

/// BitsAndBytes 4-bit code table. NF4 = 16 quantiles of N(0,1)
/// rescaled to [-1, 1]; FP4 = E2M1 float values. Picked at macro-
/// expansion time from `bnb_4bit_quant_type` and folded into the
/// `Weights::load` prelude's `upload_bnb_code` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BnbQuantType {
    NF4,
    FP4,
}

/// Top-level `quantization_config` section of HF's `config.json`,
/// when present.
#[derive(Clone, Debug)]
pub struct QuantizationConfig {
    pub method: QuantMethod,
    /// Each entry that names a weight keeps it in `StorageFormat::Dense`
    /// ([`IgnoreEntry::names`]). HF's canonical use: `["lm_head"]` to
    /// leave the tied or untied output projection unquantized.
    pub modules_to_not_convert: Vec<IgnoreEntry>,
    /// Whether the checkpoint quantizes its KV cache ([`KvCacheScheme`]).
    pub kv_cache_scheme: KvCacheScheme,
}

/// One entry of a checkpoint's list of unquantized modules (`modules_to_not_convert`, `ignore`,
/// `exclude_modules`), as the checkpoint spells it. [`Self::parse`] is the only way to build one.
#[derive(Clone, Debug)]
pub struct IgnoreEntry(IgnoreKind);

#[derive(Clone, Debug)]
enum IgnoreKind {
    /// A module name: `lm_head`, `router.proj`, or a whole checkpoint module path.
    Plain(String),
    /// A compressed-tensors `re:<pattern>` entry, its pattern compiled at load (`^(?:<pattern>)`).
    Regex { spelled: String, re: regex::Regex },
}

impl IgnoreEntry {
    /// The entry the checkpoint spells `spelled`; a `re:` entry whose pattern does not compile is
    /// a load error naming it.
    pub fn parse(spelled: &str) -> Result<Self, ParseError> {
        let Some(pattern) = spelled.strip_prefix("re:") else {
            return Ok(Self(IgnoreKind::Plain(spelled.to_string())));
        };
        // Python's `re.match`: anchored at the start only.
        match regex::Regex::new(&format!("^(?:{pattern})")) {
            Ok(re) => Ok(Self(IgnoreKind::Regex {
                spelled: spelled.to_string(),
                re,
            })),
            Err(error) => Err(ParseError::BadIgnorePattern {
                entry: spelled.to_string(),
                error,
            }),
        }
    }

    /// Whether this entry names a weight, given its dotted DSL path and its checkpoint `module`
    /// path (as the compiled loader reads it, without `.weight`):
    /// - a plain entry by suffix of the dotted path (`lm_head`, `router.proj`), or as
    ///   compressed-tensors names a module, its whole path;
    /// - a `re:<pattern>` entry as compressed-tensors matches one, `re.match` over the module path.
    ///
    /// A module path the loader reads under another spelling (`SAFETENSORS_PREFIX_ALIASES`) is
    /// named by either, so a checkpoint's entry names the module whichever spelling the variant
    /// bakes.
    pub fn names(&self, dotted: &str, module: impl FnOnce() -> String) -> bool {
        if let IgnoreKind::Plain(name) = &self.0
            && dotted.ends_with(name.as_str())
        {
            return true;
        }
        let module = module();
        let names = |path: &str| match &self.0 {
            IgnoreKind::Plain(name) => path == name,
            IgnoreKind::Regex { re, .. } => re.is_match(path),
        };
        names(&module)
            || (scratchy_tensors::SAFETENSORS_PREFIX_ALIASES.iter()).any(|&(on_disk, read_as)| {
                (module.strip_prefix(read_as))
                    .is_some_and(|rest| names(&format!("{on_disk}{rest}")))
            })
    }
}

/// An entry is the checkpoint's spelling of it.
impl PartialEq<String> for IgnoreEntry {
    fn eq(&self, other: &String) -> bool {
        match &self.0 {
            IgnoreKind::Plain(spelled) | IgnoreKind::Regex { spelled, .. } => spelled == other,
        }
    }
}

/// ⭐ THE CHECKPOINT'S KV CACHE SCHEME — compressed-tensors' `quantization_config.kv_cache_scheme`,
/// read as vLLM reads it (`config.get("kv_cache_scheme")`, `compressed_tensors.py:262`): absent or
/// `null` is `Absent`; an object is `Stated`, a per-tensor (k, v) scale pair per layer whose values
/// the checkpoint's tensors hold (`….self_attn.{k,v}_scale`, vLLM's `maybe_remap_kv_scale_name`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheScheme {
    Absent,
    Stated,
}

/// The parsed `quant_method` discriminator. One variant per HF-
/// supported method we handle; unknown methods produce
/// [`ParseError::UnsupportedMethod`] so new formats don't silently
/// degrade to `Dense`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantMethod {
    Awq {
        bits: u32,
        group_size: u32,
        zero_point: bool,
        version: AwqVersion,
    },
    Gptq {
        bits: u32,
        group_size: u32,
        desc_act: bool,
        sym: bool,
        layout: GptqLayout,
    },
    Bnb4 {
        quant_type: BnbQuantType,
        blocksize: u32,
    },
    Fp8 {
        scheme: Fp8ActivationScheme,
        block_size: Option<[u32; 2]>,
    },
    /// GGML/GGUF block-quantized weights. No knobs at compile time —
    /// per-tensor dtype is read from the GGUF file at load time.
    Ggml,
    /// MLX-native affine INT4 quantization. MLX-format `config.json`
    /// has no `quant_method` field — the parser detects this method
    /// via the absence of `quant_method` plus presence of `bits` +
    /// `group_size` directly under `quantization_config` (or the
    /// alternative top-level `quantization` key MLX also writes).
    ///
    /// `quantize_embed` distinguishes two `mlx_lm.convert` conventions
    /// for `tie_word_embeddings: false` checkpoints:
    ///   * `false` (default, `mlx-affine-b<bits>-g<gs>` preset) —
    ///     older convert behavior: `embed_tokens` is kept dense F16
    ///     `[vocab, hidden]`, only `lm_head` + transformer linears
    ///     are quantized. Verified against
    ///     `mlx-community/Meta-Llama-3-8B-Instruct-4bit`.
    ///   * `true` (`mlx-affine-b<bits>-g<gs>-qembed` preset) —
    ///     newer convert behavior: `embed_tokens` is also quantized
    ///     to the full affine triple `[vocab, ceil(hidden*bits/32)]`
    ///     U32 + `.scales`/`.biases` F16. Verified against
    ///     `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`.
    ///
    /// When `tie_word_embeddings: true`, the embed always ships
    /// quantized (because it's the same tensor as the quantized
    /// lm_head) and this flag has no effect.
    Mlx {
        /// The section default's storage: MLX-affine at its `bits` and `group_size`, or another
        /// MLX format (`mode: "mxfp4"`, whose expert banks a map leaves unlisted are stored at
        /// it).
        codes: scratchy_tensors::Codes,
        quantize_embed: bool,
        /// Per-weight-path bit-width overrides keyed by dotted-path
        /// SUFFIX (e.g. `"mlp.gate_proj"` → 8). Sorted for determinism.
        /// Gemma4-12B ships its MLP projections at 8-bit g64 while the
        /// attention projections + embed stay 4-bit; encoded in the
        /// `mlx-affine-b4-g64-mlp8` preset's `bits_overrides` map.
        /// Empty for every uniform-bits checkpoint. Each override is the section's storage at
        /// its own width (an MLX-affine section's: another format's section has none).
        bits_overrides: Vec<(String, scratchy_tensors::Codes)>,
        /// MLX-native *mixed / dynamic* quantization: the `quantization`
        /// dict carries a per-MODULE entry keyed by the exact on-disk
        /// path (`language_model.model.layers.22.self_attn.q_proj`) whose
        /// value is that module's own `{bits, group_size}`. Different
        /// numbered layers get different bit-widths (OptiQ / DWQ
        /// sensitivity-aware quant: sensitive layers → 8-bit, robust →
        /// 4-bit). Sorted by key for determinism.
        ///
        /// When non-empty, membership is authoritative: a weight is
        /// quantized IFF its on-disk key appears here (verified 1:1
        /// against `.scales` tensors on `gemma-4-26B-A4B-it-OptiQ-4bit`);
        /// absent weights (norms, unlisted towers) stay `Dense`. Empty
        /// for uniform / suffix-preset checkpoints, which keep the
        /// `bits` + `bits_overrides` path. Each entry is MLX-affine, at its own width and group.
        per_module: Vec<(String, scratchy_tensors::Codes)>,
    },
    /// NVIDIA ModelOpt NVFP4. Detected via `quant_method: "modelopt"`
    /// (or no `quant_method` in a standalone `hf_quant_config.json`)
    /// with a `quant_algo` containing `"NVFP4"`. `group_size` is read
    /// from the config (default 16). Weight-only dequant-on-read on the
    /// device; embeddings + `lm_head` stay dense (ModelOpt keeps them
    /// high precision and usually lists `lm_head` in `exclude_modules`).
    Nvfp4 { group_size: u32 },
}

impl QuantMethod {
    /// Whether two parsed methods describe the SAME on-disk storage format —
    /// i.e. whether the kernel selected for `self` can read a checkpoint
    /// declaring `other` at all.
    ///
    /// Same variant, plus the fields that decide tensor layout: bit-width,
    /// group size, activation scheme, code table. Deliberately ignores
    /// per-checkpoint bookkeeping that varies model to model without changing
    /// the FORMAT — `Affine`'s `bits_overrides`/`per_module` (per-layer OptiQ
    /// overrides are a property of one specific checkpoint, not of "is this
    /// 4-bit MLX-affine at all") and `quantize_embed` (an embed-tying detail,
    /// not a storage difference) — and `Awq`'s `zero_point`/`version`, which
    /// the loader repacks rather than rejects.
    ///
    /// The caller is the build-time completion registry
    /// (`crates/models/arch/hf_registry_build.rs`), which needs to split
    /// buckets the Hub's own tags cannot: a `filter=mlx` search returns 4-, 6-
    /// and 8-bit repos indiscriminately, and a compiled `mlx-affine-b4-g64`
    /// preset can load exactly one of those.
    pub fn same_storage_format(&self, other: &Self) -> bool {
        use QuantMethod::*;
        match (self, other) {
            (
                Awq {
                    bits: b1,
                    group_size: g1,
                    ..
                },
                Awq {
                    bits: b2,
                    group_size: g2,
                    ..
                },
            ) => b1 == b2 && g1 == g2,
            (
                Gptq {
                    bits: b1,
                    group_size: g1,
                    sym: s1,
                    ..
                },
                Gptq {
                    bits: b2,
                    group_size: g2,
                    sym: s2,
                    ..
                },
            ) => b1 == b2 && g1 == g2 && s1 == s2,
            (Bnb4 { quant_type: t1, .. }, Bnb4 { quant_type: t2, .. }) => t1 == t2,
            (Fp8 { scheme: s1, .. }, Fp8 { scheme: s2, .. }) => s1 == s2,
            (Ggml, Ggml) => true,
            (Mlx { codes: c1, .. }, Mlx { codes: c2, .. }) => c1 == c2,
            (Nvfp4 { group_size: g1 }, Nvfp4 { group_size: g2 }) => g1 == g2,
            _ => false,
        }
    }
}

/// Errors from [`QuantizationConfig::parse`]. All variants preserve
/// enough context to tell the user which field of which config was
/// malformed — surfaces as a `compile_error!` via
/// [`syn::Error`] in the macro drive.
#[derive(Debug)]
pub enum ParseError {
    /// `quantization_config` was present but not a JSON object.
    NotAnObject,
    /// `quant_method` missing or not a string.
    MissingMethod,
    /// `quant_method` value isn't one we understand. Lists the
    /// method we saw — "gptq", "fp8", "bitsandbytes", etc. — so
    /// the user can see what needs to be wired up next.
    UnsupportedMethod(String),
    /// A required numeric field (`bits`, `group_size`) was missing
    /// or out of range.
    BadField {
        field: &'static str,
        reason: &'static str,
    },
    /// An `ignore` entry spelled `re:<pattern>` whose pattern does not compile.
    BadIgnorePattern { entry: String, error: regex::Error },
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAnObject => write!(f, "`quantization_config` is not an object"),
            Self::MissingMethod => {
                write!(
                    f,
                    "`quantization_config.quant_method` missing or not a string"
                )
            }
            Self::UnsupportedMethod(m) => write!(
                f,
                "`quantization_config.quant_method = \"{m}\"` not yet supported by scratchy-forward-compiler",
            ),
            Self::BadField { field, reason } => {
                write!(f, "`quantization_config.{field}`: {reason}")
            }
            Self::BadIgnorePattern { entry, error } => {
                write!(
                    f,
                    "`quantization_config.ignore` entry `{entry}` is not a valid regex: {error}"
                )
            }
        }
    }
}

impl std::error::Error for ParseError {}

impl QuantizationConfig {
    /// Parse the `quantization_config` subobject. Returns `Ok(None)`
    /// when the key is absent (the model is plain dense); `Ok(Some)`
    /// on a recognized method; `Err` on a present-but-malformed or
    /// not-yet-supported config.
    pub fn parse(root: &serde_json::Value) -> Result<Option<Self>, ParseError> {
        // MLX-format checkpoints write the same payload under both
        // `quantization_config` (HF-canonical) and `quantization`
        // (MLX-only) — accept either. HF-transformers checkpoints
        // only write `quantization_config`.
        let qc_value = root
            .get("quantization_config")
            .or_else(|| root.get("quantization"));
        let Some(qc) = qc_value else {
            return Ok(None);
        };
        let obj = qc.as_object().ok_or(ParseError::NotAnObject)?;

        // HF-canonical configs carry `quant_method`; MLX-affine
        // checkpoints have no `quant_method`, just `{bits,
        // group_size}` at the root of the section. Distinguish on
        // presence of `quant_method` first; fall through to MLX-
        // affine only when neither path matches.
        let method = if let Some(method_str) = obj.get("quant_method").and_then(|v| v.as_str()) {
            match method_str {
                "awq" => parse_awq(obj)?,
                "gptq" => parse_gptq(obj)?,
                "compressed-tensors" => parse_compressed_tensors(obj)?,
                "bitsandbytes" => parse_bitsandbytes(obj)?,
                "fp8" => parse_fp8(obj)?,
                // ModelOpt NVFP4 (and its `modelopt_fp4` / bare `nvfp4`
                // aliases). The `quant_algo` discriminator distinguishes
                // NVFP4 from ModelOpt FP8 — `parse_nvfp4` rejects the
                // latter so it doesn't silently degrade.
                "modelopt" | "modelopt_fp4" | "nvfp4" => parse_nvfp4(obj)?,
                // GGML/GGUF block-quantized — no compile-time knobs.
                "ggml" | "gguf" => QuantMethod::Ggml,
                other => return Err(ParseError::UnsupportedMethod(other.to_string())),
            }
        } else if obj.contains_key("quant_algo")
            || obj
                .get("quantization")
                .and_then(|q| q.get("quant_algo"))
                .is_some()
        {
            // ModelOpt ships a standalone `hf_quant_config.json` whose
            // `quantization` subobject carries `quant_algo` with no
            // `quant_method` field. Route it to the NVFP4 parser.
            parse_nvfp4(obj)?
        } else if obj.contains_key("bits") && obj.contains_key("group_size") {
            parse_affine_no_method(obj)?
        } else {
            return Err(ParseError::MissingMethod);
        };

        // AWQ/GPTQ carry `modules_to_not_convert`; compressed-tensors
        // carries the same list under `ignore`; ModelOpt NVFP4 uses
        // `exclude_modules`, possibly nested under `quantization`. Accept
        // whichever the upstream repo shipped.
        let modules_to_not_convert = obj
            .get("modules_to_not_convert")
            .or_else(|| obj.get("ignore"))
            .or_else(|| obj.get("exclude_modules"))
            .or_else(|| {
                obj.get("quantization")
                    .and_then(|q| q.get("exclude_modules"))
            })
            .and_then(|v| v.as_array())
            .map(|arr| {
                (arr.iter())
                    .filter_map(|v| v.as_str().map(IgnoreEntry::parse))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();

        let kv_cache_scheme = match obj.get("kv_cache_scheme") {
            None | Some(serde_json::Value::Null) => KvCacheScheme::Absent,
            Some(serde_json::Value::Object(_)) => KvCacheScheme::Stated,
            Some(_) => {
                return Err(ParseError::BadField {
                    field: "kv_cache_scheme",
                    reason: "neither null nor an object",
                });
            }
        };
        Ok(Some(Self {
            method,
            modules_to_not_convert,
            kv_cache_scheme,
        }))
    }
}

/// Parse the MLX-native affine quantization payload — `{bits,
/// group_size}` directly under `quantization_config` (or
/// `quantization`), with no `quant_method` field. MLX writes this
/// shape on every `mlx-community/*-4bit` repo on HF.
fn parse_affine_no_method(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<QuantMethod, ParseError> {
    let codes = mlx_section_codes(obj)?;
    parse_affine_rest(obj, codes)
}

/// An MLX section's own storage: its `mode` (MLX-affine when absent), `bits` and `group_size`,
/// one of the [`scratchy_tensors::codes`] rows.
fn mlx_section_codes(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<scratchy_tensors::Codes, ParseError> {
    let (bits, group_size) = affine_section_codes(obj)?;
    let mode = (obj.get("mode").and_then(|v| v.as_str())).unwrap_or("affine");
    scratchy_tensors::Codes::from_mlx(mode, bits, group_size).ok_or(ParseError::BadField {
        field: "mode",
        reason: "an MLX section's mode must be `affine` (bits 2, 3, 4 or 8; group 32, 64 or \
                 128) or `mxfp4` (bits 4, group 32)",
    })
}

impl QuantizationConfig {
    /// The quantization of the multi-token-prediction head a target ships in a sidecar file, as
    /// the target's config states it (`mtplx_mtp_quantization`, OptiQ's convention: the sidecar's
    /// every quantized weight at its `{bits, group_size}`, MLX-affine). The head's own weights are
    /// stored at these codes; the weights its target lends it at the target's
    /// (`ModelParams::lent_quantization`).
    pub fn parse_sidecar(section: &serde_json::Value) -> Result<Self, ParseError> {
        let obj = section.as_object().ok_or(ParseError::NotAnObject)?;
        let codes = mlx_section_codes(obj)?;
        Ok(Self {
            method: QuantMethod::Mlx {
                codes,
                quantize_embed: false,
                bits_overrides: Vec::new(),
                per_module: Vec::new(),
            },
            modules_to_not_convert: Vec::new(),
            kv_cache_scheme: KvCacheScheme::Absent,
        })
    }
}

/// An MLX section's `(bits, group_size)`, as written; [`mlx_section_codes`] reads them as a
/// storage format's.
fn affine_section_codes(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<(u32, u32), ParseError> {
    let bits = obj
        .get("bits")
        .and_then(|v| v.as_u64())
        .ok_or(ParseError::BadField {
            field: "bits",
            reason: "missing or not a u64",
        })? as u32;
    let group_size = obj
        .get("group_size")
        .and_then(|v| v.as_u64())
        .ok_or(ParseError::BadField {
            field: "group_size",
            reason: "missing or not a u64",
        })? as u32;
    Ok((bits, group_size))
}

/// The rest of an MLX section past its own codes: its suffix overrides, its per-module map and
/// whether it quantizes the embedding. Overrides and per-module entries are MLX-affine (an entry
/// naming any other `mode` is refused); a section whose default is another format states none of
/// its own overrides.
fn parse_affine_rest(
    obj: &serde_json::Map<String, serde_json::Value>,
    codes: scratchy_tensors::Codes,
) -> Result<QuantMethod, ParseError> {
    let group_size = codes.group();
    if !codes.is_affine() && obj.contains_key("bits_overrides") {
        return Err(ParseError::BadField {
            field: "bits_overrides",
            reason: "suffix overrides are MLX-affine widths: a section of another format has none",
        });
    }
    // Optional per-path-suffix bit-width overrides (preset-owned shape,
    // `bits_overrides: { "mlp.gate_proj": 8, ... }`). Gemma4-12B ships
    // 8-bit MLP projections alongside the 4-bit default; gpt-oss's
    // proper low-bit recipes widen attention/embed/lm_head to 4 and the
    // router to 8 over a 2/3-bit expert default. Any affine width the
    // section default takes is a valid override (an entry equal to the
    // default is a pointless no-op, but harmless).
    let mut bits_overrides: Vec<(String, scratchy_tensors::Codes)> = Vec::new();
    if let Some(ov) = obj.get("bits_overrides") {
        let map = ov.as_object().ok_or(ParseError::BadField {
            field: "bits_overrides",
            reason: "must be an object of path-suffix -> bits",
        })?;
        for (k, v) in map {
            let b = v.as_u64().ok_or(ParseError::BadField {
                field: "bits_overrides",
                reason: "override bits must be a u64",
            })? as u32;
            let at =
                scratchy_tensors::Codes::affine(b, group_size).ok_or(ParseError::BadField {
                    field: "bits_overrides",
                    reason: "an override is MLX-affine at bits 2, 3, 4 or 8",
                })?;
            bits_overrides.push((k.clone(), at));
        }
        bits_overrides.sort();
    }
    // MLX-native mixed / dynamic quantization (OptiQ, DWQ, any
    // `mlx.nn.quantize(..., class_predicate=...)` convert): the section
    // carries a per-MODULE entry keyed by the exact on-disk path
    // (`language_model.model.layers.22.self_attn.q_proj`) whose value is
    // an object with that module's own `{bits, group_size}`. A `false`
    // value means "left dense" — but so does absence, so we drop it. The
    // scalar keys (`bits`, `group_size`, `mode`, `bits_overrides`,
    // `quant_embed`) are the section's own config, not modules.
    let mut per_module: Vec<(String, scratchy_tensors::Codes)> = Vec::new();
    for (key, val) in obj {
        if matches!(
            key.as_str(),
            "bits" | "group_size" | "mode" | "bits_overrides" | "quant_embed"
        ) {
            continue;
        }
        let Some(entry) = val.as_object() else {
            // `false` (module explicitly left dense) or any non-object:
            // treated as dense, same as absence. Non-bool scalars are an
            // unexpected shape — reject so a schema drift surfaces.
            if val.is_boolean() {
                continue;
            }
            return Err(ParseError::BadField {
                field: "quantization.<module>",
                reason: "per-module quant entry must be an object {bits, group_size} or false",
            });
        };
        // Per-module fields default to the section-level bits/group_size
        // when omitted (MLX's convention for "quantize with the default").
        let mb = entry
            .get("bits")
            .and_then(|v| v.as_u64())
            .unwrap_or(codes.bits() as u64) as u32;
        let mg = entry
            .get("group_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(group_size as u64) as u32;
        // An entry is at the section's mode unless it names its own; only MLX-affine entries
        // are read per module.
        let mode = (entry.get("mode").and_then(|v| v.as_str())).unwrap_or(codes.format().mode());
        if mode != scratchy_tensors::CodesFormat::Affine.mode() {
            return Err(ParseError::BadField {
                field: "quantization.<module>.mode",
                reason: "a per-module entry is MLX-affine",
            });
        }
        let at = scratchy_tensors::Codes::affine(mb, mg).ok_or_else(|| {
            match scratchy_tensors::CodesFormat::Affine.takes_bits(mb) {
                false => ParseError::BadField {
                    field: "quantization.<module>.bits",
                    reason: "per-module MLX-affine bits must be 2, 3, 4 or 8",
                },
                true => ParseError::BadField {
                    field: "quantization.<module>.group_size",
                    reason: "per-module MLX-affine group_size must be ∈ {32, 64, 128}",
                },
            }
        })?;
        per_module.push((key.clone(), at));
    }
    per_module.sort();

    // Optional discriminator emitted by the
    // `mlx-affine-b<bits>-g<gs>-qembed` preset. Default false — the
    // original preset shape (embed_tokens dense F16 on untied
    // checkpoints, e.g. Llama-3-8B-4bit) keeps the prior default.
    let quantize_embed = obj
        .get("quant_embed")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    Ok(QuantMethod::Mlx {
        codes,
        quantize_embed,
        bits_overrides,
        per_module,
    })
}

/// Parse a ModelOpt NVFP4 `quantization_config` / `hf_quant_config.json`
/// payload. The discriminating field is `quant_algo`, which lives either
/// directly under the section or nested under a `quantization` subobject
/// (ModelOpt's standalone-file shape). We require it to contain `"NVFP4"`;
/// a ModelOpt FP8 checkpoint (`quant_algo: "FP8"`) is a different path and
/// is rejected here rather than silently mishandled. `group_size` defaults
/// to 16 — the value every ModelOpt NVFP4 checkpoint ships.
fn parse_nvfp4(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<QuantMethod, ParseError> {
    // `quant_algo` may be top-level or nested under `quantization`.
    let nested = obj.get("quantization").and_then(|q| q.as_object());
    let lookup = |key: &str| -> Option<&serde_json::Value> {
        obj.get(key).or_else(|| nested.and_then(|n| n.get(key)))
    };

    let quant_algo = lookup("quant_algo")
        .and_then(|v| v.as_str())
        .ok_or(ParseError::BadField {
            field: "quant_algo",
            reason: "missing or not a string",
        })?;
    if !quant_algo.to_uppercase().contains("NVFP4") {
        return Err(ParseError::BadField {
            field: "quant_algo",
            reason: "scratchy NVFP4 path only handles `NVFP4` quant_algo (ModelOpt FP8 unsupported)",
        });
    }

    let group_size = lookup("group_size").and_then(|v| v.as_u64()).unwrap_or(16) as u32;
    if group_size == 0 {
        return Err(ParseError::BadField {
            field: "group_size",
            reason: "must be > 0",
        });
    }

    Ok(QuantMethod::Nvfp4 { group_size })
}

fn parse_awq(obj: &serde_json::Map<String, serde_json::Value>) -> Result<QuantMethod, ParseError> {
    let bits = obj
        .get("bits")
        .and_then(|v| v.as_u64())
        .ok_or(ParseError::BadField {
            field: "bits",
            reason: "missing or not a u64",
        })? as u32;
    if bits != 4 {
        return Err(ParseError::BadField {
            field: "bits",
            reason: "AWQ scratchy path only handles 4-bit today",
        });
    }
    let group_size = obj
        .get("group_size")
        .and_then(|v| v.as_u64())
        .ok_or(ParseError::BadField {
            field: "group_size",
            reason: "missing or not a u64",
        })? as u32;
    if group_size == 0 {
        return Err(ParseError::BadField {
            field: "group_size",
            reason: "must be > 0",
        });
    }
    // `zero_point` defaults to `true` in AutoAWQ when unspecified.
    let zero_point = obj
        .get("zero_point")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let version = match obj
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("gemm")
    {
        "gemm" => AwqVersion::Gemm,
        "gemv" => AwqVersion::Gemv,
        "marlin" => AwqVersion::Marlin,
        other => {
            return Err(ParseError::BadField {
                field: "version",
                reason: match other {
                    "gemm" | "gemv" | "marlin" => unreachable!(),
                    _ => "unrecognized AWQ version (want gemm / gemv / marlin)",
                },
            });
        }
    };
    Ok(QuantMethod::Awq {
        bits,
        group_size,
        zero_point,
        version,
    })
}

fn parse_gptq(obj: &serde_json::Map<String, serde_json::Value>) -> Result<QuantMethod, ParseError> {
    let bits = obj
        .get("bits")
        .and_then(|v| v.as_u64())
        .ok_or(ParseError::BadField {
            field: "bits",
            reason: "missing or not a u64",
        })? as u32;
    if bits != 4 {
        return Err(ParseError::BadField {
            field: "bits",
            reason: "GPTQ scratchy path only handles 4-bit today",
        });
    }
    // `group_size` in AutoGPTQ is i64: positive integer for grouped, -1
    // for per-channel. The Marlin kernel collapses per-channel to a
    // single group internally; accept and pass through as 0 so the
    // loader routes it through `scale_perm_single`.
    let group_size_i64 =
        obj.get("group_size")
            .and_then(|v| v.as_i64())
            .ok_or(ParseError::BadField {
                field: "group_size",
                reason: "missing or not an i64",
            })?;
    let group_size: u32 = match group_size_i64 {
        -1 => 0,
        n if n > 0 => n as u32,
        _ => {
            return Err(ParseError::BadField {
                field: "group_size",
                reason: "must be -1 (per-channel) or > 0",
            });
        }
    };
    let desc_act = obj
        .get("desc_act")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    // AutoGPTQ defaults `sym` to `true`. When symmetric, zero points are
    // baked into Marlin's `uint4b8` scalar type and the on-disk `.qzeros`
    // tensor is consumed and discarded at load.
    let sym = obj.get("sym").and_then(|v| v.as_bool()).unwrap_or(true);
    Ok(QuantMethod::Gptq {
        bits,
        group_size,
        desc_act,
        sym,
        layout: GptqLayout::Qweight,
    })
}

/// Parse `quantization_config.quant_method == "compressed-tensors"`.
///
/// Neural Magic / RedHatAI's compressed-tensors format is a union of
/// several storage formats selected by the tuple
/// `(config_groups[*].weights.type, num_bits)`. Today scratchy handles
/// only the INT4 group (`"int"` / `4`), which maps directly to GPTQ's
/// uint4b8 packing on disk — just with `.weight_packed` /
/// `.weight_scale` tensor names and `[N, K/8]` / `[N, num_groups]`
/// shapes that the loader transposes back. FP8 groups (`"float"` /
/// `8`) land in a later slice via their own `QuantMethod` variant.
///
/// Activation ordering (`desc_act`) is never used by compressed-
/// tensors, so we pin it to `false`. Zero-point handling piggybacks
/// on `symmetric` exactly like true GPTQ.
fn parse_compressed_tensors(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<QuantMethod, ParseError> {
    let config_groups =
        obj.get("config_groups")
            .and_then(|v| v.as_object())
            .ok_or(ParseError::BadField {
                field: "config_groups",
                reason: "missing or not an object",
            })?;
    let group = config_groups.values().next().ok_or(ParseError::BadField {
        field: "config_groups",
        reason: "empty — no quantization group declared",
    })?;
    let weights = group.get("weights").ok_or(ParseError::BadField {
        field: "config_groups.*.weights",
        reason: "missing weights spec",
    })?;

    let weight_type = weights.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let weight_bits =
        weights
            .get("num_bits")
            .and_then(|v| v.as_u64())
            .ok_or(ParseError::BadField {
                field: "config_groups.*.weights.num_bits",
                reason: "missing or not a u64",
            })? as u32;

    // INT4 → GPTQ-compatible uint4b8 packing (compressed-tensors
    // repack layout). FP8 + other formats land in later slices.
    if weight_type == "int" && weight_bits == 4 {
        let group_size = weights
            .get("group_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as u32;
        let sym = weights
            .get("symmetric")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        // `actorder` carries compressed-tensors' version of desc_act.
        // "null" / absent = no activation reordering (TinyLlama-W4A16-e2e);
        // "group" / "weight" = activation-ordered, ships a non-identity
        // `.weight_g_idx` tensor (RedHatAI/Qwen2.5-*-quantized.w4a16 and
        // other desc_act=true-via-AutoGPTQ-then-repacked checkpoints).
        // Without this the loader reads the permuted weight but skips
        // the permutation → garbage output.
        let desc_act = matches!(
            weights.get("actorder").and_then(|v| v.as_str()),
            Some("group") | Some("weight")
        );
        return Ok(QuantMethod::Gptq {
            bits: 4,
            group_size,
            desc_act,
            sym,
            layout: GptqLayout::WeightPacked,
        });
    }

    // FP8 float-quantized → same on-disk layout as `quant_method: "fp8"`.
    // Neural Magic / RedHatAI FP8 checkpoints. The activation scheme is
    // derived from `input_activations.dynamic`: `true` (or absent, the
    // common case for per-token quantization) maps to `Dynamic`, `false`
    // to `Static`. Blockwise scales carry a `weights.block_structure`
    // `[bn, bk]` array (e.g., `[128, 128]` for DeepSeek-style blockwise).
    if weight_type == "float" && weight_bits == 8 {
        let scheme = match group
            .get("input_activations")
            .and_then(|v| v.get("dynamic"))
            .and_then(|v| v.as_bool())
        {
            Some(false) => Fp8ActivationScheme::Static,
            Some(true) | None => Fp8ActivationScheme::Dynamic,
        };
        let block_size = match weights.get("block_structure") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                let arr = v.as_array().ok_or(ParseError::BadField {
                    field: "config_groups.*.weights.block_structure",
                    reason: "must be a two-element array",
                })?;
                if arr.len() != 2 {
                    return Err(ParseError::BadField {
                        field: "config_groups.*.weights.block_structure",
                        reason: "must have exactly two elements",
                    });
                }
                let bn = arr[0].as_u64().ok_or(ParseError::BadField {
                    field: "config_groups.*.weights.block_structure[0]",
                    reason: "not a u64",
                })? as u32;
                let bk = arr[1].as_u64().ok_or(ParseError::BadField {
                    field: "config_groups.*.weights.block_structure[1]",
                    reason: "not a u64",
                })? as u32;
                if bn == 0 || bk == 0 {
                    return Err(ParseError::BadField {
                        field: "config_groups.*.weights.block_structure",
                        reason: "block dimensions must be > 0",
                    });
                }
                Some([bn, bk])
            }
        };
        return Ok(QuantMethod::Fp8 { scheme, block_size });
    }

    Err(ParseError::UnsupportedMethod(format!(
        "compressed-tensors weights type={weight_type:?} num_bits={weight_bits} \
         (scratchy handles INT4 and FP8 today; other types land in follow-on slices)",
    )))
}

/// Parse `quantization_config.quant_method == "bitsandbytes"`.
///
/// bitsandbytes ships 4-bit weights as U8-packed nibbles with a
/// sibling absmax tensor (double-quantized via a 256-entry
/// lookup table) + a per-tensor JSON `quant_state.bitsandbytes__nf4`
/// blob carrying the block size. Today scratchy handles only the
/// 4-bit path — `load_in_8bit` hits `UnsupportedMethod` so the bnb
/// 8-bit slice stays unimplemented rather than silently downgrading.
fn parse_bitsandbytes(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<QuantMethod, ParseError> {
    let load_4bit = obj
        .get("load_in_4bit")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !load_4bit {
        return Err(ParseError::UnsupportedMethod(
            "bitsandbytes with load_in_4bit=false (8-bit not yet supported)".to_string(),
        ));
    }
    let qt = obj
        .get("bnb_4bit_quant_type")
        .and_then(|v| v.as_str())
        .unwrap_or("nf4");
    let quant_type = match qt {
        "fp4" => BnbQuantType::FP4,
        "nf4" => BnbQuantType::NF4,
        other => {
            return Err(ParseError::BadField {
                field: "bnb_4bit_quant_type",
                reason: match other {
                    "nf4" | "fp4" => unreachable!(),
                    _ => "unrecognized bnb quant_type (want nf4 / fp4)",
                },
            });
        }
    };
    // bitsandbytes' blocksize default is 64. Per-tensor quant_state
    // JSON on disk overrides this at load time; the bound here is
    // only the compile-time fallback.
    Ok(QuantMethod::Bnb4 {
        quant_type,
        blocksize: 64,
    })
}

/// Parse `quantization_config.quant_method == "fp8"`.
///
/// Matches Python vLLM's `Fp8Config.from_config()` / HF `neuralmagic` /
/// `RedHatAI` FP8 checkpoint schemas. Fields:
/// - `activation_scheme`: `"dynamic"` (default, per-token at runtime) or
///   `"static"` (pre-calibrated per-tensor `input_scale` in the
///   safetensors).
/// - `weight_block_size`: optional `[bn, bk]` two-element array. Present
///   on DeepSeek-style block-quantized checkpoints (typically
///   `[128, 128]`); absent on per-tensor / per-channel checkpoints.
///
/// Other Python `Fp8Config` fields (`is_checkpoint_fp8_serialized`,
/// `ignored_layers`) are load-time concerns: the fingerprint + the
/// `modules_to_not_convert` / `ignore` list handle them. This parser
/// only pulls the shape-bearing knobs the solver and codegen need.
fn parse_fp8(obj: &serde_json::Map<String, serde_json::Value>) -> Result<QuantMethod, ParseError> {
    let scheme = match obj
        .get("activation_scheme")
        .and_then(|v| v.as_str())
        .unwrap_or("dynamic")
    {
        "dynamic" => Fp8ActivationScheme::Dynamic,
        "static" => Fp8ActivationScheme::Static,
        other => {
            return Err(ParseError::BadField {
                field: "activation_scheme",
                reason: match other {
                    "dynamic" | "static" => unreachable!(),
                    _ => "unrecognized FP8 activation_scheme (want dynamic / static)",
                },
            });
        }
    };
    let block_size = match obj.get("weight_block_size") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let arr = v.as_array().ok_or(ParseError::BadField {
                field: "weight_block_size",
                reason: "must be a two-element array",
            })?;
            if arr.len() != 2 {
                return Err(ParseError::BadField {
                    field: "weight_block_size",
                    reason: "must have exactly two elements",
                });
            }
            let bn = arr[0].as_u64().ok_or(ParseError::BadField {
                field: "weight_block_size[0]",
                reason: "not a u64",
            })? as u32;
            let bk = arr[1].as_u64().ok_or(ParseError::BadField {
                field: "weight_block_size[1]",
                reason: "not a u64",
            })? as u32;
            if bn == 0 || bk == 0 {
                return Err(ParseError::BadField {
                    field: "weight_block_size",
                    reason: "block dimensions must be > 0",
                });
            }
            Some([bn, bk])
        }
    };
    Ok(QuantMethod::Fp8 { scheme, block_size })
}

/// Resolve the storage format of a single weight by matching its
/// dotted path against the model's `quantization_config`.
///
/// Rules, in order (each returns `Dense` on success):
/// 1. Model has no `quantization_config` → every weight is `Dense`.
/// 2. The weight's dotted path ends with any entry in
///    `modules_to_not_convert` — HF's canonical exclusion list.
/// 3. `tie_word_embeddings: true` AND the weight is `lm_head` —
///    tied models have no `lm_head.*` safetensors to quantize; the
///    Gemm at the lm_head tile shares the embedding buffer via
///    [`crate::codegen::FieldLoad::LinearTiedToEmbedding`] and must
///    stay dense.
/// 4. The weight is `lm_head` AND the quant method is GPTQ —
///    AutoGPTQ's convention is that `lm_head` is never quantized
///    (safetensors ship it as plain `lm_head.weight` dense). This
///    applies whether or not `modules_to_not_convert` was set
///    explicitly; AutoGPTQ simply skips lm_head unconditionally.
/// 5. The weight is never consumed by a `Gemm` tile in the FUF.
///    Quant metadata only applies to matmul weights
///    (qweight/scales/qzeros/g_idx triples). `Embedding`, `RmsNorm`,
///    biases, etc. stay `Dense`.
///
/// Otherwise the method's parameters (bits/group_size/…) are carried
/// through into `StorageFormat::Awq{..}` or `StorageFormat::Gptq{..}`.
/// Arch families whose mlx-community quantized checkpoints ship BF16
/// scales/biases AND BF16 RMSNorm gains (vs the Llama/Qwen2.5 F16
/// convention): the whole Qwen3.x family and Gemma4 (`torch_dtype:
/// bfloat16` conversions — verified on gemma-4-12B-it-4bit safetensors
/// headers: every `.scales`/`.biases`/norm gain is BF16).
///
/// Single source of truth for the THREE consumers that must agree —
/// codegen's `SCALE_DTYPE` const, the synth-kernel `t_scale` tag, and
/// the synth Impl's `applies_to` gate. Divergence = `_s_half_` symbol
/// reading BF16 bytes = garbage output.
/// Apply the arch's DSL-leaf → disk-leaf renames to a dotted role path
/// so it matches the on-disk safetensors key (Gemma4:
/// `self_attn.q_proj_global` → `self_attn.q_proj`). Mirrors the rename
/// step of `codegen::safetensors_prefix` (both delegate to
/// `Program::rename_dotted`: whole-segment match, longest key wins).
/// Quantized MoE/attention roles carry no `_<digit>` submodule
/// suffixes, so the digit-suffix translation `safetensors_prefix` also
/// does is a no-op here and is omitted.
fn disk_role_dotted(program: &Program, dotted: &str) -> String {
    program.rename_dotted(dotted)
}

/// Look a weight up in the MLX-native per-module quant map. The map is
/// keyed by the exact on-disk path
/// (`language_model.model.layers.22.self_attn.q_proj`); we rebuild the
/// tail of that key from the DSL role + unrolled layer `index` and match
/// by anchored suffix (the leading `.` prevents `layers.2` matching
/// `layers.12`).
///
/// Two shapes of DSL weight resolve here:
///   * **Leaf linears** — the DSL role IS the quantized tensor
///     (`self_attn.q_proj`, `mlp.gate_proj`, `embed_tokens`): the key
///     ENDS WITH the anchored candidate.
///   * **Fused/bundle weights** — the DSL references one composite weight
///     (`experts.switch_glu`, `router`) whose quantized tensors live at
///     sub-leaves the dict keys individually
///     (`...experts.switch_glu.gate_proj`, `...router.proj`): the key
///     CONTAINS `<candidate>.`. All sub-leaves of a bundle share bits in
///     the mixed checkpoints we target (OptiQ: a layer's expert
///     gate/up/down are uniformly 4- or 8-bit), so the first sub-leaf
///     match is representative of the bundle.
///
/// `index = None` is a role-level query (any layer of the role) used by
/// the layer-agnostic solver-gating callers — the group size is uniform
/// and "is affine" is layer-invariant, so the first matching layer's
/// params are representative there; the per-`(id, index)` FUF annotation
/// always passes the real layer index.
/// Strip a leading layer-templated safetensors prefix
/// (`model.layers.0.mlp.gate` → `mlp.gate`) so a full path collapses to the
/// bare DSL role. Bare roles (no `layers.<digits>.` segment) are returned
/// unchanged.
fn strip_templated_layer_prefix(role: &str) -> &str {
    if let Some(pos) = role.find("layers.") {
        let after = &role[pos + "layers.".len()..];
        if let Some(dot) = after.find('.') {
            let (num, rest) = after.split_at(dot);
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                return &rest[1..];
            }
        }
    }
    role
}

fn per_module_lookup(
    program: &Program,
    per_module: &[(String, scratchy_tensors::Codes)],
    dotted_role: &str,
    index: Option<UnrollIndex>,
) -> Option<scratchy_tensors::Codes> {
    let role_owned = disk_role_dotted(program, dotted_role);
    // A caller may pass a full layer-templated safetensors prefix rather than
    // a bare DSL role — the MoE router gate arrives as
    // `model.layers.0.mlp.gate`. Normalize to the post-`layers.<N>.` tail so
    // the candidate below rebuilds against the real per-module key. Bare DSL
    // roles (`self_attn.q_proj`) contain no `layers.<N>.` and pass through.
    let role = strip_templated_layer_prefix(&role_owned);
    let candidate = match index {
        Some(l) => format!(".layers.{l}.{role}"),
        None => format!(".{role}"),
    };
    let subtree = format!("{candidate}.");
    // A top-level module's key IS the bare role (`lm_head`, outside the decoder root), which
    // the dot-anchored candidate cannot match.
    let top_level = |k: &str| index.is_none() && (k == role || k.starts_with(&format!("{role}.")));
    per_module
        .iter()
        .find(|(k, _)| k.ends_with(&candidate) || k.contains(&subtree) || top_level(k))
        .map(|&(_, v)| v)
}

/// An MLX weight-role's storage — the one law every MLX resolver below projects: the per-module
/// map's entry when the map is authoritative (OptiQ — a role it does not list is DENSE, `None`:
/// Nemotron-3-Super's router gate), else a suffix `bits_overrides` entry, else the section
/// default. `None` for a non-MLX method. An expert bank's projections are resolved by
/// [`moe_expert_codes`], which takes the section default for a bank the map leaves unlisted.
pub fn mlx_role_codes(
    program: &Program,
    method: &QuantMethod,
    dotted_role: &str,
    index: Option<UnrollIndex>,
) -> Option<scratchy_tensors::Codes> {
    let QuantMethod::Mlx {
        codes,
        bits_overrides,
        per_module,
        ..
    } = method
    else {
        return None;
    };
    if !per_module.is_empty() {
        return per_module_lookup(program, per_module, dotted_role, index);
    }
    let overridden = bits_overrides
        .iter()
        .find(|(suffix, _)| dotted_role.ends_with(suffix.as_str()));
    Some(overridden.map_or(*codes, |&(_, at)| at))
}

/// Effective on-disk bits for an arbitrary MLX-affine weight-role ([`mlx_role_codes`]) — used by
/// the MoE codegen to resolve the router `gate` bits (and any other bundle sub-weight not visible
/// as its own `WeightId`). `None` for a non-MLX method, a role the per-module map leaves dense,
/// or a role stored in another MLX format.
pub fn affine_role_bits(
    program: &Program,
    method: &QuantMethod,
    dotted_role: &str,
    index: Option<UnrollIndex>,
) -> Option<u32> {
    affine_role_widths(program, method, dotted_role, index).map(|(_, b)| b)
}

/// The `(group_size, bits)` of an MLX-affine weight-role ([`mlx_role_codes`]) — the pair-valued
/// twin of [`affine_role_bits`], for callers that need both (the Gemma4 router's
/// `(group_size, bits)` load parameter).
pub fn affine_role_widths(
    program: &Program,
    method: &QuantMethod,
    dotted_role: &str,
    index: Option<UnrollIndex>,
) -> Option<(u32, u32)> {
    let codes = mlx_role_codes(program, method, dotted_role, index)?;
    codes.is_affine().then(|| (codes.group(), codes.bits()))
}

/// Each routed-expert projection's on-disk affine width, in the bank's own form — the compile-time
/// twin of the runtime `layers_moe::ExpertBits` the loaders take, which [`Self::tokens`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertBits {
    /// A gated bank's `gate_proj` / `up_proj` / `down_proj`.
    Gated { gate: u32, up: u32, down: u32 },
    /// An ungated bank's `fc1` / `fc2` (Nemotron-H's `SwitchMLP`).
    Ungated { fc1: u32, fc2: u32 },
}

impl ExpertBits {
    /// The widths of the gate, up and down projections, as the expert-step records index them
    /// (`None`: a projection the bank does not have).
    pub const fn projections(self) -> [Option<u32>; 3] {
        match self {
            Self::Gated { gate, up, down } => [Some(gate), Some(up), Some(down)],
            Self::Ungated { fc1, fc2 } => [None, Some(fc1), Some(fc2)],
        }
    }

    /// The width of the projection the activation reads (a gated bank's up, an ungated `fc1`).
    pub const fn up(self) -> u32 {
        match self {
            Self::Gated { up, .. } => up,
            Self::Ungated { fc1, .. } => fc1,
        }
    }

    /// Each projection's on-disk leaf under the bank, with its width.
    pub fn leaves(self) -> Vec<(&'static str, u32)> {
        match self {
            Self::Gated { gate, up, down } => {
                vec![("gate_proj", gate), ("up_proj", up), ("down_proj", down)]
            }
            Self::Ungated { fc1, fc2 } => vec![("fc1", fc1), ("fc2", fc2)],
        }
    }

    /// The runtime value's constructor, as emitted code names it.
    pub fn tokens(self) -> proc_macro2::TokenStream {
        let lit = proc_macro2::Literal::u32_unsuffixed;
        match self {
            Self::Gated { gate, up, down } => {
                let (g, u, d) = (lit(gate), lit(up), lit(down));
                quote::quote! {
                    crate::__gpu::layers_moe::ExpertBits::Gated { gate: #g, up: #u, down: #d }
                }
            }
            Self::Ungated { fc1, fc2 } => {
                let (a, b) = (lit(fc1), lit(fc2));
                quote::quote! { crate::__gpu::layers_moe::ExpertBits::Ungated { fc1: #a, fc2: #b } }
            }
        }
    }
}

/// Each routed-expert projection's storage, in the bank's own form ([`moe_expert_codes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertCodes {
    /// A gated bank's `gate_proj` / `up_proj` / `down_proj`.
    Gated {
        gate: scratchy_tensors::Codes,
        up: scratchy_tensors::Codes,
        down: scratchy_tensors::Codes,
    },
    /// An ungated bank's `fc1` / `fc2` (Nemotron-H's `SwitchMLP`).
    Ungated {
        fc1: scratchy_tensors::Codes,
        fc2: scratchy_tensors::Codes,
    },
}

impl ExpertCodes {
    /// The projection the activation reads (a gated bank's up, an ungated `fc1`): the bank's
    /// storage as one value stands for it ([`storage_format_for_weight`] on the bank's bundle).
    pub const fn up(self) -> scratchy_tensors::Codes {
        match self {
            Self::Gated { up, .. } => up,
            Self::Ungated { fc1, .. } => fc1,
        }
    }

    /// The widths alone, as the MLX-affine bank loaders take them.
    pub const fn bits(self) -> ExpertBits {
        match self {
            Self::Gated { gate, up, down } => ExpertBits::Gated {
                gate: gate.bits(),
                up: up.bits(),
                down: down.bits(),
            },
            Self::Ungated { fc1, fc2 } => ExpertBits::Ungated {
                fc1: fc1.bits(),
                fc2: fc2.bits(),
            },
        }
    }
}

/// Each routed-expert projection's storage for a MoE bundle under an MLX method — the ONE
/// resolver of an expert bank's storage, which the bundle's storage, its loaders, the dispatch
/// constants and the fingerprint all read. Each projection is looked up on its own leaf under the
/// bank's infix — `switch_mlp` (Qwen3-MoE, Nemotron-H), `experts` (Mixtral, gpt-oss) — through
/// [`mlx_role_codes`]'s law, where the map names none falling back to the bank's own entry, and
/// an unlisted bank to the section default: mlx-lm stores a module its map leaves unlisted at the
/// section's own storage (gpt-oss OptiQ's MXFP4 experts, under a map listing only its affine
/// attention, router and embedding). Mixed-bit checkpoints set one layer's projections apart
/// (Qwen3.5 OptiQ: gate 4 / up 8 / down 8; Nemotron-3-Super layer 8: `fc1` 4 / `fc2` 2). The
/// bundle root (`mlp`) subtree-matches its FIRST sub-weight — the router gate — in the
/// per-module map, which is why the experts are resolved from their infix explicitly.
/// `moe_prefix` may be a layer-templated safetensors path (`model.layers.0.mlp`). `body` says
/// which projections the bank has. `None` for non-MLX methods.
pub fn moe_expert_codes(
    program: &Program,
    method: &QuantMethod,
    moe_prefix: &str,
    index: Option<UnrollIndex>,
    body: scratchy_subtile::subtile_ir::ExpertBody,
) -> Option<ExpertCodes> {
    use scratchy_subtile::subtile_ir::ExpertBody;
    let QuantMethod::Mlx {
        codes,
        bits_overrides,
        per_module,
        ..
    } = method
    else {
        return None;
    };
    let declared = |role: &str| match per_module.is_empty() {
        true => (bits_overrides.iter())
            .find(|(s, _)| role.ends_with(s.as_str()))
            .map(|&(_, at)| at),
        false => per_module_lookup(program, per_module, role, index),
    };
    let infixes = ["switch_mlp", "experts"];
    let bank = (infixes.iter())
        .find_map(|infix| declared(&format!("{moe_prefix}.{infix}")))
        .unwrap_or(*codes);
    let proj = |leaf: &str| {
        (infixes.iter())
            .find_map(|infix| declared(&format!("{moe_prefix}.{infix}.{leaf}")))
            .unwrap_or(bank)
    };
    Some(match body {
        ExpertBody::Gated(_) => ExpertCodes::Gated {
            gate: proj("gate_proj"),
            up: proj("up_proj"),
            down: proj("down_proj"),
        },
        ExpertBody::Ungated(_) => ExpertCodes::Ungated {
            fc1: proj("fc1"),
            fc2: proj("fc2"),
        },
    })
}

/// Each routed-expert projection's bit-width for a MoE bundle under an MLX method: the widths of
/// [`moe_expert_codes`], the one resolver. `None` for non-MLX methods, so the caller keeps the
/// storage-format bits.
pub fn affine_moe_expert_bits(
    program: &Program,
    method: &QuantMethod,
    moe_prefix: &str,
    index: Option<UnrollIndex>,
    body: scratchy_subtile::subtile_ir::ExpertBody,
) -> Option<ExpertBits> {
    moe_expert_codes(program, method, moe_prefix, index, body).map(ExpertCodes::bits)
}

/// The DSL role of the embedding table: the weight an `embed(..)` op gathers from
/// (`embed_tokens` on the llama-style fleet, Nemotron-H's `embeddings`), `embed_tokens` when the
/// program gathers none. Every embed-specific quant rule keys off this one role.
pub fn embed_table_role(program: &Program, fuf: &Fuf) -> String {
    fuf.nodes
        .iter()
        .filter(|n| n.op == OpKind::Embed)
        .flat_map(|n| &n.inputs)
        .find_map(|i| match i {
            FufInput::Weight { id, .. } => Some(program.weights.path(*id).join(".")),
            _ => None,
        })
        .unwrap_or_else(|| "embed_tokens".to_string())
}

/// Whether `role` is the head a model tying its logits to its embedding
/// (`tie_word_embeddings`) reads: the `LM_HEAD_ROLE` role on a tying model. The one statement
/// of the tie's predicate — the loader plan (`FieldLoad::LinearTiedToEmbedding`) and this
/// resolver's tied-head arm both take it.
pub fn is_tied_head(model: &crate::config::ModelParams, role: &str) -> bool {
    role == crate::config::LM_HEAD_ROLE && model.tie_word_embeddings
}

/// The table role a tied head reads: the head's `weight_leaf_renames` entry when the arch
/// renames it onto a table of its own (Gemma 4's drafter embeds with its target's lent table,
/// its logits its own), else the embedding's role. The one statement of the tie's target.
fn tied_table_role(program: &Program, embed_role: &str) -> String {
    match program.rename_dotted(crate::config::LM_HEAD_ROLE) {
        renamed if renamed != crate::config::LM_HEAD_ROLE => renamed,
        _ => embed_role.to_string(),
    }
}

/// Whether a per-module key (an exact on-disk path) or a `bits_overrides` suffix names the
/// embedding table `role`: equal, or one ends with the other at a dotted-segment boundary.
pub fn names_embed(key: &str, role: &str) -> bool {
    key == role || key.ends_with(&format!(".{role}")) || role.ends_with(&format!(".{key}"))
}

/// Effective on-disk bit-width of the quantized embedding table `embed_role` under an
/// MLX-affine method: the per-module entry when the checkpoint is
/// mixed/dynamic (OptiQ ships `embed_tokens` at 8-bit while the section
/// default is 4-bit), else a `bits_overrides` entry naming the embed
/// (gpt-oss's proper low-bit recipes ship it at 4 over a 2/3-bit
/// default), else the section default. `None` for non-affine methods.
/// Used by the embedding-fingerprint packed-shape gate so a mixed
/// checkpoint isn't rejected for computing `hidden / 8` when its
/// embed is actually packed at `hidden / 4`. Must mirror the untied
/// embedding-table arm of [`storage_format_for_weight`].
pub fn affine_embed_bits(method: &QuantMethod, embed_role: &str) -> Option<u32> {
    if let QuantMethod::Mlx {
        codes,
        bits_overrides,
        per_module,
        ..
    } = method
    {
        Some(
            per_module
                .iter()
                .chain(bits_overrides)
                .find(|(k, _)| names_embed(k, embed_role))
                .map_or(*codes, |&(_, at)| at)
                .bits(),
        )
    } else {
        None
    }
}

/// The expert storage a Dense/verbatim config's op-keyed MoE plans and bridges take (that config
/// is never the runtime-selected specialization): MLX-affine 4-bit in groups of 64.
pub const DENSE_CONFIG_EXPERT_CODES: scratchy_tensors::Codes =
    match scratchy_tensors::Codes::affine(4, 64) {
        Some(codes) => codes,
        None => panic!("MLX-affine takes 4 bits in groups of 64"),
    };

/// The ops whose bundle weight is a routed-expert bank ([`moe_expert_codes`] resolves its
/// storage).
pub const EXPERT_BANK_OPS: [OpKind; 3] = [OpKind::Moe, OpKind::GemmaMoe, OpKind::GptOssMoe];

pub fn storage_format_for_weight(
    program: &Program,
    fuf: &Fuf,
    id: WeightId,
    index: Option<UnrollIndex>,
    model: &ModelParams,
) -> StorageFormat {
    // A weight its target lends the model is stored as the target stores it.
    let lent = scratchy_forward_compiler::LentWeight::ALL
        .into_iter()
        .any(|w| crate::codegen::lent_weight_id(program, fuf, model, w) == Some(id));
    let quantization = match lent {
        true => model.lent_quantization(),
        false => model.quantization.as_ref(),
    };
    let Some(qc) = quantization else {
        return StorageFormat::Dense;
    };

    let dotted: String = program.weights.path(id).join(".");
    let embed_role = embed_table_role(program, fuf);
    // An entry naming the checkpoint module names it per unrolled layer.
    let module = std::cell::OnceCell::new();
    let module = || {
        (module.get_or_init(|| {
            crate::codegen::safetensors_prefix(program.weight_naming(), &model.arch, id, index)
        }))
        .clone()
    };
    for excl in &qc.modules_to_not_convert {
        if excl.names(&dotted, module) {
            return StorageFormat::Dense;
        }
    }

    // Tied lm_head: no on-disk `lm_head.*`; the codegen FieldLoad
    // shares the embedding buffer.
    //
    // For AWQ/GPTQ/Bnb/Fp8/Ggml the shared buffer is dense (those
    // formats keep the embedding in fp), so the lm_head Gemm sees
    // a Dense tensor.
    //
    // For MLX-affine the on-disk embed_tokens is itself quantized
    // (`model.embed_tokens.{weight,scales,biases}` is the affine
    // triple — confirmed across every mlx-community 4bit repo
    // sampled in P0). Pre-P6, the load path CPU-dequantized the
    // embedding (`Embedding::load_affine_dequant` → BF16 Dense),
    // so the tied lm_head saw a Dense tensor and routed through
    // the dense gemm. P6 lifts the embedding to forward-time gather
    // + dequant (`Instruction::AffineEmbed`), which means the
    // embed buffer triple stays quantized at runtime — the tied
    // lm_head must now also see Affine storage so the solver
    // picks the affine qmm and the codegen
    // `LinearTiedToEmbedding { affine: Some((gs, bits)) }` arm
    // emits `LinearLayer::AffineQuant(...)` sharing the embed's
    // packed buffers.
    if is_tied_head(model, &dotted) {
        let tied_role = tied_table_role(program, &embed_role);
        if let QuantMethod::Mlx {
            codes,
            ref bits_overrides,
            ref per_module,
            ..
        } = qc.method
        {
            // Tied head shares the embed buffer, so it must follow the
            // embed's on-disk bits. MLX mixed checkpoints (OptiQ) ship
            // `embed_tokens` at 8-bit while the default is 4-bit.
            if !per_module.is_empty() {
                return match per_module_lookup(program, per_module, &tied_role, None) {
                    Some(at) => StorageFormat::Mlx(at),
                    None => StorageFormat::Dense,
                };
            }
            // A `bits_overrides` entry naming the embed pins the shared
            // buffer's width the same way (gpt-oss's proper low-bit
            // recipes put embed/lm_head at 4 over a 2/3-bit default) —
            // and implies the buffer IS quantized.
            let named = (bits_overrides.iter()).find(|(s, _)| names_embed(s, &tied_role));
            return StorageFormat::Mlx(named.map_or(codes, |&(_, at)| at));
        }
        return StorageFormat::Dense;
    }

    // MLX-affine convention for `tie_word_embeddings: false`:
    //   * Older `mlx_lm.convert` keeps `embed_tokens` dense F16
    //     `[vocab, hidden]` and only quantizes `lm_head` + the
    //     transformer linears. Verified against
    //     `mlx-community/Meta-Llama-3-8B-Instruct-4bit`.
    //   * Newer convert runs ALSO quantize the embed —
    //     `model.embed_tokens.{weight,scales,biases}` is the full
    //     affine triple. Verified against
    //     `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`.
    //
    // The choice is per-checkpoint and the macro can't see disk at
    // expansion time, so it's encoded in the preset:
    //   * `mlx-affine-b<bits>-g<gs>`        → quantize_embed=false (dense)
    //   * `mlx-affine-b<bits>-g<gs>-qembed` → quantize_embed=true  (Affine)
    //
    // The tied path keeps the shared embed buffer Affine-packed (its
    // dotted-name lm_head rule already returns Affine above), so the
    // rule below only fires for untied checkpoints; tied checkpoints
    // ignore `quantize_embed` entirely.
    if dotted == embed_role
        && !model.tie_word_embeddings
        && let QuantMethod::Mlx {
            codes,
            quantize_embed,
            ref bits_overrides,
            ref per_module,
        } = qc.method
    {
        // MLX mixed: the embed is quantized iff it's listed, at its own
        // bits (OptiQ: 8-bit). Otherwise fall back to the `quant_embed`
        // preset flag (older uniform converts).
        if !per_module.is_empty() {
            return match per_module_lookup(program, per_module, &embed_role, None) {
                Some(at) => StorageFormat::Mlx(at),
                None => StorageFormat::Dense,
            };
        }
        // A `bits_overrides` entry naming the embed wins over the section
        // default AND implies the embed is quantized (gpt-oss's proper
        // low-bit recipes: 4-bit embed over a 2/3-bit expert default).
        // Same precedence as every other affine weight: per-module map,
        // then the suffix override, then the default.
        if let Some(&(_, at)) = bits_overrides
            .iter()
            .find(|(s, _)| names_embed(s, &embed_role))
        {
            return StorageFormat::Mlx(at);
        }
        return if quantize_embed {
            StorageFormat::Mlx(codes)
        } else {
            StorageFormat::Dense
        };
    }

    // AutoGPTQ convention: `lm_head` is never quantized, even when
    // untied and not listed in `modules_to_not_convert`. Safetensors
    // ship it as dense `lm_head.weight`. Without this rule, the
    // compiler emits a `load_gptq` on `lm_head` that can't find
    // `.qweight` and the model fails to load. Covers both AutoGPTQ
    // native and compressed-tensors INT4 (both fall through the
    // `QuantMethod::Gptq` arm regardless of on-disk layout).
    if dotted == crate::config::LM_HEAD_ROLE && matches!(qc.method, QuantMethod::Gptq { .. }) {
        return StorageFormat::Dense;
    }

    // bitsandbytes convention: `lm_head` is likewise never
    // quantized. unsloth / official bitsandbytes checkpoints ship
    // `lm_head.weight` as plain bf16/fp16 alongside all the
    // 4-bit-packed decoder layers.
    if dotted == crate::config::LM_HEAD_ROLE && matches!(qc.method, QuantMethod::Bnb4 { .. }) {
        return StorageFormat::Dense;
    }

    // FP8 convention: `lm_head` is never quantized. neuralmagic /
    // RedHatAI FP8 checkpoints ship `lm_head.weight` as BF16/F16
    // alongside the FP8 decoder layers. Same rationale as GPTQ —
    // the output projection is tied or kept high-precision for
    // sampling quality.
    if dotted == crate::config::LM_HEAD_ROLE && matches!(qc.method, QuantMethod::Fp8 { .. }) {
        return StorageFormat::Dense;
    }

    // ModelOpt NVFP4 convention: `lm_head` (and `embed_tokens`) stay
    // high precision — ModelOpt keeps them dense and usually lists
    // `lm_head` in `exclude_modules`. Belt-and-suspenders rule in case a
    // checkpoint omits it from the list. (embed_tokens needs no rule: it
    // only feeds an Embed op, which isn't a matmul consumer for NVFP4, so
    // it already falls through to Dense below.)
    if dotted == crate::config::LM_HEAD_ROLE && matches!(qc.method, QuantMethod::Nvfp4 { .. }) {
        return StorageFormat::Dense;
    }

    // GGUF convention: the on-disk loader (`GgufGpuWeights::load`)
    // dequantizes `output.weight` (lm_head) and ships it via
    // `take_gguf_dense`. The codegen FieldLoad arm for GGUF lm_head
    // uses the dense path, so the storage format must agree.
    if dotted == crate::config::LM_HEAD_ROLE && matches!(qc.method, QuantMethod::Ggml) {
        return StorageFormat::Dense;
    }

    // AWQ/GPTQ metadata applies to matmul weights only — the
    // qweight/scales/[qzeros|g_idx] triple produces a 4-bit packed
    // weight that the marlin GEMM kernel consumes. Weights that
    // never reach a Gemm tile (Embedding, RmsNorm, biases) have no
    // quantized representation on disk and must stay Dense.
    //
    // `OpKind::Moe` carries one logical `moe[layer]` weight whose
    // underlying experts are matmul-quantizable in V3/Kimi K2 FP8
    // checkpoints, so it counts as reaching a matmul.
    //
    // MLX-affine additionally quantizes the embedding table on the
    // disk (`model.embed_tokens.{weight,scales,biases}` triple —
    // verified across every mlx-community 4bit repo in P0 except
    // the Gemma-3-MM vision multimodal). For Affine, an Embedding
    // op consumer is also a quantized consumer.
    let mut reached_by_matmul = false;
    let affine_method = matches!(qc.method, QuantMethod::Mlx { .. });
    for node in &fuf.nodes {
        let consumer = node.op == OpKind::Gemm
            || EXPERT_BANK_OPS.contains(&node.op)
            || node.op == OpKind::HeadMatmul
            || (affine_method && node.op == OpKind::Embed);
        if !consumer {
            continue;
        }
        for input in &node.inputs {
            if let FufInput::Weight { id: wid, .. } = input
                && *wid == id
            {
                reached_by_matmul = true;
                break;
            }
        }
        if reached_by_matmul {
            break;
        }
    }
    if !reached_by_matmul {
        return StorageFormat::Dense;
    }
    // A MoE bundle's storage under an MLX method is its routed-expert bank's, the tensors its
    // expert kernels read quantized: [`moe_expert_codes`], the one resolver, whose activation-side
    // projection stands for the bank. Its router's storage is resolved on its own
    // ([`mlx_role_codes`] at the router's path).
    let bank = affine_method
        && (fuf.nodes.iter()).any(|n| {
            EXPERT_BANK_OPS.contains(&n.op)
                && (n.inputs.iter())
                    .any(|i| matches!(i, FufInput::Weight { id: w, .. } if *w == id))
        });
    // An activation no expert body realizes fails the expansion in the bundle's loader plan.
    if bank && let Ok(body) = crate::config::expert_body(&model.expert_activation) {
        return match moe_expert_codes(program, &qc.method, &dotted, index, body) {
            Some(codes) => StorageFormat::Mlx(codes.up()),
            None => StorageFormat::Dense,
        };
    }

    match qc.method {
        QuantMethod::Awq {
            bits,
            group_size,
            zero_point,
            version,
        } => StorageFormat::Awq {
            bits,
            group_size,
            zero_point,
            version,
        },
        QuantMethod::Gptq {
            bits,
            group_size,
            desc_act,
            sym,
            layout,
        } => StorageFormat::Gptq {
            bits,
            group_size,
            desc_act,
            sym,
            layout,
        },
        QuantMethod::Bnb4 {
            quant_type,
            blocksize,
        } => StorageFormat::Bnb4 {
            quant_type,
            blocksize,
        },
        QuantMethod::Fp8 { scheme, block_size } => StorageFormat::Fp8 { scheme, block_size },
        QuantMethod::Ggml => StorageFormat::Ggml,
        // MLX-native: [`mlx_role_codes`]'s law — a per-module (OptiQ) map's membership is
        // authoritative and each weight carries its OWN storage, varying per numbered layer
        // (`index` is the unrolled layer, so the FUF annotation resolves each layer's q_proj / …
        // independently; absent = Dense), else the uniform default with a per-role suffix
        // override (Gemma4-12B: 8-bit MLP projections; WeightIds are layer-agnostic so
        // `mlp.gate_proj` covers every layer).
        QuantMethod::Mlx { .. } => match mlx_role_codes(program, &qc.method, &dotted, index) {
            Some(codes) => StorageFormat::Mlx(codes),
            None => StorageFormat::Dense,
        },
        QuantMethod::Nvfp4 { group_size } => StorageFormat::Nvfp4 { group_size },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An MLX-affine storage, as the tests state one.
    fn affine(bits: u32, group: u32) -> scratchy_tensors::Codes {
        scratchy_tensors::Codes::affine(bits, group).expect("an MLX-affine width and group")
    }

    /// A per-module map's entries as the `(bits, group_size)` pairs the tests state.
    fn widths(map: &[(String, scratchy_tensors::Codes)]) -> Vec<(String, (u32, u32))> {
        (map.iter())
            .map(|(k, c)| (k.clone(), (c.bits(), c.group())))
            .collect()
    }

    /// Suffix overrides as the widths the tests state.
    fn override_bits(map: &[(String, scratchy_tensors::Codes)]) -> Vec<(String, u32)> {
        (map.iter()).map(|(k, c)| (k.clone(), c.bits())).collect()
    }

    /// [`per_module_lookup`] over a map of `(bits, group_size)` pairs.
    fn lookup_widths(
        program: &Program,
        per_module: &[(String, (u32, u32))],
        role: &str,
        index: Option<UnrollIndex>,
    ) -> Option<(u32, u32)> {
        let map: Vec<_> = (per_module.iter())
            .map(|(k, (b, g))| (k.clone(), affine(*b, *g)))
            .collect();
        per_module_lookup(program, &map, role, index).map(|c| (c.bits(), c.group()))
    }

    fn json(s: &str) -> serde_json::Value {
        serde_json::from_str(s).unwrap()
    }

    #[test]
    fn absent_config_returns_none() {
        let v = json(r#"{"hidden_size": 2048}"#);
        assert!(QuantizationConfig::parse(&v).unwrap().is_none());
    }

    #[test]
    fn parses_affine_bits_overrides() {
        // The `mlx-affine-b4-g64-mlp8` preset shape (Gemma4-12B:
        // 8-bit MLP projections over a 4-bit default).
        let v = json(
            r#"{
                "quantization_config": {
                    "bits": 4,
                    "group_size": 64,
                    "bits_overrides": {
                        "mlp.gate_proj": 8,
                        "mlp.up_proj": 8,
                        "mlp.down_proj": 8
                    }
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        let QuantMethod::Mlx {
            codes,
            ref bits_overrides,
            ..
        } = qc.method
        else {
            panic!("expected Affine, got {:?}", qc.method);
        };
        let (bits, group_size) = (codes.bits(), codes.group());
        let bits_overrides = override_bits(bits_overrides);
        assert_eq!(bits, 4);
        assert_eq!(group_size, 64);
        assert_eq!(
            bits_overrides.as_slice(),
            &[
                ("mlp.down_proj".to_string(), 8),
                ("mlp.gate_proj".to_string(), 8),
                ("mlp.up_proj".to_string(), 8),
            ]
        );
    }

    /// A representative slice of the real
    /// `mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit` `quantization`
    /// section: 4-bit affine default (group_size 64) with per-MODULE
    /// 8-bit overrides. Values are the exact bits observed on that repo
    /// (embed 8-bit; L0 attn/experts 8-bit; L22 q_proj drops to 4-bit;
    /// L6 experts 4-bit; router 8-bit).
    const OPTIQ_SLICE: &str = r#"{
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "language_model.model.embed_tokens": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.self_attn.q_proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.self_attn.v_proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.experts.switch_glu.gate_proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.router.proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.6.experts.switch_glu.gate_proj": { "bits": 4, "group_size": 64 },
            "language_model.model.layers.22.self_attn.q_proj": { "bits": 4, "group_size": 64 },
            "language_model.model.layers.22.self_attn.k_proj": { "bits": 8, "group_size": 64 }
        }
    }"#;

    /// The optiq fixture's parsed row: the section's base (bits, group_size) and its
    /// per-module overrides, each an on-disk leaf with its own (bits, group_size).
    type OptiqPerModule = (u32, u32, Vec<(String, (u32, u32))>);

    fn optiq_per_module() -> OptiqPerModule {
        let qc = QuantizationConfig::parse(&json(OPTIQ_SLICE))
            .unwrap()
            .expect("some");
        let QuantMethod::Mlx {
            codes, per_module, ..
        } = qc.method
        else {
            panic!("expected Affine mixed, got {:?}", qc.method);
        };
        let (bits, group_size) = (codes.bits(), codes.group());
        let per_module = widths(&per_module);
        (bits, group_size, per_module)
    }

    #[test]
    fn parses_mlx_native_per_module_dynamic() {
        let (bits, group_size, per_module) = optiq_per_module();
        // Section-level default is the 4-bit / g64 base.
        assert_eq!(bits, 4);
        assert_eq!(group_size, 64);
        // Every listed module is captured with its OWN (bits, group_size),
        // and `mode` / `bits` / `group_size` scalars are NOT treated as
        // modules.
        let get = |k: &str| per_module.iter().find(|(p, _)| p == k).map(|(_, v)| *v);
        assert_eq!(get("language_model.model.embed_tokens"), Some((8, 64)));
        assert_eq!(
            get("language_model.model.layers.0.self_attn.q_proj"),
            Some((8, 64))
        );
        assert_eq!(
            get("language_model.model.layers.22.self_attn.q_proj"),
            Some((4, 64)),
            "OptiQ drops q_proj to 4-bit on the late layers"
        );
        assert_eq!(
            get("language_model.model.layers.6.experts.switch_glu.gate_proj"),
            Some((4, 64))
        );
        assert!(!per_module.iter().any(|(k, _)| k == "mode" || k == "bits"));
        // 8 module entries in the fixture; sorted for determinism.
        assert_eq!(per_module.len(), 8);
        let mut sorted = per_module.clone();
        sorted.sort();
        assert_eq!(per_module, sorted);
    }

    #[test]
    fn per_module_lookup_reproduces_per_layer_table() {
        let (_, _, per_module) = optiq_per_module();
        let program = Program::default();
        let look = |role: &str, idx: Option<u64>| {
            lookup_widths(&program, &per_module, role, idx.map(UnrollIndex))
        };
        // Same weight-role, different numbered layers → different bits.
        assert_eq!(look("self_attn.q_proj", Some(0)), Some((8, 64)));
        assert_eq!(
            look("self_attn.q_proj", Some(22)),
            Some((4, 64)),
            "per-numbered-layer resolution is the whole point"
        );
        // `.layers.2` must NOT match `.layers.22` (anchored suffix).
        assert_eq!(look("self_attn.q_proj", Some(2)), None);
        // Fused/bundle weights: the DSL passes the BASE path
        // (`experts.switch_glu`, `router`) — the form production actually
        // generates (weights.json bundle stems) — while OptiQ keys the
        // sub-leaves (`...switch_glu.gate_proj`, `...router.proj`). The
        // subtree match must resolve the bundle to its leaves' bits, and
        // those bits vary by layer.
        assert_eq!(look("experts.switch_glu", Some(0)), Some((8, 64)));
        assert_eq!(
            look("experts.switch_glu", Some(6)),
            Some((4, 64)),
            "MoE experts drop to 4-bit in the middle layers"
        );
        assert_eq!(look("router", Some(0)), Some((8, 64)));
        // The leaf form still resolves too (belt-and-suspenders).
        assert_eq!(look("experts.switch_glu.gate_proj", Some(0)), Some((8, 64)));
        assert_eq!(look("embed_tokens", None), Some((8, 64)));
        // Absent (not listed) → None → resolves to Dense. L0 k_proj isn't
        // in the slice; L5 v_proj doesn't exist on this arch at all.
        assert_eq!(look("self_attn.k_proj", Some(0)), None);
        assert_eq!(look("self_attn.v_proj", Some(5)), None);
    }

    #[test]
    fn per_module_lookup_applies_leaf_renames() {
        // Gemma4 global-attention layers name the weight `q_proj_global`
        // in the DSL but share the on-disk leaf `self_attn.q_proj`. The
        // rename must be applied before matching the per-module key.
        let (_, _, per_module) = optiq_per_module();
        let program = Program {
            weight_leaf_renames: vec![(
                "self_attn.q_proj_global".to_string(),
                "self_attn.q_proj".to_string(),
            )],
            ..Program::default()
        };
        assert_eq!(
            lookup_widths(
                &program,
                &per_module,
                "self_attn.q_proj_global",
                Some(UnrollIndex(0))
            ),
            Some((8, 64)),
            "renamed DSL role must match the on-disk per-module key"
        );
    }

    /// Nemotron-3-Super-120B-A12B-OptiQ-2bit's per-module map, the rows of its layers 0
    /// (Mamba), 1 (a 4/4 bank), 8 (the 4/2 split bundle) and 10 (a 2/2 bank), verbatim from
    /// the checkpoint's `config.json`. The router gate and the correction bias are dense: the
    /// map does not list them.
    const NEMOTRON_SUPER_OPTIQ_SLICE: &str = r#"{
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "backbone.layers.0.mixer.in_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.0.mixer.out_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.1.mixer.switch_mlp.fc1": { "bits": 4, "group_size": 64 },
            "backbone.layers.1.mixer.switch_mlp.fc2": { "bits": 4, "group_size": 64 },
            "backbone.layers.1.mixer.shared_experts.up_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.1.mixer.shared_experts.down_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.1.mixer.fc1_latent_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.1.mixer.fc2_latent_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.8.mixer.switch_mlp.fc1": { "bits": 4, "group_size": 64 },
            "backbone.layers.8.mixer.switch_mlp.fc2": { "bits": 2, "group_size": 64 },
            "backbone.layers.8.mixer.shared_experts.up_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.8.mixer.shared_experts.down_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.8.mixer.fc1_latent_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.8.mixer.fc2_latent_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.10.mixer.switch_mlp.fc1": { "bits": 2, "group_size": 64 },
            "backbone.layers.10.mixer.switch_mlp.fc2": { "bits": 2, "group_size": 64 },
            "backbone.layers.10.mixer.shared_experts.up_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.10.mixer.shared_experts.down_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.10.mixer.fc1_latent_proj": { "bits": 4, "group_size": 64 },
            "backbone.layers.10.mixer.fc2_latent_proj": { "bits": 4, "group_size": 64 }
        }
    }"#;

    fn method_of(text: &str) -> QuantMethod {
        QuantizationConfig::parse(&json(text))
            .unwrap()
            .expect("a quantization section")
            .method
    }

    /// The nemotron-h DSL names the MoE bundle `moe`; on disk it is `mixer`.
    fn nemotron_program() -> Program {
        Program {
            weight_leaf_renames: vec![("moe".to_string(), "mixer".to_string())],
            ..Program::default()
        }
    }

    /// ONE resolver gives each routed-expert projection its own width: the 4/2 split bundle of
    /// layer 8 resolves apart — through the DSL role the step records ask by (`moe`) and the
    /// layer-0 safetensors prefix the loader plans by alike — and its neighbours resolve whole.
    #[test]
    fn affine_moe_expert_bits_resolves_each_projection_of_a_split_bundle() {
        use scratchy_subtile::subtile_ir::{ExpertBody, UngatedAct};
        let (method, program) = (method_of(NEMOTRON_SUPER_OPTIQ_SLICE), nemotron_program());
        let relu2 = ExpertBody::Ungated(UngatedAct::Relu2);
        let at = |prefix: &str, layer: u64| {
            affine_moe_expert_bits(&program, &method, prefix, Some(UnrollIndex(layer)), relu2)
        };
        for prefix in ["moe", "backbone.layers.0.mixer"] {
            assert_eq!(at(prefix, 8), Some(ExpertBits::Ungated { fc1: 4, fc2: 2 }));
            assert_eq!(at(prefix, 10), Some(ExpertBits::Ungated { fc1: 2, fc2: 2 }));
            assert_eq!(at(prefix, 1), Some(ExpertBits::Ungated { fc1: 4, fc2: 4 }));
        }
        assert_eq!(
            ExpertBits::Ungated { fc1: 4, fc2: 2 }.projections(),
            [None, Some(4), Some(2)],
            "an ungated bank has no gate; fc1 is its up projection, fc2 its down"
        );
        assert_eq!(
            ExpertBits::Ungated { fc1: 4, fc2: 2 }.leaves(),
            vec![("fc1", 4), ("fc2", 2)]
        );
    }

    /// A per-module map is authoritative: the router gate it does not list is DENSE, so no
    /// affine width is claimed for it (the fingerprint would otherwise demand a packed gate the
    /// checkpoint does not have). The section default is no stand-in.
    #[test]
    fn a_router_gate_the_per_module_map_leaves_dense_has_no_affine_width() {
        let (method, program) = (method_of(NEMOTRON_SUPER_OPTIQ_SLICE), nemotron_program());
        let gate =
            |layer| affine_role_bits(&program, &method, "moe.gate", Some(UnrollIndex(layer)));
        assert_eq!(gate(8), None);
        assert_eq!(gate(1), None);
        assert_eq!(
            affine_role_bits(
                &program,
                &method,
                "moe.shared_experts.up_proj",
                Some(UnrollIndex(8))
            ),
            Some(4)
        );
    }

    /// Without a per-module map the gated projections share the bank's width — the section
    /// default, or a `bits_overrides` suffix naming the bank — exactly as the one width the
    /// resolver returned before it was per projection.
    #[test]
    fn uniform_affine_expert_bits_are_the_banks_one_width() {
        use scratchy_subtile::subtile_ir::{ExpertBody, GatedAct, UngatedAct};
        let program = Program::default();
        let silu = ExpertBody::Gated(GatedAct::Silu);
        let uniform = method_of(r#"{"quantization": {"group_size": 64, "bits": 4}}"#);
        assert_eq!(
            affine_moe_expert_bits(&program, &uniform, "mlp", Some(UnrollIndex(3)), silu),
            Some(ExpertBits::Gated {
                gate: 4,
                up: 4,
                down: 4
            })
        );
        let relu2 = ExpertBody::Ungated(UngatedAct::Relu2);
        assert_eq!(
            affine_moe_expert_bits(&program, &uniform, "moe", None, relu2),
            Some(ExpertBits::Ungated { fc1: 4, fc2: 4 })
        );
        let overridden = method_of(
            r#"{"quantization": {"group_size": 64, "bits": 4,
                "bits_overrides": {"mlp.switch_mlp": 8}}}"#,
        );
        assert_eq!(
            affine_moe_expert_bits(&program, &overridden, "mlp", None, silu),
            Some(ExpertBits::Gated {
                gate: 8,
                up: 8,
                down: 8
            })
        );
        assert_eq!(
            affine_moe_expert_bits(&program, &QuantMethod::Ggml, "mlp", None, silu),
            None,
            "a non-affine method keeps its storage format's bits"
        );
    }

    /// A module at the checkpoint's top level (Gemma 4's drafter's `pre_projection`) is keyed by
    /// its bare name; a layered role of the same leaf is not, and a bare key names no other module
    /// it ends.
    #[test]
    fn per_module_lookup_matches_a_top_level_module() {
        let per_module = vec![
            ("model.target_embed_tokens".to_string(), (4, 64)),
            ("pre_projection".to_string(), (4, 32)),
        ];
        let program = Program::default();
        let lookup = |role, index| lookup_widths(&program, &per_module, role, index);
        assert_eq!(lookup("pre_projection", None), Some((4, 32)));
        assert_eq!(lookup("pre_projection", Some(UnrollIndex(0))), None);
        assert_eq!(lookup("post_projection", None), None);
        assert_eq!(lookup("target_embed_tokens", None), Some((4, 64)));
        assert_eq!(
            lookup("embed_tokens", None),
            None,
            "`target_embed_tokens` is not the embedding"
        );
    }

    /// Opt-in: parse the FULL upstream OptiQ `config.json` and assert
    /// the exact mixed-bit census (247 × 8-bit, 79 × 4-bit, all g64).
    /// Skips unless `SCRATCHY_OPTIQ_CONFIG` points at a downloaded copy,
    /// so it's inert in CI but validates against ground truth on demand.
    #[test]
    fn full_optiq_config_census() {
        let Ok(path) = std::env::var("SCRATCHY_OPTIQ_CONFIG") else {
            return;
        };
        let raw = std::fs::read_to_string(&path).expect("read OptiQ config");
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        let QuantMethod::Mlx {
            codes, per_module, ..
        } = qc.method
        else {
            panic!("expected Affine mixed");
        };
        let (bits, group_size) = (codes.bits(), codes.group());
        let per_module = widths(&per_module);
        assert_eq!((bits, group_size), (4, 64));
        assert_eq!(per_module.len(), 326, "one entry per quantized module");
        let n8 = per_module.iter().filter(|(_, (b, _))| *b == 8).count();
        let n4 = per_module.iter().filter(|(_, (b, _))| *b == 4).count();
        assert_eq!((n8, n4), (247, 79));
        assert!(per_module.iter().all(|(_, (_, g))| *g == 64));
    }

    /// `(path under the macro crate, parsed JSON)` of a checked-in file.
    fn checked_in(rel: &str) -> serde_json::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read"))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    /// The FULL Nemotron-3-Super-120B-A12B-OptiQ-2bit per-module map, verbatim from the
    /// checkpoint's `config.json` (`test_fixtures/`), and the per-(stem, preset) drift file the
    /// build actually compiles: they are the same map, it parses whole, and every MoE layer's
    /// projections resolve to the widths the checkpoint ships — the 4/2 split bundle on layer 8
    /// included — with the router gate dense on every one of them.
    #[test]
    fn the_full_super_optiq_map_parses_and_resolves_every_expert_projection() {
        use scratchy_subtile::subtile_ir::{ExpertBody, UngatedAct};
        let checkpoint = checked_in(
            "../../models/quantization/test_fixtures/\
             mlx-community_NVIDIA-Nemotron-3-Super-120B-A12B-OptiQ-2bit.config.json",
        );
        let drift = checked_in(
            "../../models/arch/configs/nemotron-h-latent/\
             nemotron-3-super-120b-a12b-mlx-affine-b4-g64-qembed.overrides.json",
        );
        let QuantMethod::Mlx {
            codes, per_module, ..
        } = QuantizationConfig::parse(&checkpoint)
            .unwrap()
            .expect("some")
            .method
        else {
            panic!("OptiQ is MLX affine");
        };
        let (bits, group_size) = (codes.bits(), codes.group());
        let per_module = widths(&per_module);
        assert_eq!((bits, group_size), (4, 64));
        assert_eq!(per_module.len(), 354, "one entry per quantized module");
        let at = |b: u32| per_module.iter().filter(|(_, (w, _))| *w == b).count();
        assert_eq!((at(4), at(2)), (291, 63));
        assert!(per_module.iter().all(|(_, (_, g))| *g == 64));

        // The drift file over the preset is the checkpoint's map, entry for entry.
        let mut compiled = drift.clone();
        compiled["quantization_config"]["bits"] = 4.into();
        compiled["quantization_config"]["group_size"] = 64.into();
        compiled["quantization_config"]["quant_embed"] = true.into();
        let method = QuantizationConfig::parse(&compiled)
            .unwrap()
            .expect("some")
            .method;
        let QuantMethod::Mlx {
            per_module: compiled_map,
            ..
        } = &method
        else {
            panic!("the compiled variant is MLX affine");
        };
        assert_eq!(
            &widths(compiled_map),
            &per_module,
            "the drift file drifted from the checkpoint"
        );

        let program = nemotron_program();
        let relu2 = ExpertBody::Ungated(UngatedAct::Relu2);
        let pattern = checkpoint["hybrid_override_pattern"].as_str().unwrap();
        let moe_layers: Vec<u64> = (0u64..)
            .zip(pattern.chars())
            .filter(|&(_, c)| c == 'E')
            .map(|(l, _)| l)
            .collect();
        assert_eq!(moe_layers.len(), 40);
        for &layer in &moe_layers {
            let want = match layer {
                8 => ExpertBits::Ungated { fc1: 4, fc2: 2 },
                1 | 3 | 5 | 79 | 81 | 83 | 85 | 87 => ExpertBits::Ungated { fc1: 4, fc2: 4 },
                _ => ExpertBits::Ungated { fc1: 2, fc2: 2 },
            };
            for prefix in ["moe", "backbone.layers.0.mixer"] {
                assert_eq!(
                    affine_moe_expert_bits(
                        &program,
                        &method,
                        prefix,
                        Some(UnrollIndex(layer)),
                        relu2
                    ),
                    Some(want),
                    "layer {layer} via `{prefix}`",
                );
            }
            assert_eq!(
                affine_role_bits(&program, &method, "moe.gate", Some(UnrollIndex(layer))),
                None,
                "layer {layer}: the router gate is dense"
            );
            for role in [
                "moe.shared_experts.up_proj",
                "moe.shared_experts.down_proj",
                "moe.fc1_latent_proj",
                "moe.fc2_latent_proj",
            ] {
                assert_eq!(
                    affine_role_bits(&program, &method, role, Some(UnrollIndex(layer))),
                    Some(4),
                    "layer {layer} {role}"
                );
            }
        }
        assert_eq!(affine_embed_bits(&method, "embeddings"), Some(4));
        // `lm_head` sits outside the decoder root: its key is the bare role, which the
        // dot-anchored layer candidate cannot match — resolving it dense loads the packed U32
        // as BF16 (the quantized parity-tiny's NaN logits).
        assert_eq!(
            lookup_widths(&program, &per_module, "lm_head", None),
            Some((4, 64))
        );
        assert_eq!(
            lookup_widths(&program, &per_module, "embeddings", None),
            Some((4, 64))
        );
        assert_eq!(
            lookup_widths(&program, &per_module, "head", None),
            None,
            "a top-level match is the whole key, not a suffix"
        );
    }

    /// The FULL Qwen3.5-122B-A10B OptiQ-2bit per-module map, verbatim from the
    /// checkpoint's `config.json` (`test_fixtures/`), and the per-(stem, preset) drift
    /// file the build actually compiles: they are the same map, it parses whole, and
    /// every one of the 48 MoE layers resolves to the widths the checkpoint ships —
    /// the 2/2/4 split bundle on layer 42 included — with the router gate, the shared
    /// expert and the shared-expert gate affine at the section's 4-bit (unlike
    /// Nemotron-3-Super, whose map leaves the router gate dense), and both attention
    /// families — 12 full-attention layers, 36 gated-delta-net layers — covered on
    /// their own roles.
    #[test]
    fn the_full_qwen35_122b_optiq_map_parses_and_resolves_every_projection() {
        use scratchy_subtile::subtile_ir::{ExpertBody, GatedAct};
        let checkpoint = checked_in(
            "../../models/quantization/test_fixtures/\
             mlx-community_Qwen3.5-122B-A10B-OptiQ-2bit.config.json",
        );
        let drift = checked_in(
            "../../models/arch/configs/qwen3-5-moe/\
             qwen3.5-122b-a10b-mlx-affine-b4-g64-qembed.overrides.json",
        );
        let QuantMethod::Mlx {
            codes, per_module, ..
        } = QuantizationConfig::parse(&checkpoint)
            .unwrap()
            .expect("some")
            .method
        else {
            panic!("OptiQ is MLX affine");
        };
        let (bits, group_size) = (codes.bits(), codes.group());
        let per_module = widths(&per_module);
        assert_eq!((bits, group_size), (4, 64));
        assert_eq!(per_module.len(), 614, "one entry per quantized module");
        let at = |b: u32| per_module.iter().filter(|(_, (w, _))| *w == b).count();
        assert_eq!((at(4), at(2)), (501, 113));
        assert!(per_module.iter().all(|(_, (_, g))| *g == 64));

        // The drift file over the preset is the checkpoint's map, entry for entry.
        let mut compiled = drift.clone();
        compiled["quantization_config"]["bits"] = 4.into();
        compiled["quantization_config"]["group_size"] = 64.into();
        compiled["quantization_config"]["quant_embed"] = true.into();
        let method = QuantizationConfig::parse(&compiled)
            .unwrap()
            .expect("some")
            .method;
        let QuantMethod::Mlx {
            per_module: compiled_map,
            ..
        } = &method
        else {
            panic!("the compiled variant is MLX affine");
        };
        assert_eq!(
            &widths(compiled_map),
            &per_module,
            "the drift file drifted from the checkpoint"
        );

        // Every layer is MoE. The routed experts run 2-bit on layers 5-42 — layer 42's
        // down_proj split back to 4-bit — and whole 4-bit on the outer layers, through
        // the DSL bundle root and the layer-templated safetensors prefix alike.
        let program = Program::default();
        let silu = ExpertBody::Gated(GatedAct::Silu);
        let layer_types: Vec<&str> = checkpoint["text_config"]["layer_types"]
            .as_array()
            .expect("the wrapper nests layer_types under text_config")
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(layer_types.len(), 48);
        for (layer, kind) in layer_types.iter().enumerate() {
            let layer = layer as u64;
            let want = match layer {
                5..=41 => ExpertBits::Gated {
                    gate: 2,
                    up: 2,
                    down: 2,
                },
                42 => ExpertBits::Gated {
                    gate: 2,
                    up: 2,
                    down: 4,
                },
                _ => ExpertBits::Gated {
                    gate: 4,
                    up: 4,
                    down: 4,
                },
            };
            for prefix in ["mlp", "language_model.model.layers.0.mlp"] {
                assert_eq!(
                    affine_moe_expert_bits(
                        &program,
                        &method,
                        prefix,
                        Some(UnrollIndex(layer)),
                        silu
                    ),
                    Some(want),
                    "layer {layer} via `{prefix}`",
                );
            }
            // The router gate, the shared expert and the shared-expert gate are affine
            // at the section's 4-bit.
            for role in [
                "mlp.gate",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj",
                "mlp.shared_expert_gate",
            ] {
                assert_eq!(
                    affine_role_bits(&program, &method, role, Some(UnrollIndex(layer))),
                    Some(4),
                    "layer {layer} {role}"
                );
            }
            let attn_roles: &[&str] = if *kind == "full_attention" {
                &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                ]
            } else {
                assert_eq!(*kind, "linear_attention");
                &[
                    "linear_attn.in_proj_a",
                    "linear_attn.in_proj_b",
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.out_proj",
                ]
            };
            for role in attn_roles {
                assert_eq!(
                    affine_role_bits(&program, &method, role, Some(UnrollIndex(layer))),
                    Some(4),
                    "layer {layer} {role}"
                );
            }
        }
        assert_eq!(affine_embed_bits(&method, "embed_tokens"), Some(4));
        // `lm_head` ships under the wrapper's root (`language_model.lm_head`), which
        // the dot-anchored suffix candidate still resolves.
        assert_eq!(
            lookup_widths(&program, &per_module, "lm_head", None),
            Some((4, 64))
        );
    }

    /// The embedding table is whatever the `embed(..)` op gathers from, by role: a per-module
    /// map or a `bits_overrides` suffix names Nemotron-H's `backbone.embeddings` the way it names
    /// the llama fleet's `model.embed_tokens`, and neither name stands in for the other.
    #[test]
    fn the_embedding_table_is_named_by_its_role() {
        assert!(names_embed("backbone.embeddings", "embeddings"));
        assert!(names_embed("embed_tokens", "embed_tokens"));
        assert!(names_embed(
            "language_model.model.embed_tokens",
            "embed_tokens"
        ));
        assert!(names_embed("embeddings", "model.embeddings"));
        assert!(!names_embed("backbone.embeddings", "embed_tokens"));
        assert!(!names_embed("model.tok_embeddings", "embeddings"));
        let method = QuantMethod::Mlx {
            codes: affine(2, 64),
            quantize_embed: false,
            bits_overrides: Vec::new(),
            per_module: vec![("backbone.embeddings".to_string(), affine(8, 64))],
        };
        assert_eq!(affine_embed_bits(&method, "embeddings"), Some(8));
        assert_eq!(affine_embed_bits(&method, "embed_tokens"), Some(2));
    }

    #[test]
    fn rejects_per_module_bad_bits() {
        // A per-module width other than 4/8 must reject (no kernel).
        let v = json(
            r#"{"quantization": {"bits": 4, "group_size": 64,
                "language_model.model.layers.0.mlp.gate_proj": {"bits": 6, "group_size": 64}}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField {
                field: "quantization.<module>.bits",
                ..
            })
        ));
    }

    #[test]
    fn accepts_8bit_default_and_rejects_non_affine_mode() {
        // 8-bit section default is allowed; a non-affine mode rejects.
        assert!(
            QuantizationConfig::parse(&json(
                r#"{"quantization": {"bits": 8, "group_size": 64, "mode": "affine"}}"#
            ))
            .is_ok()
        );
        assert!(matches!(
            QuantizationConfig::parse(&json(
                r#"{"quantization": {"bits": 4, "group_size": 64, "mode": "mxfp4"}}"#
            )),
            Err(ParseError::BadField { field: "mode", .. })
        ));
    }

    #[test]
    fn affine_bits_overrides_rejects_unknown_width() {
        let v = json(
            r#"{
                "quantization_config": {
                    "bits": 4,
                    "group_size": 64,
                    "bits_overrides": { "mlp.gate_proj": 6 }
                }
            }"#,
        );
        assert!(QuantizationConfig::parse(&v).is_err());
    }

    /// gpt-oss's proper low-bit recipes: a 2/3-bit expert DEFAULT with
    /// attention/embed/lm_head widened to 4 and the router to 8. The
    /// override width may sit on EITHER side of the section default —
    /// the 8-only law predated the first downward-override preset.
    #[test]
    fn parses_affine_bits_overrides_below_the_default() {
        let v = json(
            r#"{
                "quantization_config": {
                    "bits": 2,
                    "group_size": 64,
                    "quant_embed": true,
                    "bits_overrides": {
                        "embed_tokens": 4,
                        "lm_head": 4,
                        "mlp.router": 8,
                        "self_attn.q_proj": 4
                    }
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        let QuantMethod::Mlx {
            codes,
            quantize_embed,
            ref bits_overrides,
            ..
        } = qc.method
        else {
            panic!("expected Affine, got {:?}", qc.method);
        };
        let (bits, group_size) = (codes.bits(), codes.group());
        let bits_overrides = override_bits(bits_overrides);
        assert_eq!((bits, group_size), (2, 64));
        assert!(quantize_embed);
        assert_eq!(
            bits_overrides.as_slice(),
            [
                ("embed_tokens".to_string(), 4),
                ("lm_head".to_string(), 4),
                ("mlp.router".to_string(), 8),
                ("self_attn.q_proj".to_string(), 4),
            ],
            "overrides arrive sorted (parser sorts for a deterministic signature)",
        );
    }

    /// `affine_embed_bits` must mirror the untied `embed_tokens` arm of
    /// `storage_format_for_weight`: per-module entry first, then a
    /// `bits_overrides` entry naming the embed, else the section default.
    /// A drift between the two computes the fingerprint's embed-shape
    /// literal at a width the loader never reads.
    #[test]
    fn affine_embed_bits_honors_the_override_law() {
        let method = QuantMethod::Mlx {
            codes: affine(2, 64),
            quantize_embed: true,
            bits_overrides: vec![("embed_tokens".to_string(), affine(4, 64))],
            per_module: Vec::new(),
        };
        assert_eq!(affine_embed_bits(&method, "embed_tokens"), Some(4));

        // The per-module map outranks the override (OptiQ precedence).
        let method = QuantMethod::Mlx {
            codes: affine(2, 64),
            quantize_embed: true,
            bits_overrides: vec![("embed_tokens".to_string(), affine(4, 64))],
            per_module: vec![("model.embed_tokens".to_string(), affine(8, 64))],
        };
        assert_eq!(affine_embed_bits(&method, "embed_tokens"), Some(8));

        // No override, no per-module entry: the section default.
        let method = QuantMethod::Mlx {
            codes: affine(2, 64),
            quantize_embed: true,
            bits_overrides: Vec::new(),
            per_module: Vec::new(),
        };
        assert_eq!(affine_embed_bits(&method, "embed_tokens"), Some(2));
    }

    #[test]
    fn parses_awq_gemm_with_modules_to_not_convert() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": true,
                    "version": "gemm",
                    "modules_to_not_convert": ["lm_head"]
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Awq {
                bits: 4,
                group_size: 128,
                zero_point: true,
                version: AwqVersion::Gemm,
            }
        ));
        assert_eq!(qc.modules_to_not_convert, vec!["lm_head".to_string()]);
    }

    #[test]
    fn parses_awq_marlin_packed() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "version": "marlin"
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().unwrap();
        assert!(matches!(
            qc.method,
            QuantMethod::Awq {
                version: AwqVersion::Marlin,
                ..
            }
        ));
        // Defaults: zero_point is `true` in AutoAWQ when omitted.
        assert!(matches!(
            qc.method,
            QuantMethod::Awq {
                zero_point: true,
                ..
            }
        ));
    }

    #[test]
    fn rejects_unknown_method() {
        let v = json(r#"{"quantization_config": {"quant_method": "smoothquant"}}"#);
        let err = QuantizationConfig::parse(&v).unwrap_err();
        assert!(matches!(err, ParseError::UnsupportedMethod(ref s) if s == "smoothquant"));
    }

    #[test]
    fn parses_fp8_dynamic_per_tensor() {
        // Default activation_scheme is "dynamic"; absent
        // `weight_block_size` → per-tensor.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic"
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Fp8 {
                scheme: Fp8ActivationScheme::Dynamic,
                block_size: None,
            }
        ));
    }

    #[test]
    fn parses_fp8_static_per_tensor() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "fp8",
                    "activation_scheme": "static",
                    "ignored_layers": ["lm_head"]
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().unwrap();
        assert!(matches!(
            qc.method,
            QuantMethod::Fp8 {
                scheme: Fp8ActivationScheme::Static,
                block_size: None,
            }
        ));
    }

    #[test]
    fn parses_fp8_block_128x128() {
        // DeepSeek-V3 style blockwise FP8.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128]
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().unwrap();
        assert!(matches!(
            qc.method,
            QuantMethod::Fp8 {
                scheme: Fp8ActivationScheme::Dynamic,
                block_size: Some([128, 128]),
            }
        ));
    }

    #[test]
    fn rejects_fp8_bad_block_size() {
        let v =
            json(r#"{"quantization_config": {"quant_method": "fp8", "weight_block_size": [128]}}"#);
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField {
                field: "weight_block_size",
                ..
            })
        ));
    }

    #[test]
    fn rejects_fp8_unknown_activation_scheme() {
        let v = json(
            r#"{"quantization_config": {"quant_method": "fp8", "activation_scheme": "channelwise"}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField {
                field: "activation_scheme",
                ..
            })
        ));
    }

    #[test]
    fn parses_gptq_defaults() {
        // `desc_act` and `sym` default per AutoGPTQ: `sym = true`,
        // `desc_act = false`. `layout` is AutoGPTQ's native `.qweight`
        // for any `quant_method: "gptq"`.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Gptq {
                bits: 4,
                group_size: 128,
                desc_act: false,
                sym: true,
                layout: GptqLayout::Qweight,
            }
        ));
    }

    #[test]
    fn parses_gptq_desc_act_asym() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "desc_act": true,
                    "sym": false
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().unwrap();
        assert!(matches!(
            qc.method,
            QuantMethod::Gptq {
                desc_act: true,
                sym: false,
                layout: GptqLayout::Qweight,
                ..
            }
        ));
    }

    #[test]
    fn parses_gptq_per_channel_group_size_neg_one() {
        // AutoGPTQ uses `group_size: -1` to mean per-channel; we
        // collapse that to `group_size: 0` so the loader picks
        // `scale_perm_single` on the Marlin side.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": -1
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().unwrap();
        assert!(matches!(qc.method, QuantMethod::Gptq { group_size: 0, .. }));
    }

    #[test]
    fn parses_compressed_tensors_int4() {
        // Neural Magic / RedHatAI compressed-tensors INT4: honored
        // as GPTQ with `layout: WeightPacked`. `ignore` is CT's
        // `modules_to_not_convert` spelling.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "ignore": ["lm_head"],
                    "config_groups": {
                        "group_0": {
                            "weights": {
                                "type": "int",
                                "num_bits": 4,
                                "group_size": 128,
                                "symmetric": true
                            }
                        }
                    }
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Gptq {
                bits: 4,
                group_size: 128,
                desc_act: false,
                sym: true,
                layout: GptqLayout::WeightPacked,
            }
        ));
        assert_eq!(qc.modules_to_not_convert, vec!["lm_head".to_string()]);
    }

    #[test]
    fn rejects_compressed_tensors_unsupported_type() {
        // INT8 and other yet-unsupported CT variants reject so they
        // don't silently fall into an unrelated path.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g": {
                            "weights": {"type": "int", "num_bits": 8}
                        }
                    }
                }
            }"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::UnsupportedMethod(_))
        ));
    }

    #[test]
    fn parses_compressed_tensors_fp8_dynamic_per_tensor() {
        // RedHatAI / Neural Magic FP8-dynamic shape: `type: "float"`,
        // `num_bits: 8`, `input_activations.dynamic: true`.
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "float-quantized",
                    "ignore": ["lm_head"],
                    "config_groups": {
                        "group_0": {
                            "weights": {
                                "type": "float",
                                "num_bits": 8,
                                "symmetric": true,
                                "strategy": "channel"
                            },
                            "input_activations": {
                                "type": "float",
                                "num_bits": 8,
                                "dynamic": true,
                                "strategy": "token"
                            },
                            "targets": ["Linear"]
                        }
                    }
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Fp8 {
                scheme: Fp8ActivationScheme::Dynamic,
                block_size: None,
            }
        ));
        assert_eq!(qc.modules_to_not_convert, vec!["lm_head".to_string()]);
    }

    #[test]
    fn parses_compressed_tensors_fp8_static() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g": {
                            "weights": {"type": "float", "num_bits": 8},
                            "input_activations": {"type": "float", "num_bits": 8, "dynamic": false}
                        }
                    }
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Fp8 {
                scheme: Fp8ActivationScheme::Static,
                block_size: None,
            }
        ));
    }

    #[test]
    fn parses_compressed_tensors_fp8_blockwise() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g": {
                            "weights": {
                                "type": "float",
                                "num_bits": 8,
                                "strategy": "block",
                                "block_structure": [128, 128]
                            }
                        }
                    }
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Fp8 {
                scheme: Fp8ActivationScheme::Dynamic,
                block_size: Some([128, 128]),
            }
        ));
    }

    #[test]
    fn parses_bitsandbytes_nf4() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": true,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_use_double_quant": true,
                    "llm_int8_skip_modules": ["lm_head"]
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().expect("some");
        assert!(matches!(
            qc.method,
            QuantMethod::Bnb4 {
                quant_type: BnbQuantType::NF4,
                blocksize: 64,
            }
        ));
    }

    #[test]
    fn parses_bitsandbytes_fp4() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": true,
                    "bnb_4bit_quant_type": "fp4"
                }
            }"#,
        );
        let qc = QuantizationConfig::parse(&v).unwrap().unwrap();
        assert!(matches!(
            qc.method,
            QuantMethod::Bnb4 {
                quant_type: BnbQuantType::FP4,
                ..
            }
        ));
    }

    #[test]
    fn rejects_bitsandbytes_8bit() {
        let v = json(
            r#"{
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": false
                }
            }"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::UnsupportedMethod(_))
        ));
    }

    #[test]
    fn rejects_gptq_bad_group_size() {
        let v = json(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 0}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField {
                field: "group_size",
                ..
            })
        ));
    }

    #[test]
    fn rejects_non_4bit_gptq() {
        let v = json(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 8, "group_size": 128}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField { field: "bits", .. })
        ));
    }

    #[test]
    fn rejects_non_4bit_awq() {
        let v = json(
            r#"{"quantization_config": {"quant_method": "awq", "bits": 8, "group_size": 128}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField { field: "bits", .. })
        ));
    }

    #[test]
    fn rejects_bad_version() {
        let v = json(
            r#"{"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "bogus"}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::BadField {
                field: "version",
                ..
            })
        ));
    }
    /// `same_storage_format` is what the build-time completion registry uses to
    /// decide whether a Hub candidate is loadable by THIS build, so the cases
    /// that matter are the ones the Hub's own `filter=` tags conflate.
    fn method(s: &str) -> QuantMethod {
        QuantizationConfig::parse(&json(s)).unwrap().unwrap().method
    }

    #[test]
    fn affine_matches_only_same_bits_and_group_size() {
        // A `filter=mlx` search returns every MLX repo regardless of width; a
        // compiled `mlx-affine-b4-g64` preset can load exactly the 4-bit g64 ones.
        let b4g64 = method(r#"{"quantization_config": {"bits": 4, "group_size": 64}}"#);
        let also_b4g64 = method(r#"{"quantization_config": {"bits": 4, "group_size": 64}}"#);
        // 8-bit, not 6: the parser only accepts a 4- or 8-bit affine default, so
        // a 6-bit MLX repo never reaches this comparison — it fails `parse` and
        // the registry drops it as unloadable, which is also correct.
        let b8g64 = method(r#"{"quantization_config": {"bits": 8, "group_size": 64}}"#);
        let b4g128 = method(r#"{"quantization_config": {"bits": 4, "group_size": 128}}"#);

        assert!(b4g64.same_storage_format(&also_b4g64));
        assert!(
            !b4g64.same_storage_format(&b8g64),
            "8-bit is a different format"
        );
        assert!(
            !b4g64.same_storage_format(&b4g128),
            "g128 is a different format"
        );
    }

    #[test]
    fn affine_ignores_per_checkpoint_bookkeeping() {
        // `bits_overrides` / `quantize_embed` describe ONE checkpoint, not the
        // storage format — an OptiQ-style sibling is still loadable 4-bit g64.
        let plain = method(r#"{"quantization_config": {"bits": 4, "group_size": 64}}"#);
        let overridden = method(
            r#"{"quantization_config": {
                "bits": 4, "group_size": 64,
                "bits_overrides": {"mlp.gate_proj": 8}
            }}"#,
        );
        assert!(plain.same_storage_format(&overridden));
    }

    #[test]
    fn gptq_sym_mismatch_is_a_different_format() {
        let sym = method(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 4,
                "group_size": 128, "sym": true}}"#,
        );
        let asym = method(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 4,
                "group_size": 128, "sym": false}}"#,
        );
        assert!(!sym.same_storage_format(&asym));
        assert!(sym.same_storage_format(&sym.clone()));
    }

    /// axteam/Qwen3.8-27B-FP8-dynamic's whole `ignore` list, verbatim: each regex keeps what the
    /// checkpoint stores bf16 dense and leaves every fp8 projection quantized, on the paths the
    /// compiled loader reads (`language_model.model.…`) and on HF's own (`model.language_model.…`).
    #[test]
    fn axteams_regex_ignores_match_as_compressed_tensors_does() {
        let ignore: Vec<String> = serde_json::from_str(
            r#"["lm_head", "re:.*embed_tokens.*", "re:(model\\.)?visual\\..*",
                "re:.*\\bmtp\\..*", "re:.*mtp\\.layers\\..*", "re:.*\\.gate$",
                "re:.*shared_expert_gate$", "re:.*norm.*", "re:.*linear_attn\\.conv1d.*",
                "re:.*linear_attn\\.A_log$", "re:.*linear_attn\\.dt_bias$"]"#,
        )
        .unwrap();
        assert_eq!(ignore.len(), 11);
        let ignore: Vec<IgnoreEntry> = (ignore.iter())
            .map(|e| IgnoreEntry::parse(e).unwrap())
            .collect();
        let ignored = |dotted: &str, module: &str| {
            (ignore.iter()).any(|e| e.names(dotted, || module.to_string()))
        };
        let l = "language_model.model.layers.3";
        for (dotted, module) in [
            ("lm_head", "lm_head".to_string()),
            (
                "embed_tokens",
                "language_model.model.embed_tokens".to_string(),
            ),
            (
                "blocks.0.attn.qkv",
                "vision_tower.blocks.0.attn.qkv".to_string(),
            ),
            (
                "blocks.0.attn.qkv",
                "model.visual.blocks.0.attn.qkv".to_string(),
            ),
            ("fc", "mtp.fc".to_string()),
            ("mlp.gate_proj", "mtp.layers.0.mlp.gate_proj".to_string()),
            ("mlp.gate", format!("{l}.mlp.gate")),
            (
                "mlp.shared_expert_gate",
                format!("{l}.mlp.shared_expert_gate"),
            ),
            ("input_layernorm", format!("{l}.input_layernorm")),
            ("self_attn.q_norm", format!("{l}.self_attn.q_norm")),
            ("linear_attn.norm", format!("{l}.linear_attn.norm")),
            ("linear_attn.conv1d", format!("{l}.linear_attn.conv1d")),
            ("linear_attn.A_log", format!("{l}.linear_attn.A_log")),
            ("linear_attn.dt_bias", format!("{l}.linear_attn.dt_bias")),
        ] {
            assert!(ignored(dotted, &module), "{module} must stay dense");
        }
        for (dotted, module) in [
            ("self_attn.q_proj", format!("{l}.self_attn.q_proj")),
            ("self_attn.o_proj", format!("{l}.self_attn.o_proj")),
            ("mlp.gate_proj", format!("{l}.mlp.gate_proj")),
            ("mlp.down_proj", format!("{l}.mlp.down_proj")),
            (
                "linear_attn.in_proj_qkv",
                format!("{l}.linear_attn.in_proj_qkv"),
            ),
            (
                "linear_attn.in_proj_a",
                format!("{l}.linear_attn.in_proj_a"),
            ),
            (
                "linear_attn.in_proj_b",
                format!("{l}.linear_attn.in_proj_b"),
            ),
            ("linear_attn.out_proj", format!("{l}.linear_attn.out_proj")),
            (
                "mlp.gate_proj",
                "model.language_model.layers.3.mlp.gate_proj".to_string(),
            ),
        ] {
            assert!(!ignored(dotted, &module), "{module} must stay fp8");
        }
    }

    /// Qwen3.6-35B-A3B-FP8-dynamic's MTP entry, `re:^mtp.*`: anchored at the start, so it names
    /// the head's own modules and no decoder module whose path merely contains `mtp`.
    #[test]
    fn a_regex_ignore_is_anchored_at_the_start() {
        let entry = |e: &str| IgnoreEntry::parse(e).unwrap();
        let mtp = |module: &str| entry("re:^mtp.*").names("", || module.to_string());
        assert!(mtp("mtp.fc"));
        assert!(mtp("mtp.layers.0.mlp.experts"));
        assert!(!mtp("language_model.model.layers.0.mlp.gate"));
        assert!(!mtp("language_model.mtp.fc"));
        // `re.match` is not `re.fullmatch`: a prefix match is enough.
        assert!(entry("re:lm").names("", || "lm_head".to_string()));
    }

    /// A `re:` entry whose pattern does not compile is a load error naming it.
    #[test]
    fn a_bad_regex_ignore_is_a_load_error() {
        let bad = QuantizationConfig::parse(&serde_json::json!({"quantization_config": {
            "quant_method": "fp8", "ignore": ["re:(unclosed"]}}));
        assert!(
            matches!(&bad, Err(ParseError::BadIgnorePattern { entry, .. }) if entry == "re:(unclosed"),
            "{bad:?}"
        );
    }

    /// A plain entry keeps the suffix rule on the DSL path, never read as a regex: a suffix hit
    /// reads no checkpoint path, and a miss reads it only to compare it whole.
    #[test]
    fn a_plain_ignore_keeps_the_suffix_rule() {
        let entry = |e: &str| IgnoreEntry::parse(e).unwrap();
        let unread = || -> String { panic!("a suffix hit reads no checkpoint path") };
        assert!(entry("router.proj").names("router.proj", unread));
        assert!(entry("mlp.gate").names("mlp.gate", unread));
        let at = |dotted: &str| format!("language_model.model.layers.3.{dotted}");
        let names = |e: &str, dotted: &str| entry(e).names(dotted, || at(dotted));
        assert!(!names("mlp.gate", "mlp.shared_expert_gate"));
        assert!(!names("mlp.gate", "mlp.gate_proj"));
        assert!(!names(".*gate", "mlp.gate"));
    }

    /// A plain entry names a weight by its whole checkpoint module path, as compressed-tensors
    /// names one (RedHatAI's per-layer lists), under either spelling the loader reads, and never by
    /// part of one.
    #[test]
    fn a_plain_ignore_names_a_whole_module() {
        let module = "language_model.model.layers.3.mlp.gate";
        let names = |e: &str| {
            IgnoreEntry::parse(e)
                .unwrap()
                .names("", || module.to_string())
        };
        assert!(names("model.language_model.layers.3.mlp.gate"));
        assert!(names("language_model.model.layers.3.mlp.gate"));
        assert!(!names("model.language_model.layers.4.mlp.gate"));
        assert!(!names("model.language_model.layers.3.mlp"));
        assert!(!names("layers.3.mlp.gate"));
    }

    #[test]
    fn ggml_matches_itself_and_variants_never_cross() {
        let ggml = method(r#"{"quantization_config": {"quant_method": "gguf"}}"#);
        let affine = method(r#"{"quantization_config": {"bits": 4, "group_size": 64}}"#);
        assert!(ggml.same_storage_format(&ggml.clone()));
        assert!(!ggml.same_storage_format(&affine));
        assert!(!affine.same_storage_format(&ggml));
    }
}
