// SPDX-License-Identifier: Apache-2.0
//! Read a config's `scheme` (its preset's, with a checkpoint's drift merged over it) and resolve
//! the storage format of every weight the DSL references.
//!
//! A scheme names storages of `crates/models/quantization/schemes.json` — the tensors a weight
//! stores, as data — at the parameters it gives them: one for every quantized weight, others for
//! path suffixes (`overrides`) or, authoritatively, per checkpoint module (`modules`), with the
//! modules it leaves dense (`ignore`). A config with no scheme is dense.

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
    /// An MLX storage format ([`scratchy_tensors::codes`]'s rows), at the code width and group
    /// the weight is written at. MLX-affine: the packed `<prefix>.weight` (`U32`, `[N, K·bits/32]`)
    /// beside per-group `<prefix>.scales` / `<prefix>.biases` in the checkpoint's scale dtype.
    /// MXFP4: `.weight` `U32` E2M1 codes (two a byte), `.scales` `U8` E8M0 exponents, no
    /// `.biases`, read on device as written (the exponent is a scale in the kernel).
    Mlx(scratchy_tensors::Codes),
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

/// A config's quantization, read from its `scheme` ([`QuantizationConfig::parse`]).
#[derive(Clone, Debug)]
pub struct QuantizationConfig {
    pub method: QuantMethod,
    /// The scheme's `ignore`: suffix-matched against a weight's dotted path, each entry that
    /// matches keeps that weight in `StorageFormat::Dense` (`["lm_head"]` leaves the output
    /// projection unquantized). An entry spelled `re:<pattern>` is a regex instead
    /// ([`ignore_entry_matches`]).
    pub modules_to_not_convert: Vec<String>,
    /// Whether the checkpoint quantizes its KV cache ([`KvCacheScheme`]).
    pub kv_cache_scheme: KvCacheScheme,
    /// Every storage the scheme states (its default, overrides and modules), each once.
    pub storages: Vec<Storage>,
    /// How its exporter lays out a MoE's experts (the scheme's `experts`).
    pub experts: ExpertLayout,
}

/// How a quantized checkpoint holds an expert bank's projections: the exporter's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLayout {
    /// Each projection's experts one `[E, N, K]` tensor (mlx_lm).
    Stacked,
    /// Each expert's own `[N, K]` tensor (llm-compressor).
    PerExpert,
}

/// A `scheme` block's `experts`.
fn expert_layout(
    scheme: &serde_json::Map<String, serde_json::Value>,
) -> Result<ExpertLayout, ParseError> {
    match scheme.get("experts").and_then(|v| v.as_str()) {
        Some("stacked") => Ok(ExpertLayout::Stacked),
        Some("per_expert") => Ok(ExpertLayout::PerExpert),
        _ => Err(ParseError::BadField {
            field: "scheme.experts",
            reason: "missing, or neither `stacked` nor `per_expert`",
        }),
    }
}

/// ⭐ THE CHECKPOINT'S KV CACHE SCHEME — the scheme's `kv_cache`, compressed-tensors'
/// `quantization_config.kv_cache_scheme` as vLLM reads it (`config.get("kv_cache_scheme")`,
/// `compressed_tensors.py:262`): absent is `Absent`; an object is `Stated`, a per-tensor (k, v) scale pair per layer whose values
/// the checkpoint's tensors hold (`….self_attn.{k,v}_scale`, vLLM's `maybe_remap_kv_scale_name`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheScheme {
    Absent,
    Stated,
}

/// The weight form a scheme's storages take ([`Storage::form`]): unpacked 8-bit float codes, or
/// packed codes of a [`scratchy_tensors::codes`] row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantMethod {
    Fp8 {
        scheme: Fp8ActivationScheme,
        block_size: Option<[u32; 2]>,
    },
    /// Packed codes (MLX-affine, MXFP4).
    ///
    /// `quantize_embed` (the scheme's `embedding`) distinguishes two `mlx_lm.convert` conventions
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
        /// The scheme default's storage: MLX-affine at its `bits` and `group_size`, or another
        /// packed storage (gpt-oss OptiQ's MXFP4, whose expert banks a map leaves unlisted are
        /// stored at it).
        codes: scratchy_tensors::Codes,
        quantize_embed: bool,
        /// The scheme's `overrides`, keyed by dotted-path SUFFIX (e.g. `"mlp.gate_proj"` at
        /// 8 bits). Sorted for determinism. Gemma4-12B ships its MLP projections at 8-bit g64
        /// while the attention projections + embed stay 4-bit (the `mlx-affine-b4-g64-mlp8`
        /// preset). Empty for every uniform-bits checkpoint. An entry states its own parameters
        /// over the default's.
        bits_overrides: Vec<(String, scratchy_tensors::Codes)>,
        /// Mixed / dynamic quantization, the scheme's `modules` (an MLX checkpoint's own
        /// `quantization` dict): a per-MODULE entry keyed by the exact on-disk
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
        /// default + `overrides` path. Each entry is the storage it states, at its own width and
        /// group.
        per_module: Vec<(String, scratchy_tensors::Codes)>,
    },
}

/// Errors from reading a config's `scheme` ([`QuantizationConfig::parse`]) or a storage of
/// `schemes.json` it names. Each names the block, key or storage at fault; it surfaces as a
/// `compile_error!` in the macro drive.
#[derive(Debug)]
pub enum ParseError {
    /// A block that must be an object is not one.
    NotAnObject(&'static str),
    /// A block states a key the schema does not have.
    UnknownKey { block: &'static str, key: String },
    /// A scheme names a storage `schemes.json` does not define.
    UnknownStorage(String),
    /// A storage's parameter is given that it does not declare, is missing, or takes a value
    /// outside the ones it declares.
    Param {
        storage: String,
        param: String,
        reason: &'static str,
    },
    /// A field is malformed.
    BadField {
        field: &'static str,
        reason: &'static str,
    },
    /// A storage of `schemes.json` is malformed.
    BadStorage { storage: String, reason: String },
    /// A storage no weight form of the compiler takes (its codes and scales match no
    /// `scratchy_tensors::codes` row, and are not unpacked 8-bit floats).
    Untaken(String),
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAnObject(block) => write!(f, "`{block}` is not an object"),
            Self::UnknownKey { block, key } => write!(f, "`{block}` has no key `{key}`"),
            Self::UnknownStorage(s) => {
                write!(f, "storage `{s}` is not defined in schemes.json")
            }
            Self::Param {
                storage,
                param,
                reason,
            } => write!(f, "storage `{storage}`, parameter `{param}`: {reason}"),
            Self::BadField { field, reason } => write!(f, "`{field}`: {reason}"),
            Self::BadStorage { storage, reason } => {
                write!(f, "schemes.json, storage `{storage}`: {reason}")
            }
            Self::Untaken(s) => write!(
                f,
                "storage `{s}` is neither packed codes of a `scratchy_tensors::codes` row nor \
                 unpacked 8-bit float codes"
            ),
        }
    }
}

impl std::error::Error for ParseError {}

/// Every storage a scheme can name: `crates/models/quantization/schemes.json`, read by
/// [`Storage::instantiate`].
const STORAGES: &str = include_str!("../../../models/quantization/schemes.json");

fn storages() -> &'static serde_json::Map<String, serde_json::Value> {
    static PARSED: std::sync::OnceLock<serde_json::Map<String, serde_json::Value>> =
        std::sync::OnceLock::new();
    PARSED.get_or_init(|| match serde_json::from_str(STORAGES) {
        Ok(serde_json::Value::Object(map)) => map,
        _ => panic!("crates/models/quantization/schemes.json is not a JSON object"),
    })
}

pub use scratchy_tensors::stored::Number;

/// The number format `text` names (`e4m3`, `ue8m0`, `u4`, `i8`); `None` for no number.
fn parse_number(text: &str) -> Option<Number> {
    let width = |s: &str| s.parse::<u8>().ok().filter(|&n| n > 0);
    let float = |s: &str, signed| {
        let (exp, man) = s.strip_prefix('e')?.split_once('m')?;
        Some(Number::Float {
            signed,
            exp: width(exp)?,
            man: man.parse().ok()?,
        })
    };
    match text.as_bytes() {
        [b'u', b'e', ..] => float(&text[1..], false),
        [b'e', ..] => float(text, true),
        [b'u', ..] => width(&text[1..]).map(Number::Uint),
        [b'i', ..] => width(&text[1..]).map(Number::Int),
        _ => None,
    }
}

pub use scratchy_tensors::stored::{Axis, CodesElem, Extent, ScaleElem};

/// A weight's codes: the tensor at `suffix`, each code an `elem`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CodesTensor {
    pub suffix: String,
    pub elem: CodesElem,
}

/// A scale or offset tensor: one `elem` per `block` of the operand.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Blocked {
    pub suffix: String,
    pub elem: ScaleElem,
    pub block: [Extent; 2],
}

/// Whether a storage holds a tensor of one element per block (a scale, an offset).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Blocks {
    Absent,
    Stored(Blocked),
}

/// Where an activation quant's scale comes from.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ActScale {
    /// Computed from the activation at forward time.
    Computed,
    /// The checkpoint's tensor at this suffix.
    Stored(String),
}

/// Whether a storage quantizes the activation a weight multiplies.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Act {
    Unquantized,
    Quantized {
        elem: Number,
        block: [Extent; 2],
        scale: ActScale,
    },
}

/// A storage of `schemes.json` at the parameters a scheme gives it: the tensors a weight stored
/// so holds. `w = decode(codes) (· scale[block]) (+ offset[block])`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Storage {
    pub name: String,
    pub params: Vec<(String, u32)>,
    pub codes: CodesTensor,
    pub scale: Blocks,
    pub offset: Blocks,
    pub act: Act,
}

impl Storage {
    /// The storage `name` of `schemes.json` at `params` ([`Self::instantiate_in`]).
    pub fn instantiate(name: &str, params: Vec<(String, u32)>) -> Result<Self, ParseError> {
        Self::instantiate_in(storages(), name, params)
    }

    /// The storage `name` of `defs` at `params`. Every parameter it declares is given, at one of
    /// the values it declares, and none other.
    fn instantiate_in(
        defs: &serde_json::Map<String, serde_json::Value>,
        name: &str,
        params: Vec<(String, u32)>,
    ) -> Result<Self, ParseError> {
        let def = defs
            .get(name)
            .and_then(|d| d.as_object())
            .ok_or_else(|| ParseError::UnknownStorage(name.to_string()))?;
        let bad = |reason: String| ParseError::BadStorage {
            storage: name.to_string(),
            reason,
        };
        let declared = match def.get("params") {
            None => serde_json::Map::new(),
            Some(serde_json::Value::Object(p)) => p.clone(),
            Some(_) => return Err(bad("`params` is not an object".into())),
        };
        let param_err = |param: &str, reason| ParseError::Param {
            storage: name.to_string(),
            param: param.to_string(),
            reason,
        };
        for (param, value) in &params {
            let allowed = declared
                .get(param)
                .ok_or_else(|| param_err(param, "the storage declares no such parameter"))?;
            let allowed = allowed
                .as_array()
                .ok_or_else(|| bad(format!("parameter `{param}` lists no values")))?;
            if !allowed
                .iter()
                .any(|v| v.as_u64() == Some(u64::from(*value)))
            {
                return Err(param_err(param, "a value the storage does not declare"));
            }
        }
        if let Some(missing) = declared
            .keys()
            .find(|p| !params.iter().any(|(q, _)| q == *p))
        {
            return Err(param_err(missing, "not given"));
        }
        for key in def.keys() {
            if !matches!(
                key.as_str(),
                "params" | "codes" | "scale" | "offset" | "act"
            ) {
                return Err(bad(format!("no key `{key}`")));
            }
        }
        // `{param}` in a string is the parameter's value.
        let text = |v: &serde_json::Value, what: &str| -> Result<String, ParseError> {
            let mut s = v
                .as_str()
                .ok_or_else(|| bad(format!("{what} is not a string")))?
                .to_string();
            for (param, value) in &params {
                s = s.replace(&format!("{{{param}}}"), &value.to_string());
            }
            Ok(s)
        };
        let role = |key: &str| -> Result<&serde_json::Map<String, serde_json::Value>, ParseError> {
            def.get(key)
                .and_then(|r| r.as_object())
                .ok_or_else(|| bad(format!("`{key}` is missing or not an object")))
        };
        fn field<'a>(
            storage: &str,
            role: &'a serde_json::Map<String, serde_json::Value>,
            key: &str,
            of: &str,
        ) -> Result<&'a serde_json::Value, ParseError> {
            role.get(key).ok_or_else(|| ParseError::BadStorage {
                storage: storage.to_string(),
                reason: format!("`{of}.{key}` is missing"),
            })
        }
        let number = |s: String, of: &str| {
            parse_number(&s).ok_or_else(|| bad(format!("`{of}` element `{s}` is no number format")))
        };
        let only = |role: &serde_json::Map<String, serde_json::Value>,
                    of: &str,
                    keys: &[&str]|
         -> Result<(), ParseError> {
            match role.keys().find(|k| !keys.contains(&k.as_str())) {
                Some(k) => Err(bad(format!("`{of}` has no key `{k}`"))),
                None => Ok(()),
            }
        };
        let block = |v: &serde_json::Value, of: &str| -> Result<[Extent; 2], ParseError> {
            let side = |v: &serde_json::Value| -> Result<Extent, ParseError> {
                let count = |n: u64| {
                    (u32::try_from(n).ok().filter(|&n| n > 0).map(Extent::Count))
                        .ok_or_else(|| bad(format!("`{of}.block` counts from 1")))
                };
                match v {
                    serde_json::Value::Number(n) => count(n.as_u64().unwrap_or(0)),
                    serde_json::Value::String(_) => match text(v, of)?.as_str() {
                        "M" => Ok(Extent::Whole(Axis::M)),
                        "N" => Ok(Extent::Whole(Axis::N)),
                        "K" => Ok(Extent::Whole(Axis::K)),
                        n => count(n.parse().unwrap_or(0)),
                    },
                    _ => Err(bad(format!("`{of}.block` is counts and axis names"))),
                }
            };
            match v.as_array().map(Vec::as_slice) {
                Some([rows, cols]) => Ok([side(rows)?, side(cols)?]),
                _ => Err(bad(format!("`{of}.block` is not [rows, cols]"))),
            }
        };
        let blocked = |key: &str| -> Result<Blocked, ParseError> {
            let r = role(key)?;
            only(r, key, &["suffix", "elem", "block"])?;
            let elem = match text(field(name, r, "elem", key)?, key)?.as_str() {
                "checkpoint" => ScaleElem::Checkpoint,
                s => ScaleElem::Stated(number(s.to_string(), key)?),
            };
            Ok(Blocked {
                suffix: text(field(name, r, "suffix", key)?, key)?,
                elem,
                block: block(field(name, r, "block", key)?, key)?,
            })
        };
        let codes = role("codes")?;
        only(codes, "codes", &["suffix", "elem", "word"])?;
        let elem = match (
            text(field(name, codes, "elem", "codes")?, "codes")?.as_str(),
            codes.get("word"),
        ) {
            ("act", None) => CodesElem::Act,
            ("act", Some(_)) => {
                return Err(bad(
                    "`codes` of the activation's element pack into no word".into()
                ));
            }
            (elem, word) => {
                let elem = number(elem.to_string(), "codes")?;
                let word = match word {
                    Some(w) => number(text(w, "codes")?, "codes")?,
                    None => elem,
                };
                CodesElem::Stated { elem, word }
            }
        };
        let stored = |key: &str| -> Result<Blocks, ParseError> {
            match def.get(key) {
                None => Ok(Blocks::Absent),
                Some(_) => Ok(Blocks::Stored(blocked(key)?)),
            }
        };
        let (scale, offset) = (stored("scale")?, stored("offset")?);
        if let (Blocks::Absent, Blocks::Stored(_)) = (&scale, &offset) {
            return Err(bad(
                "an `offset` is added to a scaled block, and it has no `scale`".into(),
            ));
        }
        let act = match def.get("act") {
            None => Act::Unquantized,
            Some(_) => {
                let r = role("act")?;
                only(r, "act", &["elem", "block", "suffix"])?;
                Act::Quantized {
                    elem: number(text(field(name, r, "elem", "act")?, "act")?, "act")?,
                    block: block(field(name, r, "block", "act")?, "act")?,
                    scale: match r.get("suffix") {
                        Some(s) => ActScale::Stored(text(s, "act")?),
                        None => ActScale::Computed,
                    },
                }
            }
        };
        Ok(Self {
            name: name.to_string(),
            codes: CodesTensor {
                suffix: text(field(name, codes, "suffix", "codes")?, "codes")?,
                elem,
            },
            scale,
            offset,
            act,
            params,
        })
    }

    /// The storage an entry of a scheme states whole (`{"storage": <name>, <param>: <value>, …}`):
    /// the scheme's `default`, or its `sidecar`.
    fn of_stated(entry: &serde_json::Value, block: &'static str) -> Result<Self, ParseError> {
        let obj = entry.as_object().ok_or(ParseError::NotAnObject(block))?;
        let name = obj.get("storage").ok_or(ParseError::BadField {
            field: "storage",
            reason: "missing from an entry that inherits none",
        })?;
        Self::with_params(obj, Self::storage_name(name)?, Vec::new())
    }

    /// The storage an entry of `overrides` or `modules` states: its own storage and parameters,
    /// the scheme default's where it states none of its own (a parameter is inherited only by an
    /// entry of the default's storage).
    fn of_entry(
        entry: &serde_json::Value,
        block: &'static str,
        default: &Self,
    ) -> Result<Self, ParseError> {
        let obj = entry.as_object().ok_or(ParseError::NotAnObject(block))?;
        let name = match obj.get("storage") {
            Some(name) => Self::storage_name(name)?,
            None => default.name.as_str(),
        };
        let inherited = match default.name == name {
            true => default.params.clone(),
            false => Vec::new(),
        };
        Self::with_params(obj, name, inherited)
    }

    fn storage_name(name: &serde_json::Value) -> Result<&str, ParseError> {
        name.as_str().ok_or(ParseError::BadField {
            field: "storage",
            reason: "not a string",
        })
    }

    /// The storage `name` at `params` with an entry's own parameters (its keys but `storage`)
    /// stated over them.
    fn with_params(
        obj: &serde_json::Map<String, serde_json::Value>,
        name: &str,
        mut params: Vec<(String, u32)>,
    ) -> Result<Self, ParseError> {
        for (key, value) in obj.iter().filter(|(k, _)| *k != "storage") {
            let value = (value.as_u64())
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| ParseError::Param {
                    storage: name.to_string(),
                    param: key.clone(),
                    reason: "not an unsigned integer",
                })?;
            match params.iter_mut().find(|(p, _)| p == key) {
                Some(slot) => slot.1 = value,
                None => params.push((key.clone(), value)),
            }
        }
        params.sort();
        Self::instantiate(name, params)
    }

    /// What the compiler's weight forms make of this storage: packed codes of a
    /// [`scratchy_tensors::codes`] row (matched by its scale's element and whether it has an
    /// offset, at the code width and the scale's group), or unpacked 8-bit float codes.
    pub(crate) fn form(&self) -> Result<StorageFormat, ParseError> {
        let untaken = || ParseError::Untaken(self.name.clone());
        let (elem, word) = match self.codes.elem {
            CodesElem::Act => return Ok(StorageFormat::Dense),
            CodesElem::Stated { elem, word } => (elem, word),
        };
        let Blocks::Stored(scale) = &self.scale else {
            return Err(untaken());
        };
        if word != elem {
            let scale_elem = match scale.elem {
                ScaleElem::Checkpoint => scratchy_tensors::CodesScale::Float,
                ScaleElem::Stated(Number::Float {
                    signed: false,
                    man: 0,
                    ..
                }) => scratchy_tensors::CodesScale::E8m0,
                ScaleElem::Stated(_) => return Err(untaken()),
            };
            let [Extent::Count(1), Extent::Count(group)] = scale.block else {
                return Err(untaken());
            };
            let biased = matches!(self.offset, Blocks::Stored(_));
            let row = (scratchy_tensors::CodesFormat::ALL.iter())
                .find(|f| f.scale() == scale_elem && f.has_biases() == biased)
                .ok_or_else(untaken)?;
            return scratchy_tensors::Codes::new(*row, elem.bits(), group)
                .map(StorageFormat::Mlx)
                .ok_or_else(untaken);
        }
        let Number::Float { .. } = elem else {
            return Err(untaken());
        };
        if elem.bits() != 8 {
            return Err(untaken());
        }
        let scheme = match &self.act {
            Act::Quantized {
                scale: ActScale::Stored(_),
                ..
            } => Fp8ActivationScheme::Static,
            Act::Quantized {
                scale: ActScale::Computed,
                ..
            } => Fp8ActivationScheme::Dynamic,
            Act::Unquantized => return Err(untaken()),
        };
        let block_size = match scale.block {
            [Extent::Count(bn), Extent::Count(bk)] if bn > 1 => Some([bn, bk]),
            _ => None,
        };
        Ok(StorageFormat::Fp8 { scheme, block_size })
    }

    /// Its packed codes; refused for a storage of unpacked codes.
    fn packed_codes(&self) -> Result<scratchy_tensors::Codes, ParseError> {
        match self.form()? {
            StorageFormat::Mlx(codes) => Ok(codes),
            _ => Err(ParseError::Untaken(self.name.clone())),
        }
    }

    /// A code's bits and its word's, as a ratio: a row of `K` codes fills `K · code / word`
    /// words. Codes that fill their word (8-bit floats, a dense weight's) are one to one.
    pub fn packing(&self) -> (u32, u32) {
        match self.codes.elem {
            CodesElem::Stated { elem, word } => (elem.bits(), word.bits()),
            CodesElem::Act => (1, 1),
        }
    }

    /// What it states about a weight, as facts: its suffixes dropped.
    pub fn scheme(&self) -> scratchy_tensors::stored::Scheme {
        use scratchy_tensors::stored as st;
        let block = |b: &Blocks| match b {
            Blocks::Absent => None,
            Blocks::Stored(b) => Some(st::Block {
                elem: b.elem,
                block: b.block,
            }),
        };
        st::Scheme {
            codes: self.codes.elem,
            scale: block(&self.scale),
            offset: block(&self.offset),
            act: match &self.act {
                Act::Unquantized => None,
                Act::Quantized { elem, block, scale } => Some(st::ActQuant {
                    elem: *elem,
                    block: *block,
                    scale: match scale {
                        ActScale::Computed => st::ActScale::Computed,
                        ActScale::Stored(_) => st::ActScale::Stored,
                    },
                }),
            },
        }
    }

    /// The storage a weight no scheme quantizes is held at: `schemes.json`'s `dense`.
    pub fn dense() -> Self {
        Self::instantiate("dense", Vec::new())
            .unwrap_or_else(|e| panic!("schemes.json's `dense` storage: {e:?}"))
    }
}

/// The keys of a config's `scheme` block.
const SCHEME_KEYS: [&str; 8] = [
    "default",
    "experts",
    "embedding",
    "overrides",
    "modules",
    "ignore",
    "sidecar",
    "kv_cache",
];

/// A `scheme` block's map of entries (`overrides` by path suffix, `modules` by checkpoint path),
/// each the storage it states, sorted by key.
fn entries(
    obj: &serde_json::Map<String, serde_json::Value>,
    block: &'static str,
    default: &Storage,
) -> Result<Vec<(String, Storage)>, ParseError> {
    let Some(map) = obj.get(block) else {
        return Ok(Vec::new());
    };
    let map = map.as_object().ok_or(ParseError::NotAnObject(block))?;
    let mut out = (map.iter())
        .map(|(k, v)| Ok((k.clone(), Storage::of_entry(v, block, default)?)))
        .collect::<Result<Vec<_>, ParseError>>()?;
    out.sort();
    Ok(out)
}

/// `entries`' storages' packed codes.
fn packed(
    entries: &[(String, Storage)],
) -> Result<Vec<(String, scratchy_tensors::Codes)>, ParseError> {
    (entries.iter())
        .map(|(k, s)| Ok((k.clone(), s.packed_codes()?)))
        .collect()
}

/// `stated`, each storage once.
fn distinct(stated: impl IntoIterator<Item = Storage>) -> Vec<Storage> {
    let set: std::collections::BTreeSet<Storage> = stated.into_iter().collect();
    set.into_iter().collect()
}

impl QuantizationConfig {
    /// Read a config's `scheme` block. `Ok(None)` when it has none (the model is dense);
    /// `Err` on a malformed scheme or one naming a storage no weight form takes.
    pub fn parse(root: &serde_json::Value) -> Result<Option<Self>, ParseError> {
        let Some(scheme) = root.get("scheme") else {
            return Ok(None);
        };
        let obj = scheme
            .as_object()
            .ok_or(ParseError::NotAnObject("scheme"))?;
        if let Some(key) = obj.keys().find(|k| !SCHEME_KEYS.contains(&k.as_str())) {
            return Err(ParseError::UnknownKey {
                block: "scheme",
                key: key.clone(),
            });
        }
        let default = Storage::of_stated(
            obj.get("default").ok_or(ParseError::BadField {
                field: "scheme.default",
                reason: "missing",
            })?,
            "default",
        )?;
        let quantize_embed = match obj.get("embedding") {
            None => false,
            Some(v) => v.as_bool().ok_or(ParseError::BadField {
                field: "scheme.embedding",
                reason: "not a bool",
            })?,
        };
        let overrides = entries(obj, "overrides", &default)?;
        let modules = entries(obj, "modules", &default)?;
        let storages = distinct(
            std::iter::once(default.clone())
                .chain(overrides.iter().map(|(_, s)| s.clone()))
                .chain(modules.iter().map(|(_, s)| s.clone())),
        );
        let (bits_overrides, per_module) = match default.form()? {
            StorageFormat::Mlx(_) => (packed(&overrides)?, packed(&modules)?),
            _ if overrides.is_empty() && modules.is_empty() => (Vec::new(), Vec::new()),
            _ => {
                return Err(ParseError::BadField {
                    field: "scheme",
                    reason: "a storage of unpacked codes takes no embedding, overrides or modules",
                });
            }
        };
        let method = match default.form()? {
            StorageFormat::Mlx(codes) => QuantMethod::Mlx {
                codes,
                quantize_embed,
                bits_overrides,
                per_module,
            },
            StorageFormat::Fp8 { scheme, block_size }
                if !quantize_embed && bits_overrides.is_empty() && per_module.is_empty() =>
            {
                QuantMethod::Fp8 { scheme, block_size }
            }
            _ => {
                return Err(ParseError::BadField {
                    field: "scheme",
                    reason: "a storage of unpacked codes takes no embedding, overrides or modules",
                });
            }
        };
        let modules_to_not_convert = match obj.get("ignore") {
            None => Vec::new(),
            Some(v) => (v.as_array().ok_or(ParseError::BadField {
                field: "scheme.ignore",
                reason: "not an array",
            })?)
            .iter()
            .map(|e| {
                e.as_str().map(str::to_string).ok_or(ParseError::BadField {
                    field: "scheme.ignore",
                    reason: "an entry is not a string",
                })
            })
            .collect::<Result<_, _>>()?,
        };
        let experts = expert_layout(obj)?;
        let kv_cache_scheme = match obj.get("kv_cache") {
            None => KvCacheScheme::Absent,
            Some(serde_json::Value::Object(_)) => KvCacheScheme::Stated,
            Some(_) => {
                return Err(ParseError::NotAnObject("scheme.kv_cache"));
            }
        };
        Ok(Some(Self {
            method,
            modules_to_not_convert,
            kv_cache_scheme,
            storages,
            experts,
        }))
    }

    /// The quantization of the multi-token-prediction head a target ships in a sidecar file, as
    /// the target's scheme states it (`scheme.sidecar`: every quantized weight of the sidecar at
    /// one storage). The head's own weights are stored so; the weights its target lends it as the
    /// target stores them (`ModelParams::lent_quantization`). `Ok(None)` when the scheme states no
    /// sidecar.
    pub fn parse_sidecar(root: &serde_json::Value) -> Result<Option<Self>, ParseError> {
        let Some(scheme) = root.get("scheme").and_then(|s| s.as_object()) else {
            return Ok(None);
        };
        let Some(sidecar) = scheme.get("sidecar") else {
            return Ok(None);
        };
        let storage = Storage::of_stated(sidecar, "sidecar")?;
        let codes = storage.packed_codes()?;
        Ok(Some(Self {
            method: QuantMethod::Mlx {
                codes,
                quantize_embed: false,
                bits_overrides: Vec::new(),
                per_module: Vec::new(),
            },
            modules_to_not_convert: Vec::new(),
            kv_cache_scheme: KvCacheScheme::Absent,
            storages: vec![storage],
            experts: expert_layout(scheme)?,
        }))
    }

    /// The storage this scheme states whose weight form is `form`: within one scheme a form is
    /// one storage's.
    pub fn storage(&self, form: &StorageFormat) -> Option<&Storage> {
        (self.storages.iter()).find(|s| matches!(s.form(), Ok(f) if &f == form))
    }
}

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
        codes, per_module, ..
    } = method
    else {
        return None;
    };
    match mlx_named_codes(program, method, dotted_role, index) {
        Some(named) => Some(named),
        None if per_module.is_empty() => Some(*codes),
        None => None,
    }
}

/// The storage an MLX checkpoint NAMES a weight-role at, the section default aside: its per-module
/// map's entry when the map is authoritative, else a suffix `bits_overrides` entry. A bare
/// parameter (no linear, which the exporter's default reaches) is quantized only where named.
/// `None` for a non-MLX method, or a role nothing names.
pub fn mlx_named_codes(
    program: &Program,
    method: &QuantMethod,
    dotted_role: &str,
    index: Option<UnrollIndex>,
) -> Option<scratchy_tensors::Codes> {
    let QuantMethod::Mlx {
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
    (bits_overrides.iter())
        .find(|(suffix, _)| dotted_role.ends_with(suffix.as_str()))
        .map(|&(_, at)| at)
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

    /// The gate, up and down projections' storages, as the expert-step records index them
    /// (`None`: a projection the bank does not have).
    pub const fn projections(self) -> [Option<scratchy_tensors::Codes>; 3] {
        match self {
            Self::Gated { gate, up, down } => [Some(gate), Some(up), Some(down)],
            Self::Ungated { fc1, fc2 } => [None, Some(fc1), Some(fc2)],
        }
    }

    /// The storage of the projection `role` (an ungated bank's `fc1` is its up, `fc2` its down);
    /// `None` for a role that is no projection of the bank.
    pub const fn of(self, role: crate::bundles::BundleRole) -> Option<scratchy_tensors::Codes> {
        use crate::bundles::BundleRole as R;
        let [gate, up, down] = self.projections();
        match role {
            R::Gate => gate,
            R::Up => up,
            R::Down => down,
            _ => None,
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

/// The expert storage a Dense/verbatim config's op-keyed MoE bridge takes (that config
/// is never the runtime-selected specialization): MLX-affine 4-bit in groups of 64.
pub const DENSE_CONFIG_EXPERT_CODES: scratchy_tensors::Codes =
    match scratchy_tensors::Codes::affine(4, 64) {
        Some(codes) => codes,
        None => panic!("MLX-affine takes 4 bits in groups of 64"),
    };

/// The ops whose bundle weight is a routed-expert bank ([`moe_expert_codes`] resolves its
/// storage).
pub const EXPERT_BANK_OPS: [OpKind; 3] = [OpKind::Moe, OpKind::GemmaMoe, OpKind::GptOssMoe];

/// Whether the `ignore` entry `excl` names a weight: a plain entry by suffix of its dotted DSL path,
/// a `re:<pattern>` entry (compressed-tensors) by its checkpoint `module` path
/// ([`ignore_regex_matches`]).
pub fn ignore_entry_matches(excl: &str, dotted: &str, module: impl FnOnce() -> String) -> bool {
    match excl.strip_prefix("re:") {
        Some(pattern) => ignore_regex_matches(pattern, &module()),
        None => dotted.ends_with(excl),
    }
}

/// The checkpoint prefixes the weight loader reads under another's name (`scratchy_layers::weights`'
/// aliasing): a VL wrapper's decoder in either ordering, and HF's vision tower.
const LOADER_PREFIX_ALIASES: &[(&str, &str)] = &[
    ("language_model.model.", "model.language_model."),
    ("model.language_model.", "language_model.model."),
    ("vision_tower.", "model.visual."),
];

/// Whether a compressed-tensors `ignore` entry `re:<pattern>` names `module`, a weight's checkpoint
/// path as the compiled loader reads it: Python's `re.match`, anchored at the start only. The
/// pattern may name the module by any of the loader's aliases of it ([`LOADER_PREFIX_ALIASES`]).
pub fn ignore_regex_matches(pattern: &str, module: &str) -> bool {
    let re = regex::Regex::new(&format!("^(?:{pattern})"))
        .unwrap_or_else(|e| panic!("scheme.ignore entry `re:{pattern}` is not a valid regex: {e}"));
    re.is_match(module)
        || (LOADER_PREFIX_ALIASES.iter()).any(|&(from, to)| {
            (module.strip_prefix(from)).is_some_and(|rest| re.is_match(&format!("{to}{rest}")))
        })
}

/// The scheme weight `id` is stored by: the model's own, or, for a weight its target lends the
/// model, the target's.
pub fn quantization_of<'m>(
    program: &Program,
    fuf: &Fuf,
    id: WeightId,
    model: &'m ModelParams,
) -> Option<&'m QuantizationConfig> {
    let lent = scratchy_forward_compiler::LentWeight::ALL
        .into_iter()
        .any(|w| crate::codegen::lent_weight_id(program, fuf, model, w) == Some(id));
    match lent {
        true => model.lent_quantization(),
        false => model.quantization.as_ref(),
    }
}

/// ⭐ A WEIGHT'S RESOLVED STORAGE, as the FUF annotates it: its weight form and the facts its
/// storage states, both resolved at once by [`WeightStorage::of`] from the one resolver
/// ([`storage_format_for_weight`]). A pass that lowers a weight reads its facts here, with no
/// program in hand.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightStorage {
    form: StorageFormat,
    scheme: scratchy_tensors::stored::Scheme,
}

impl WeightStorage {
    /// A dense weight's: `schemes.json`'s `dense` storage.
    pub const DENSE: Self = Self {
        form: StorageFormat::Dense,
        scheme: scratchy_tensors::stored::Scheme::DENSE,
    };

    /// Weight `id`'s at its unrolled `index`.
    pub fn of(
        program: &Program,
        fuf: &Fuf,
        id: WeightId,
        index: Option<UnrollIndex>,
        model: &ModelParams,
    ) -> Self {
        let form = storage_format_for_weight(program, fuf, id, index, model);
        let scheme = (storage_for_weight(program, fuf, id, index, model))
            .map_or(scratchy_tensors::stored::Scheme::DENSE, |s| s.scheme());
        Self { form, scheme }
    }

    /// Its weight form.
    pub const fn form(&self) -> &StorageFormat {
        &self.form
    }

    /// The facts its storage states.
    pub const fn scheme(&self) -> scratchy_tensors::stored::Scheme {
        self.scheme
    }
}

/// The storage weight `id` at `index` is held at: the one its scheme states whose weight form is
/// [`storage_format_for_weight`]'s answer; `None` for a dense weight.
pub fn storage_for_weight(
    program: &Program,
    fuf: &Fuf,
    id: WeightId,
    index: Option<UnrollIndex>,
    model: &ModelParams,
) -> Option<Storage> {
    scheme_storage_for_weight(program, fuf, id, index, model).map(|(_, storage)| storage)
}

/// The storage weight `id` at `index` is held at, with the scheme stating it; `None` for a dense
/// weight.
pub fn scheme_storage_for_weight<'m>(
    program: &Program,
    fuf: &Fuf,
    id: WeightId,
    index: Option<UnrollIndex>,
    model: &'m ModelParams,
) -> Option<(&'m QuantizationConfig, Storage)> {
    let form = storage_format_for_weight(program, fuf, id, index, model);
    if form == StorageFormat::Dense {
        return None;
    }
    let qc = quantization_of(program, fuf, id, model);
    let stored = qc.and_then(|qc| Some((qc, qc.storage(&form)?.clone())));
    Some(stored.unwrap_or_else(|| {
        panic!(
            "{}: weight `{}` is stored {form:?}, which no storage of its scheme is",
            model.name,
            program.weights.path(id).join(".")
        )
    }))
}

/// The storage a bundle's matrix role laid out `layout` (a linear of its own, `router.proj`, or a
/// bare parameter, a corrected router's `gate`) is held at under the scheme of the bundle's weight
/// `id`, at its unrolled layer `index`: `schemes.json`'s `dense` where no scheme quantizes it (an
/// `ignore` entry naming it, an MLX map leaving it dense), else its scheme's ([`method_format`]
/// for a linear; a bare parameter only where its checkpoint names it, [`mlx_named_codes`]).
pub fn role_storage(
    program: &Program,
    fuf: &Fuf,
    id: WeightId,
    index: Option<UnrollIndex>,
    model: &ModelParams,
    layout: scratchy_tensors::bundle_roles::Layout,
) -> Storage {
    use scratchy_tensors::bundle_roles::Layout;
    let (Layout::Linear(leaf) | Layout::Param(leaf)) = layout else {
        panic!(
            "{}: a {layout:?} role is no matrix held at a storage",
            model.name
        );
    };
    let Some(qc) = quantization_of(program, fuf, id, model) else {
        return Storage::dense();
    };
    let dotted = format!("{}.{leaf}", program.weights.path(id).join("."));
    let module = || {
        let prefix =
            crate::codegen::safetensors_prefix(program.weight_naming(), &model.arch, id, index);
        format!("{prefix}.{leaf}")
    };
    if ignored(qc, &dotted, module) {
        return Storage::dense();
    }
    let form = match layout {
        Layout::Param(_) => match mlx_named_codes(program, &qc.method, &dotted, index) {
            Some(codes) => StorageFormat::Mlx(codes),
            None => StorageFormat::Dense,
        },
        _ => method_format(program, qc, &dotted, index),
    };
    if form == StorageFormat::Dense {
        return Storage::dense();
    }
    qc.storage(&form).cloned().unwrap_or_else(|| {
        panic!(
            "{}: `{dotted}` is stored {form:?}, which no storage of its scheme is",
            model.name
        )
    })
}

/// Resolve the storage format of a single weight from the model's
/// scheme: excluded, tied-head, embedding and
/// non-matmul weights stay `Dense`; the rest take the method's format.
pub fn storage_format_for_weight(
    program: &Program,
    fuf: &Fuf,
    id: WeightId,
    index: Option<UnrollIndex>,
    model: &ModelParams,
) -> StorageFormat {
    let Some(qc) = quantization_of(program, fuf, id, model) else {
        return StorageFormat::Dense;
    };

    let dotted: String = program.weights.path(id).join(".");
    let embed_role = embed_table_role(program, fuf);
    // A regex entry names the module by its full checkpoint path, per unrolled layer.
    let module =
        || crate::codegen::safetensors_prefix(program.weight_naming(), &model.arch, id, index);
    if ignored(qc, &dotted, module) {
        return StorageFormat::Dense;
    }

    // Tied lm_head: no on-disk `lm_head.*`; the codegen FieldLoad
    // shares the embedding buffer.
    //
    // For FP8 the shared buffer is dense (FP8 keeps the embedding in
    // fp), so the lm_head Gemm sees a Dense tensor.
    //
    // For MLX-affine the on-disk embed_tokens is itself quantized
    // (`model.embed_tokens.{weight,scales,biases}` is the affine
    // triple — confirmed across every mlx-community 4bit repo
    // sampled in P0) and gathered quantized at forward time, so the
    // tied lm_head sees the table's Affine storage: the solver picks
    // the affine qmm and the codegen's stored load (`StoredSource::Tied`)
    // holds the table's own struct.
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
        // bits (OptiQ: 8-bit). Otherwise fall back to the `embedding`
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

    // Quant metadata applies to matmul weights only. Weights that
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

    method_format(program, qc, &dotted, index)
}

/// Whether an `ignore` entry of `qc` names the weight at `dotted` (its checkpoint `module` path,
/// for a regex entry), which holds it dense.
fn ignored(qc: &QuantizationConfig, dotted: &str, module: impl Fn() -> String) -> bool {
    (qc.modules_to_not_convert.iter()).any(|e| ignore_entry_matches(e, dotted, &module))
}

/// The format `qc`'s method holds the matmul weight at `dotted`, at unrolled layer `index`, in.
fn method_format(
    program: &Program,
    qc: &QuantizationConfig,
    dotted: &str,
    index: Option<UnrollIndex>,
) -> StorageFormat {
    match qc.method {
        QuantMethod::Fp8 { scheme, block_size } => StorageFormat::Fp8 { scheme, block_size },
        // MLX-native: [`mlx_role_codes`]'s law — a per-module (OptiQ) map's membership is
        // authoritative and each weight carries its OWN storage, varying per numbered layer
        // (`index` is the unrolled layer, so the FUF annotation resolves each layer's q_proj / …
        // independently; absent = Dense), else the uniform default with a per-role suffix
        // override (Gemma4-12B: 8-bit MLP projections; WeightIds are layer-agnostic so
        // `mlp.gate_proj` covers every layer).
        QuantMethod::Mlx { .. } => match mlx_role_codes(program, &qc.method, dotted, index) {
            Some(codes) => StorageFormat::Mlx(codes),
            None => StorageFormat::Dense,
        },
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
                "scheme": {
                    "experts": "stacked",
                    "default": {"storage": "mlx-affine", "bits": 4, "group_size": 64},
                    "overrides": {
                        "mlp.gate_proj": {"bits": 8},
                        "mlp.up_proj": {"bits": 8},
                        "mlp.down_proj": {"bits": 8}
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
    /// section, as a scheme: 4-bit affine default (group_size 64) with per-MODULE
    /// 8-bit overrides. Values are the exact bits observed on that repo
    /// (embed 8-bit; L0 attn/experts 8-bit; L22 q_proj drops to 4-bit;
    /// L6 experts 4-bit; router 8-bit).
    const OPTIQ_SLICE: &str = r#"{
        "scheme": {
            "experts": "stacked",
            "default": {"storage": "mlx-affine", "group_size": 64, "bits": 4},
            "modules": {
            "language_model.model.embed_tokens": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.self_attn.q_proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.self_attn.v_proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.experts.switch_glu.gate_proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.0.router.proj": { "bits": 8, "group_size": 64 },
            "language_model.model.layers.6.experts.switch_glu.gate_proj": { "bits": 4, "group_size": 64 },
            "language_model.model.layers.22.self_attn.q_proj": { "bits": 4, "group_size": 64 },
            "language_model.model.layers.22.self_attn.k_proj": { "bits": 8, "group_size": 64 }
            }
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
        // Every listed module is captured with its OWN (bits, group_size).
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
    /// (Mamba), 1 (a 4/4 bank), 8 (the 4/2 split bundle) and 10 (a 2/2 bank), entry for entry
    /// the checkpoint's `config.json`'s. The router gate and the correction bias are dense: the
    /// map does not list them.
    const NEMOTRON_SUPER_OPTIQ_SLICE: &str = r#"{
        "scheme": {
            "experts": "stacked",
            "default": {"storage": "mlx-affine", "group_size": 64, "bits": 4},
            "modules": {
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

    /// Each projection's width of a bank's storages ([`ExpertCodes::projections`]).
    fn projection_bits(codes: Option<ExpertCodes>) -> Option<[Option<u32>; 3]> {
        codes.map(|c| c.projections().map(|p| p.map(|c| c.bits())))
    }

    /// ONE resolver gives each routed-expert projection its own storage: the 4/2 split bundle of
    /// layer 8 resolves apart — through the DSL role the step records ask by (`moe`) and the
    /// layer-0 safetensors prefix the loader plans by alike — and its neighbours resolve whole.
    #[test]
    fn moe_expert_codes_resolves_each_projection_of_a_split_bundle() {
        use crate::bundles::BundleRole;
        use scratchy_subtile::subtile_ir::{ExpertBody, UngatedAct};
        let (method, program) = (method_of(NEMOTRON_SUPER_OPTIQ_SLICE), nemotron_program());
        let relu2 = ExpertBody::Ungated(UngatedAct::Relu2);
        let at = |prefix: &str, layer: u64| {
            moe_expert_codes(&program, &method, prefix, Some(UnrollIndex(layer)), relu2)
        };
        for prefix in ["moe", "backbone.layers.0.mixer"] {
            assert_eq!(
                projection_bits(at(prefix, 8)),
                Some([None, Some(4), Some(2)])
            );
            assert_eq!(
                projection_bits(at(prefix, 10)),
                Some([None, Some(2), Some(2)])
            );
            assert_eq!(
                projection_bits(at(prefix, 1)),
                Some([None, Some(4), Some(4)])
            );
        }
        let split = at("moe", 8).expect("an MLX method");
        assert_eq!(
            [BundleRole::Gate, BundleRole::Up, BundleRole::Down]
                .map(|r| split.of(r).map(|c| c.bits())),
            [None, Some(4), Some(2)],
            "an ungated bank has no gate; fc1 is its up projection, fc2 its down"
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
    /// default, or a `bits_overrides` suffix naming the bank.
    #[test]
    fn uniform_affine_expert_bits_are_the_banks_one_width() {
        use scratchy_subtile::subtile_ir::{ExpertBody, GatedAct, UngatedAct};
        let program = Program::default();
        let silu = ExpertBody::Gated(GatedAct::Silu);
        let uniform = method_of(
            r#"{"scheme": {"experts": "stacked", "default": {"storage": "mlx-affine", "group_size": 64, "bits": 4}}}"#,
        );
        assert_eq!(
            projection_bits(moe_expert_codes(
                &program,
                &uniform,
                "mlp",
                Some(UnrollIndex(3)),
                silu
            )),
            Some([Some(4); 3])
        );
        let relu2 = ExpertBody::Ungated(UngatedAct::Relu2);
        assert_eq!(
            projection_bits(moe_expert_codes(&program, &uniform, "moe", None, relu2)),
            Some([None, Some(4), Some(4)])
        );
        let overridden = method_of(
            r#"{"scheme": {"experts": "stacked", "default": {"storage": "mlx-affine", "group_size": 64, "bits": 4},
                "overrides": {"mlp.switch_mlp": {"bits": 8}}}}"#,
        );
        assert_eq!(
            projection_bits(moe_expert_codes(&program, &overridden, "mlp", None, silu)),
            Some([Some(8); 3])
        );
        let fp8 = method_of(
            r#"{"scheme": {"experts": "stacked", "default": {"storage": "fp8-per-tensor-dynamic"}}}"#,
        );
        assert_eq!(
            projection_bits(moe_expert_codes(&program, &fp8, "mlp", None, silu)),
            None,
            "a non-MLX method resolves no MLX storage"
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

    /// `(path under the macro crate, parsed JSON)` of a checked-in file.
    fn checked_in(rel: &str) -> serde_json::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read"))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    /// A drift file's `scheme.modules` is its checkpoint's per-module map, entry for entry: the
    /// checkpoint's `quantization` keys of object value (its scalars are the section's own), each
    /// at the same `{bits, group_size}`. Returns the method the drift compiles to under the
    /// preset `preset` (its default, `embedding` and `experts` beneath the drift's map).
    fn drift_states_the_checkpoints_map(
        checkpoint: &serde_json::Value,
        drift: &serde_json::Value,
        preset: &str,
    ) -> QuantMethod {
        let map = checkpoint["quantization"]
            .as_object()
            .expect("a quantization map");
        let checkpoint_modules: serde_json::Map<_, _> = (map.iter())
            .filter(|(_, v)| v.is_object())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(
            drift["scheme"]["modules"].as_object(),
            Some(&checkpoint_modules),
            "the drift file drifted from the checkpoint"
        );
        let preset = checked_in(&format!("../../models/quantization/presets/{preset}.json"));
        let mut compiled = drift.clone();
        for key in ["default", "embedding", "experts"] {
            compiled["scheme"][key] = preset["scheme"][key].clone();
        }
        QuantizationConfig::parse(&compiled)
            .unwrap()
            .expect("some")
            .method
    }

    /// The FULL Nemotron-3-Super-120B-A12B-OptiQ-2bit per-module map, verbatim in the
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
        let method =
            drift_states_the_checkpoints_map(&checkpoint, &drift, "mlx-affine-b4-g64-qembed");
        let QuantMethod::Mlx {
            codes, per_module, ..
        } = &method
        else {
            panic!("OptiQ is MLX affine");
        };
        let per_module = widths(per_module);
        assert_eq!((codes.bits(), codes.group()), (4, 64));
        assert_eq!(per_module.len(), 354, "one entry per quantized module");
        let at = |b: u32| per_module.iter().filter(|(_, (w, _))| *w == b).count();
        assert_eq!((at(4), at(2)), (291, 63));
        assert!(per_module.iter().all(|(_, (_, g))| *g == 64));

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
                8 => [None, Some(4), Some(2)],
                1 | 3 | 5 | 79 | 81 | 83 | 85 | 87 => [None, Some(4), Some(4)],
                _ => [None, Some(2), Some(2)],
            };
            for prefix in ["moe", "backbone.layers.0.mixer"] {
                assert_eq!(
                    projection_bits(moe_expert_codes(
                        &program,
                        &method,
                        prefix,
                        Some(UnrollIndex(layer)),
                        relu2
                    )),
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

    /// The FULL Qwen3.5-122B-A10B OptiQ-2bit per-module map, verbatim in the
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
        let method =
            drift_states_the_checkpoints_map(&checkpoint, &drift, "mlx-affine-b4-g64-qembed");
        let QuantMethod::Mlx {
            codes, per_module, ..
        } = &method
        else {
            panic!("OptiQ is MLX affine");
        };
        let per_module = widths(per_module);
        assert_eq!((codes.bits(), codes.group()), (4, 64));
        assert_eq!(per_module.len(), 614, "one entry per quantized module");
        let at = |b: u32| per_module.iter().filter(|(_, (w, _))| *w == b).count();
        assert_eq!((at(4), at(2)), (501, 113));
        assert!(per_module.iter().all(|(_, (_, g))| *g == 64));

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
                5..=41 => [Some(2); 3],
                42 => [Some(2), Some(2), Some(4)],
                _ => [Some(4); 3],
            };
            for prefix in ["mlp", "language_model.model.layers.0.mlp"] {
                assert_eq!(
                    projection_bits(moe_expert_codes(
                        &program,
                        &method,
                        prefix,
                        Some(UnrollIndex(layer)),
                        silu
                    )),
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
        // A per-module width the storage does not declare must reject (no kernel).
        let v = json(
            r#"{"scheme": {"experts": "stacked", "default": {"storage": "mlx-affine", "bits": 4, "group_size": 64},
                "modules": {
                    "language_model.model.layers.0.mlp.gate_proj": {"bits": 6, "group_size": 64}
                }}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::Param { ref param, .. }) if param == "bits"
        ));
    }

    /// A storage takes exactly the parameters it declares: an 8-bit affine default reads; an
    /// MXFP4 one, whose group is its own, takes no `group_size`; an affine one missing its group
    /// is refused.
    #[test]
    fn a_storage_takes_only_its_declared_params() {
        assert!(
            QuantizationConfig::parse(&json(
                r#"{"scheme": {"experts": "stacked", "default": {"storage": "mlx-affine", "bits": 8, "group_size": 64}}}"#
            ))
            .is_ok()
        );
        assert!(matches!(
            QuantizationConfig::parse(&json(
                r#"{"scheme": {"experts": "stacked", "default": {"storage": "mlx-mxfp4", "group_size": 64}}}"#
            )),
            Err(ParseError::Param { ref param, .. }) if param == "group_size"
        ));
        assert!(matches!(
            QuantizationConfig::parse(&json(
                r#"{"scheme": {"experts": "stacked", "default": {"storage": "mlx-affine", "bits": 4}}}"#
            )),
            Err(ParseError::Param { ref param, reason: "not given", .. }) if param == "group_size"
        ));
    }

    #[test]
    fn affine_bits_overrides_rejects_unknown_width() {
        let v = json(
            r#"{
                "scheme": {
                    "experts": "stacked",
                    "default": {"storage": "mlx-affine", "bits": 4, "group_size": 64},
                    "overrides": { "mlp.gate_proj": {"bits": 6} }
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
                "scheme": {
                    "experts": "stacked",
                    "default": {"storage": "mlx-affine", "bits": 2, "group_size": 64},
                    "embedding": true,
                    "overrides": {
                        "embed_tokens": {"bits": 4},
                        "lm_head": {"bits": 4},
                        "mlp.router": {"bits": 8},
                        "self_attn.q_proj": {"bits": 4}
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
    fn rejects_unknown_storage() {
        let v =
            json(r#"{"scheme": {"experts": "stacked", "default": {"storage": "smoothquant"}}}"#);
        let err = QuantizationConfig::parse(&v).unwrap_err();
        assert!(matches!(err, ParseError::UnknownStorage(ref s) if s == "smoothquant"));
        let v = json(
            r#"{"scheme": {"experts": "stacked", "default": {"storage": "fp8-per-tensor-dynamic"}, "x": 1}}"#,
        );
        assert!(matches!(
            QuantizationConfig::parse(&v),
            Err(ParseError::UnknownKey { block: "scheme", ref key }) if key == "x"
        ));
    }

    /// Every checked-in preset's scheme reads, as the weight form its storage takes: FP8's
    /// activation scale stored (static) or computed (dynamic), and its scale block a block or
    /// not; packed codes at the default's width and group, with its embedding, overrides and the
    /// output projection its `ignore` keeps dense.
    #[test]
    fn every_preset_reads_as_its_weight_form() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/quantization/presets");
        let read = |preset: &str| {
            let text = std::fs::read_to_string(dir.join(format!("{preset}.json"))).expect("read");
            QuantizationConfig::parse(&json(&text))
                .unwrap_or_else(|e| panic!("{preset}: {e}"))
                .expect("a scheme")
        };
        let fp8 = |scheme, block_size| QuantMethod::Fp8 { scheme, block_size };
        for (preset, method) in [
            (
                "fp8-dynamic-per-tensor",
                fp8(Fp8ActivationScheme::Dynamic, None),
            ),
            (
                "fp8-static-per-tensor",
                fp8(Fp8ActivationScheme::Static, None),
            ),
            (
                "fp8-dynamic-per-channel",
                fp8(Fp8ActivationScheme::Dynamic, None),
            ),
            (
                "fp8-block-128x128",
                fp8(Fp8ActivationScheme::Dynamic, Some([128, 128])),
            ),
        ] {
            let qc = read(preset);
            assert_eq!(qc.method, method, "{preset}");
            assert_eq!(qc.modules_to_not_convert, ["lm_head"], "{preset}");
        }
        let mxfp4 = scratchy_tensors::Codes::new(scratchy_tensors::CodesFormat::Mxfp4, 4, 32);
        let mlx = |codes, quantize_embed, bits_overrides: &[(&str, u32)]| QuantMethod::Mlx {
            codes,
            quantize_embed,
            bits_overrides: (bits_overrides.iter())
                .map(|&(k, b)| (k.to_string(), affine(b, 64)))
                .collect(),
            per_module: Vec::new(),
        };
        for (preset, method) in [
            ("mlx-affine-b4-g64", mlx(affine(4, 64), false, &[])),
            ("mlx-affine-b4-g32", mlx(affine(4, 32), false, &[])),
            ("mlx-affine-b4-g128-qembed", mlx(affine(4, 128), true, &[])),
            ("mlx-affine-b3-g64-qembed", mlx(affine(3, 64), true, &[])),
            (
                "mlx-affine-b4-g64-mlp8-router8",
                mlx(
                    affine(4, 64),
                    false,
                    &[
                        ("mlp.down_proj", 8),
                        ("mlp.gate_proj", 8),
                        ("mlp.up_proj", 8),
                        ("router.proj", 8),
                    ],
                ),
            ),
            ("mlx-optiq-2.5bit", mlx(affine(4, 64), false, &[])),
            (
                "mlx-optiq-4bit",
                mlx(mxfp4.expect("MXFP4 at 4 bits, group 32"), false, &[]),
            ),
        ] {
            let qc = read(preset);
            assert_eq!(qc.method, method, "{preset}");
            assert!(qc.modules_to_not_convert.is_empty(), "{preset}");
        }
    }

    /// A storage definition is read whole or refused: a block of one side, a role key no storage
    /// has, and codes no weight form takes (unpacked 8-bit integers) each fail by name.
    #[test]
    fn a_malformed_or_untaken_storage_is_refused() {
        let defs = json(
            r#"{
                "one-sided": {
                    "codes": {"suffix": "weight", "elem": "e4m3"},
                    "scale": {"suffix": "weight_scale", "elem": "checkpoint", "block": [128]},
                    "act": {"elem": "e4m3", "block": [1, "K"]}
                },
                "act-key": {
                    "codes": {"suffix": "weight", "elem": "e4m3"},
                    "scale": {"suffix": "weight_scale", "elem": "checkpoint", "block": [1, "K"]},
                    "act": {"elem": "e4m3", "block": [1, "K"], "scheme": "channelwise"}
                },
                "int8": {
                    "codes": {"suffix": "weight", "elem": "i8"},
                    "scale": {"suffix": "weight_scale", "elem": "checkpoint", "block": [1, "K"]},
                    "act": {"elem": "i8", "block": [1, "K"]}
                }
            }"#,
        );
        let defs = defs.as_object().expect("an object");
        for name in ["one-sided", "act-key"] {
            assert!(
                matches!(
                    Storage::instantiate_in(defs, name, Vec::new()),
                    Err(ParseError::BadStorage { ref storage, .. }) if storage == name
                ),
                "{name}"
            );
        }
        let int8 = Storage::instantiate_in(defs, "int8", Vec::new()).expect("reads");
        assert_eq!(
            int8.codes.elem,
            CodesElem::Stated {
                elem: Number::Int(8),
                word: Number::Int(8)
            }
        );
        assert!(matches!(int8.form(), Err(ParseError::Untaken(ref s)) if s == "int8"));
    }

    /// A storage of `schemes.json` reads its number formats and blocks as stated: MXFP4's E2M1
    /// codes packed in `u32` words beside unsigned E8M0 scales over blocks of 32, FP8's
    /// per-channel scale over a whole row of `K` and its computed per-token activation scale.
    #[test]
    fn schemes_json_states_its_storages() {
        let scale = |s: &Storage| match &s.scale {
            Blocks::Stored(b) => b.clone(),
            Blocks::Absent => panic!("`{}` states a scale", s.name),
        };
        let mx = Storage::instantiate("mlx-mxfp4", Vec::new()).expect("reads");
        assert_eq!(
            mx.codes.elem,
            CodesElem::Stated {
                elem: Number::Float {
                    signed: true,
                    exp: 2,
                    man: 1
                },
                word: Number::Uint(32)
            }
        );
        assert_eq!(
            scale(&mx).elem,
            ScaleElem::Stated(Number::Float {
                signed: false,
                exp: 8,
                man: 0
            })
        );
        assert_eq!(scale(&mx).block, [Extent::Count(1), Extent::Count(32)]);
        assert_eq!(mx.offset, Blocks::Absent);
        let fp8 = Storage::instantiate("fp8-per-channel-dynamic", Vec::new()).expect("reads");
        assert_eq!(fp8.packing(), (8, 8));
        assert_eq!(
            scale(&fp8).block,
            [Extent::Count(1), Extent::Whole(Axis::K)]
        );
        assert!(matches!(
            fp8.act,
            Act::Quantized {
                scale: ActScale::Computed,
                ..
            }
        ));
        let affine = Storage::instantiate(
            "mlx-affine",
            vec![("bits".into(), 3), ("group_size".into(), 128)],
        )
        .expect("reads");
        assert_eq!(affine.packing(), (3, 32));
        assert_eq!(scale(&affine).block, [Extent::Count(1), Extent::Count(128)]);
        assert!(matches!(affine.offset, Blocks::Stored(_)));
        // A dense weight: its codes at the activation's element, nothing else.
        let dense = Storage::dense();
        assert_eq!(dense.codes.elem, CodesElem::Act);
        assert_eq!(
            (&dense.scale, &dense.offset),
            (&Blocks::Absent, &Blocks::Absent)
        );
        assert!(matches!(dense.form(), Ok(StorageFormat::Dense)));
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
        let ignored = |dotted: &str, module: &str| {
            (ignore.iter()).any(|e| ignore_entry_matches(e, dotted, || module.to_string()))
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
        let mtp = |module: &str| ignore_entry_matches("re:^mtp.*", "", || module.to_string());
        assert!(mtp("mtp.fc"));
        assert!(mtp("mtp.layers.0.mlp.experts"));
        assert!(!mtp("language_model.model.layers.0.mlp.gate"));
        assert!(!mtp("language_model.mtp.fc"));
        // `re.match` is not `re.fullmatch`: a prefix match is enough.
        assert!(ignore_entry_matches("re:lm", "", || "lm_head".to_string()));
    }

    /// A plain entry keeps the suffix rule on the DSL path, never read as a regex, and never
    /// reads the checkpoint path.
    #[test]
    fn a_plain_ignore_keeps_the_suffix_rule() {
        let unread = || -> String { panic!("a plain entry reads no checkpoint path") };
        assert!(ignore_entry_matches("router.proj", "router.proj", unread));
        assert!(ignore_entry_matches("mlp.gate", "mlp.gate", unread));
        assert!(!ignore_entry_matches(
            "mlp.gate",
            "mlp.shared_expert_gate",
            unread
        ));
        assert!(!ignore_entry_matches("mlp.gate", "mlp.gate_proj", unread));
        assert!(!ignore_entry_matches(".*gate", "mlp.gate", unread));
    }
}
