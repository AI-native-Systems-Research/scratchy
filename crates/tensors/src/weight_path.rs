// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral safetensors weight-name path builders.
//!
//! Pure `String`-building helpers shared by the forward-compiler codegen and the
//! per-target layered-load helpers. They live in the universal leaf crate so
//! every target crate and the compiler can name them without a
//! dependency cycle (a target cannot depend on the compiler).

/// Multimodal-aware decoder layered key. `root` is the per-arch
/// `<prefix>.layers` template (e.g. `"model.layers"` for text-only and
/// Qwen-style VL, `"language_model.model.layers"` for Gemma3-MM-style
/// arches that nest the text decoder under `language_model.<...>`).
/// Mirrors [`vision_block_weight_path`] for the decoder side.
#[inline]
pub fn layer_weight_path_with_root(root: &str, layer: u32, suffix: &str) -> String {
    format!("{root}.{layer}.{suffix}")
}

/// Vision-tower analogue: `<root>.<layer>.<suffix>` where `root` is
/// the per-arch concatenation `<default_root>.<layered_subpath>`
/// derived from `vision_safetensors_layout` (e.g. `visual.blocks` for
/// Qwen2-VL / Qwen2.5-VL or `vision_tower.vision_model.encoder.layers`
/// for SigLIP-style encoders like Gemma3-MM). Used by the
/// `load_layered_*_vision` helpers when the codegen emits a
/// `#[vision_forward]` body — the per-block prefix differs from the
/// decoder's `model.layers.<L>.` convention.
#[inline]
pub fn vision_block_weight_path(root: &str, layer: u32, suffix: &str) -> String {
    format!("{root}.{layer}.{suffix}")
}

/// ⭐ THE CHECKPOINT PREFIXES THE WEIGHT LOADER ALSO READS UNDER ANOTHER NAME, `(on disk, also read
/// as)`, in the order it tries them. A compiled variant bakes ONE spelling of each tensor's path, and
/// checkpoints of one model disagree on it:
/// - a VL wrapper's text decoder: mlx-community repacks store it under `language_model.model.`, the
///   official VL checkpoints under `model.language_model.`, so either is read as the other
///   (else: `weight not found: model.language_model.embed_tokens.weight`);
/// - the vision tower: Qwen3.5-VL ships `model.visual.` on the official HF repo, while the qwen3-5-vl
///   variant bakes `vision_tower.` (the mlx-community repack's spelling), so either is read as the
///   other (else `try_load_mm` finds no `vision_tower.merger.linear_fc2.weight` on the HF repo and
///   returns `Ok(None)`);
/// - `lm_head`: compiled variants always bake the root `lm_head.` (codegen's `safetensors_prefix`
///   keeps it outside the decoder prefix), and mlx-community repacks nest it under
///   `language_model.lm_head.` (e.g. Qwen3.5-9B-4bit, Qwen3.5-35B-A3B-4bit), read back at the root.
///
/// No checkpoint ships both spellings of one tensor. The loader reads a tensor under its first match
/// ([`safetensors_alias`]); a `quantization_config` entry that names a module by its on-disk path
/// names the module the loader reads under the other spelling too.
pub const SAFETENSORS_PREFIX_ALIASES: &[(&str, &str)] = &[
    ("language_model.model.", "model.language_model."),
    ("model.language_model.", "language_model.model."),
    ("model.visual.", "vision_tower."),
    ("vision_tower.", "model.visual."),
    ("language_model.lm_head.", "lm_head."),
];

/// The other name the loader reads the on-disk tensor `name` under: `name` re-spelled by its first
/// [`SAFETENSORS_PREFIX_ALIASES`] pair, or `None` when none applies.
pub fn safetensors_alias(name: &str) -> Option<String> {
    (SAFETENSORS_PREFIX_ALIASES.iter())
        .find_map(|&(on_disk, read_as)| Some(format!("{read_as}{}", name.strip_prefix(on_disk)?)))
}

#[cfg(test)]
mod tests {
    use super::safetensors_alias;

    /// The loader reads a tensor under its first matching pair's spelling, and a root `lm_head`
    /// under none.
    #[test]
    fn a_tensor_is_read_under_its_first_alias() {
        let alias = |n: &str| safetensors_alias(n);
        let alt = |s: &str| Some(s.to_string());
        assert_eq!(
            alias("language_model.model.norm.weight"),
            alt("model.language_model.norm.weight")
        );
        assert_eq!(
            alias("model.language_model.norm.weight"),
            alt("language_model.model.norm.weight")
        );
        assert_eq!(
            alias("model.visual.merger.linear_fc2.weight"),
            alt("vision_tower.merger.linear_fc2.weight")
        );
        assert_eq!(
            alias("vision_tower.merger.linear_fc2.weight"),
            alt("model.visual.merger.linear_fc2.weight")
        );
        assert_eq!(
            alias("language_model.lm_head.weight"),
            alt("lm_head.weight")
        );
        assert_eq!(alias("lm_head.weight"), None);
        assert_eq!(alias("mtp.fc.weight"), None);
    }
}
