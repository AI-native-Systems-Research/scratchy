// SPDX-License-Identifier: Apache-2.0
//! Model configuration, weight index, and quantization config types.
//!
//! This crate provides:
//! - **HfModelConfig** for parsing HuggingFace `config.json`
//! - **SafeTensorsIndex** for sharded weight map lookups
//! - **LoRA adapter config** parsing
//!
//! Quantization config parsing lives in the forward compiler
//! (`scratchy-forward-compiler-macro`) with runtime support in
//! `scratchy-quantizations` and `scratchy-layers`.

pub mod attention_metadata;
pub mod baked_tokenizer;
pub mod embedding;
pub mod lora;
pub mod tensor;
pub mod weight;

// Re-export for convenience.
pub use attention_metadata::{AttentionMetadata, BatchedRequest, BlockRows};
pub use tensor::error;
pub use tensor::error::{ModelError, ModelResult};
