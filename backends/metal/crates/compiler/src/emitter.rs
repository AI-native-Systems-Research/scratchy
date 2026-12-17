// SPDX-License-Identifier: Apache-2.0
//! ⭐ METAL'S EMITTER: what the shared pipeline asks of the metal target, and what it emits for a
//! model and an arch on it.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use scratchy_forward_compiler_macro::quantization::Storage;
use scratchy_forward_compiler_macro::target::{
    DispatchCx, KvStore, LoadCx, ModelCx, ModelEmission, TargetEmitter,
};
use scratchy_target_metal::tape::codes::CodesFormat;
use scratchy_tensors::stored::Row;

/// The metal target's emitter.
pub struct Metal;

impl TargetEmitter for Metal {
    fn name(&self) -> &'static str {
        "metal"
    }

    /// ⛔ DETECTION ONLY, AND THAT IS THE WHOLE POINT. Metal runs no solver, so there is no
    /// profile to build from the probe — only the probe, which fails the build when no Metal
    /// device is present. A compile-time profile: it does NOT require Metal 4 (unlike the
    /// runtime `detect_device()`), so models build on non-Metal-4 hosts.
    fn check_host(&self) -> Result<(), String> {
        scratchy_target_metal::device::detect_metal_profile()
            .map(|_| ())
            .ok_or_else(|| {
                "No Metal device detected. Metal backend requires macOS with Apple Silicon."
                    .to_string()
            })
    }

    /// A preset lowers when each storage it states is computed by one of Metal's rows: the
    /// dense one, or a packed-code family's ([`CodesFormat::first_of`], the gemm's and the expert
    /// banks' one match).
    fn lowers_preset(&self, storages: &[Storage]) -> bool {
        storages.iter().all(|storage| {
            let scheme = storage.scheme();
            Row::DENSE.accepts(&scheme) || CodesFormat::first_of(&scheme).is_some()
        })
    }

    /// Every packed-code kernel takes its own weight's width and group, so a per-module storage
    /// map lowers.
    fn lowers_module_storages(&self) -> bool {
        true
    }

    /// Every model whose geometry the int8 codec takes stores its KV cache as int8 codes; the
    /// rest stay dense and are named in the build output.
    fn kv_store(&self) -> KvStore {
        KvStore::Int8(scratchy_target_metal::kv_int8::METAL_CODED_HEADS)
    }

    /// The splice copies the tower's embeddings into the image-placeholder rows
    /// (`SpliceMmEmbeds`); a text-only batch makes it a no-op.
    fn splices_mm_embeds(&self) -> bool {
        true
    }

    fn facade(&self) -> TokenStream {
        quote! { ::scratchy_target_metal }
    }

    /// The baked kernels, each once for every arch that names it (`crate::__metal_bake::K_<key>`).
    fn shared_root_modules(&self) -> &'static [&'static str] {
        &["__metal_bake"]
    }

    fn weights_fields(&self) -> TokenStream {
        quote! {
            /// Lazy-initialized `MetalWorkerPool<Self>` used by
            /// the metal `forward` body. Constructed on the
            /// first call (caller-passed `ctx.kv_cache` provides
            /// the per-layer KV buffers the runtime_factory
            /// closure captures); after that every forward
            /// reuses the same pool. The `OnceLock` lets the
            /// pool live as a field on `Weights` without an
            /// `Arc`-cycle — it borrows `&Weights` for each
            /// `pool.forward(weights, ...)` call instead.
            pub metal_pool: ::std::sync::OnceLock<
                ::scratchy_target_metal::interpreter::metal::MetalWorkerPool<Self>,
            >,
            /// The arena of the model whose forwards follow this one's on its command buffer
            /// (its MTP head), which `metal_pool` holds in its own: set before the pool is
            /// built (`MetalWeights::metal_host`), a fact of this model, not of the device
            /// it shares with other models' pools.
            pub metal_guest: ::std::sync::OnceLock<
                ::scratchy_target_metal::interpreter::metal::GuestArena,
            >,
        }
    }

    fn load_fn(&self, cx: &LoadCx<'_>) -> TokenStream {
        let LoadCx {
            weights_ctor,
            lets,
            field_shorthand,
            packed_splits_prelude,
            rope_context_init,
            ..
        } = cx;
        quote! {
            /// The `stream` is `()` and unused; the body shares the canonical's `lets`
            /// and `field_shorthand`. The
            /// RoPE tables are not built here but with the pool
            /// (`rope_tables`), once the KV cache is sized. The packed codes it placed are stored
            /// as this device's tapes read them before it returns (`BindSources::store_codes`).
            #[allow(clippy::too_many_lines, unused_variables)]
            pub fn load(
                gw: &mut crate::__gpu::weights::GpuWeights,
                stream: crate::__gpu::LoadStream,
                max_model_len: usize,
                tp_rank: u8,
            ) -> ::anyhow::Result<Weights> {
                #packed_splits_prelude
                #(#lets)*
                let weights = #weights_ctor {
                    #(#field_shorthand,)*
                    #rope_context_init
                    metal_pool: ::std::sync::OnceLock::new(),
                    metal_guest: ::std::sync::OnceLock::new(),
                };
                let class = ::scratchy_target_metal::interpreter::metal::device_class(
                    gw.allocator().device(),
                )
                .map_err(|e| ::anyhow::anyhow!("{e}"))?;
                // SAFETY: this load placed every codes tensor `weights` holds but those it was
                // lent (stored by their lender), and no command has read one.
                unsafe {
                    <#weights_ctor as ::scratchy_target_metal::interpreter::metal::BindSources>
                        ::store_codes(&weights, class)
                };
                Ok(weights)
            }
        }
    }

    /// `RopeTables` and `Weights::rope_tables`, which builds them: the metal pool builds the RoPE
    /// tables it binds once the KV cache is sized, for the positions its block table reaches — the
    /// KV cap rung the pool runs on, picked from `max_model_len` and the blocks the memory budget
    /// funds — rather than at load for every position the checkpoint names. A launch whose KV
    /// cache holds less than `max_position_embeddings` builds only the rows it can serve. The
    /// pool's binder takes them ([`BindSources::RopeTables`]), so it binds none before they exist.
    ///
    /// [`BindSources::RopeTables`]: scratchy_target_metal::interpreter::metal::BindSources
    fn weights_impl(&self, cx: &LoadCx<'_>) -> TokenStream {
        let LoadCx {
            uses_rotary,
            uses_rotary_local,
            rope_rows,
            rotary_load,
            rotary_local_load,
            ..
        } = *cx;
        let table = quote!(crate::__gpu::rotary::RotaryCache<crate::__gpu::weights::Home>);
        // Each table the model reads: its field, and its name as `rotary_load` binds it.
        let tables: Vec<syn::Ident> =
            [(uses_rotary, "rotary"), (uses_rotary_local, "rotary_local")]
                .into_iter()
                .filter(|&(used, _)| used)
                .map(|(_, name)| format_ident!("{name}"))
                .collect();
        let body = if tables.is_empty() {
            quote! {
                let _ = (ctx, device);
                Ok(RopeTables {})
            }
        } else {
            quote! {
                let reach = ctx.kv_cache.max_blocks_per_seq * ctx.kv_cache.block_size;
                let max_model_len = ::core::cmp::min(self.max_model_len, reach);
                let gw = &mut crate::__gpu::weights::GpuWeights::empty((*device.allocator).clone());
                #rope_rows
                #rotary_load
                #rotary_local_load
                Ok(RopeTables { #(#tables),* })
            }
        };
        quote! {
            /// The model's RoPE tables, built for the positions its pool's KV cache reaches
            /// ([`Weights::rope_tables`]).
            #[cfg(scratchy_target = "metal")]
            pub struct RopeTables {
                #(pub #tables: #table,)*
            }

            impl Weights {
                /// Its RoPE tables, for the positions `ctx`'s KV cache reaches.
                #[cfg(scratchy_target = "metal")]
                pub fn rope_tables(
                    &self,
                    ctx: &crate::__gpu::ForwardCtx,
                    device: &crate::__gpu::GpuDevice,
                ) -> ::anyhow::Result<RopeTables> {
                    #body
                }
            }
        }
    }

    /// What a shim shares with its canonical: its forward entry points and its baked tables —
    /// variant-specific differences (quant format, fingerprint) are load-time only, and the
    /// static bucket plans are byte-identical.
    fn shim_items(&self, canonical: &syn::Ident) -> TokenStream {
        quote! {
            // `dump` is the per-variant `scr model info` accessor.
            #[cfg(scratchy_target = "metal")]
            pub use super::#canonical::dump;

            #[cfg(scratchy_target = "metal")]
            pub use super::#canonical::{
                forward, forward_chain_with_encoder, forward_onto, forward_with_metal_followup,
                metal_rope_rows, onto_read, onto_release, onto_then,
                METAL_BUCKETS, METAL_OFF_TAPE, METAL_RUNGS,
            };
        }
    }

    fn model(&self, cx: &ModelCx<'_>) -> ModelEmission {
        crate::model::emit(cx)
    }

    fn loaded_model(&self, cx: &DispatchCx<'_>) -> TokenStream {
        crate::dispatch::emit(cx)
    }
}
