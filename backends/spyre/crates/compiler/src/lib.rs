// SPDX-License-Identifier: Apache-2.0
//! Spyre's compile-time emission. The shared pipeline (`scratchy-forward-compiler-macro`) calls
//! [`Spyre`] through its `TargetEmitter` seam; the per-model bake — the decode/prefill ladders
//! lowered to KTIR and SuperDSC, the launch wiring, the sharded worlds — is `bake`'s, and the
//! baked programs reach the binary as const tokens (`ktir_tokens`).

mod bake;
mod ktir_tokens;
mod weights;

use proc_macro2::TokenStream;
use quote::quote;
use scratchy_forward_compiler_macro::target::{
    BakeCx, DispatchCx, KvStore, LoadCx, StructCx, TargetEmitter, WeightsStruct,
};

/// The spyre target's emitter.
pub struct Spyre {
    /// The float8 (e4m3) KV cache (`kv/fp8`, the spyre CLI's card default (`spyre-hw`)): every
    /// model the build bakes whose KV heads are whole float8 sticks ([`FP8_HEADS`]) stores it as
    /// float8, the reference's `kv_cache_dtype=fp8`; every other model keeps its 16-bit cache.
    kv_fp8: bool,
}

impl Spyre {
    /// The spyre emitter, with the float8 KV cache when `kv_fp8`.
    pub const fn new(kv_fp8: bool) -> Self {
        Self { kv_fp8 }
    }

    /// Whether it bakes the float8 KV cache.
    pub const fn get(self) -> bool {
        self.kv_fp8
    }
}

/// ⭐ THE HEADS SPYRE'S FLOAT8 KV STORE HOLDS — whole sticks of the card's float8 format, its
/// [`DataFormat::ELEMS_PER_STICK`](ktir_superdsc::superdsc_opspec::DataFormat::ELEMS_PER_STICK)
/// (the device's flit at one byte an element: the stick every float8 pool row is laid in).
pub const FP8_HEADS: scratchy_ir::Fp8Heads = match std::num::NonZeroU32::new(
    <ktir_superdsc::superdsc_opspec::Fp8 as ktir_superdsc::superdsc_opspec::DataFormat>::ELEMS_PER_STICK,
) {
    Some(stick) => scratchy_ir::Fp8Heads::new(stick),
    None => panic!("a float8 stick holds elements"),
};

impl Spyre {
    /// The emitter a build's KV features name: `kv/dense` (`kv-dense`) named wins over `kv/fp8`
    /// (`kv-fp8`, the spyre CLI's card default (`spyre-hw`)), so a 16-bit-KV build needs no
    /// `--no-default-features`.
    pub const fn of_kv_features(kv_fp8: bool, kv_dense: bool) -> Self {
        Self {
            kv_fp8: kv_fp8 && !kv_dense,
        }
    }
}

impl TargetEmitter for Spyre {
    fn name(&self) -> &'static str {
        "spyre"
    }

    fn kv_store(&self) -> KvStore {
        if self.kv_fp8 {
            KvStore::Fp8E4m3(FP8_HEADS)
        } else {
            KvStore::Dense
        }
    }

    fn facade(&self) -> TokenStream {
        // The host target re-exports the neutral surface (`weights` defaulted to
        // `SpyreAllocator`, `LoadStream`, `BackendAllocator`) the emitted load/fingerprint code
        // names through `crate::__gpu::…`.
        quote! { ::scratchy_target_spyre }
    }

    fn weights_struct(&self, cx: &StructCx<'_>) -> Option<WeightsStruct> {
        Some(weights::weights_struct(cx))
    }

    fn load_fn(&self, cx: &LoadCx<'_>) -> TokenStream {
        let LoadCx {
            weights_ctor,
            lets,
            field_shorthand,
            packed_splits_prelude,
            marlin_prelude,
            bnb4_prelude,
            fp8_prelude,
            rope_rows,
            rotary_load,
            rotary_local_load,
            rotary_init,
            rotary_local_init,
            rope_context_init,
            ..
        } = cx;
        quote! {
            /// It builds the real `Weights` through `crate::__gpu`'s loader `*Ops`, which
            /// `scratchy-target-spyre` provides (backed by the neutral allocator-generic
            /// loaders + `SpyreAllocator`). `stream` is `()` (`LoadStream`); rotary loads from
            /// `GpuWeights` (no stream).
            #[allow(clippy::too_many_lines, unused_variables)]
            pub fn load(
                gw: &mut crate::__gpu::weights::GpuWeights,
                stream: crate::__gpu::LoadStream,
                max_model_len: usize,
                tp_rank: u8,
            ) -> ::anyhow::Result<Weights> {
                use crate::__gpu::layers::{
                    LinearLayerOps as _, EmbeddingOps as _, RmsNormOps as _, LayerNormOps as _,
                    GatedDeltaNetOps as _,
                };
                use crate::__gpu::layers_quant::{
                    MarlinLoadOps as _, Fp8LoadOps as _, Fp8BlockLoadOps as _, Bnb4bitLoadOps as _,
                    AffineQuantEmbeddingOps as _,
                };
                use crate::__gpu::layers_moe::{
                    DeepSeekV2MoEOps as _, DeepSeekV2Fp8BlockMoEOps as _,
                    DeepSeekV2GgmlMoEOps as _, FusedMoEOps as _, SharedFusedMoEOps as _,
                    Gemma4RouterOps as _, SwitchGluExpertsOps as _,
                };
                use crate::__gpu::rotary::CudaRotaryExt as _;
                #packed_splits_prelude
                // ⛔ THE QUANT PRELUDES, because the `#lets` below are the shared per-accessor
                // load plans and they REFERENCE these bindings (`__fp8_dtype`, `__marlin_ws`,
                // `__bnb_code`). Omitting them does not disable quant — it emits a load body
                // that names an undefined local. Each prelude elides itself when the model has
                // no accessor of that kind, so a dense model is unaffected.
                #marlin_prelude
                #bnb4_prelude
                #fp8_prelude
                #(#lets)*
                #rope_rows
                #rotary_load
                #rotary_local_load
                Ok(#weights_ctor {
                    #(#field_shorthand,)*
                    #rotary_init
                    #rotary_local_init
                    #rope_context_init
                })
            }
        }
    }

    fn shim_items(&self, canonical: &syn::Ident) -> TokenStream {
        // A shim shares its canonical's solve, so the canonical owns the embedded `KTIR_BUNDLE`
        // AND `SENGRAPH_BUNDLE`. Re-export BOTH so the shim's `ktir_bundle()` AND
        // `sengraph_bundle()` arms resolve symmetrically (re-exporting only `KTIR_BUNDLE` left
        // `--target sendnn` unresolvable for a shim).
        quote! { pub use super::#canonical::{KTIR_BUNDLE, SENGRAPH_BUNDLE}; }
    }

    fn loaded_model(&self, cx: &DispatchCx<'_>) -> TokenStream {
        // One arm per compiled model, each naming its own module's item: the ONE matched variant
        // answers every accessor, so the bundle, the wiring and the weights cannot come from two
        // different variants.
        let arms = |body: &dyn Fn(&syn::Ident) -> TokenStream, binds: bool| -> Vec<TokenStream> {
            cx.variants
                .iter()
                .map(|(variant, model)| {
                    let rhs = body(model);
                    if binds {
                        quote! { Weights::#variant(w) => #rhs, }
                    } else {
                        quote! { Weights::#variant(_) => #rhs, }
                    }
                })
                .collect()
        };
        let any = |item: &str| {
            let item = syn::Ident::new(item, proc_macro2::Span::call_site());
            move |model: &syn::Ident| {
                quote! {
                    &#model::#item
                        as &'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync)
                }
            }
        };
        let ktir_bundle_arms = arms(&any("KTIR_BUNDLE"), false);
        let sengraph_bundle_arms = arms(&any("SENGRAPH_BUNDLE"), false);
        let superdsc_wiring_arms = arms(&any("SUPERDSC_WIRINGS"), false);
        let superdsc_tp_arms = arms(&any("SUPERDSC_TP"), false);
        // These arms BIND the inner weights: the point is to reach real fields, which is why
        // this cannot be a lookup table in the worker.
        let superdsc_weight_arms = arms(&|model| quote! { #model::superdsc_weights(w) }, true);
        let superdsc_embed_arms = arms(&|model| quote! { #model::superdsc_embed(w) }, true);
        let rows = (cx.arch_rows)(quote! { ::scratchy_target_spyre::SpyreWeights });
        quote! {
            impl ::scratchy_target_spyre::SpyreWeights for Weights {
                fn ktir_bundle(
                    &self,
                ) -> Option<&'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync)>
                {
                    Some(match self {
                        #(#ktir_bundle_arms)*
                    })
                }

                fn superdsc_weights(
                    &self,
                ) -> Option<::anyhow::Result<Vec<::scratchy_target_spyre::BoundWeight>>> {
                    Some(match self {
                        #(#superdsc_weight_arms)*
                    })
                }

                fn superdsc_wiring(
                    &self,
                ) -> Option<&'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync)>
                {
                    Some(match self {
                        #(#superdsc_wiring_arms)*
                    })
                }

                fn superdsc_tp(
                    &self,
                ) -> Option<&'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync)>
                {
                    Some(match self {
                        #(#superdsc_tp_arms)*
                    })
                }

                fn superdsc_embed(
                    &self,
                ) -> Option<::anyhow::Result<::scratchy_target_spyre::GpuTensor>> {
                    Some(match self {
                        #(#superdsc_embed_arms)*
                    })
                }

                fn sengraph_bundle(
                    &self,
                ) -> Option<&'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync)>
                {
                    Some(match self {
                        #(#sengraph_bundle_arms)*
                    })
                }
            }

            #(
                ::scratchy_forward_compiler::inventory::submit! {
                    ::scratchy_target_spyre::SpyreArchRegistration::new(#rows)
                }
            )*
        }
    }

    fn bake_model(&self, cx: &BakeCx<'_>) -> TokenStream {
        let mut out = TokenStream::new();
        match cx.decode_bounds {
            Some(decode_bounds) => bake::dump_wavefront_mega(
                cx.program,
                cx.model,
                cx.facts,
                cx.fuf,
                cx.inferred,
                decode_bounds,
                &mut out,
                cx.dump_dir,
            ),
            None => eprintln!(
                "[wavefront] {}: no decode (num_tokens=1) workload point",
                cx.model.source_stem
            ),
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `kv/dense` named wins over the default `kv/fp8`; `kv/fp8` alone selects the float8 store;
    /// naming neither keeps the 16-bit one.
    #[test]
    fn kv_dense_named_wins_over_the_float8_default() {
        let store = |fp8, dense| Spyre::of_kv_features(fp8, dense).kv_store();
        assert_eq!(store(true, false), KvStore::Fp8E4m3(FP8_HEADS));
        assert_eq!(store(true, true), KvStore::Dense);
        assert_eq!(store(false, true), KvStore::Dense);
        assert_eq!(store(false, false), KvStore::Dense);
    }

    /// Spyre's float8 heads are its float8 format's sticks: 128 elements.
    #[test]
    fn the_float8_heads_are_the_formats_sticks() {
        assert_eq!(FP8_HEADS.elems_per_stick(), 128);
    }
}
