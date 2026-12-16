// SPDX-License-Identifier: Apache-2.0
//! ONE CANONICAL, LOWERED — the entry the `#[forward]` macro calls for each decode canonical.
//!
//! Metal's orchestration of the shared passes: the tape and its re-roll ([`tape_program`]), the
//! fold pass under `op_abi::METAL_FUSIONS` and its narrow-band twin, the colourer under
//! `op_abi::METAL_COLOUR_FACTS`. Then
//! metal's step records ([`steps_from_tape`]), laid out along the ROLLED tape and proven against
//! the unrolled layout; where the roll does not prove, the cut is moved until it does. Out come
//! the step tape the bake lowers — each row's weights named by the model's [`SourceManifest`],
//! which the macro emits the model's resolver from — and the arena the bucket statics are sized
//! from.
//!
//! [`tape_program`]: crate::tape_program
//! [`steps_from_tape`]: crate::steps_from_tape

use proc_macro2::{Literal, TokenStream};
use quote::{format_ident, quote};
use scratchy_forward_compiler_frontend::classified::WeightId;
use scratchy_ir::model_facts::ModelFacts;
use scratchy_subtile::handoff::{LoweredDecode, SlotMap, WeightKind, WeightSlot};
use scratchy_subtile::kv_codec::{KvCodecError, expand_kv_codec};
use scratchy_subtile::sample_rows::{ResultRows, SampleRowsError, expand_sample_rows};
use scratchy_subtile::subtile_ir::ExpertBody;
use scratchy_subtile::tape_colouring::{Colour, ColourCount, ColourError, colour_tape};
use scratchy_subtile::tape_folding::{FoldError, FusionTable, ModelFoldFacts, fold_tape};
use scratchy_subtile::wave_schedule::wave_order;
use scratchy_target_metal::from_tape::{TapeItem, roll_at};
use scratchy_target_metal::op_abi::{
    METAL_COLOUR_FACTS, METAL_FUSIONS, METAL_FUSIONS_NARROW, METAL_KV_CODEC, METAL_SAMPLE_ROWS,
    METAL_WAVE_ORDER_ROWS, MetalFusion, metal_colour_rule, metal_guard_gates,
};
use scratchy_target_metal::tape::ids::{ArenaSlotIdx, SourceIx};
use scratchy_target_metal::tape::lowered::Fence;
use scratchy_target_metal::tape::step::{
    HiddenSize, LayerId, MetalStep, MetalStepTape, PackedBits, PackedGroupSize, RotaryTables,
    RowSource, StepRow,
};

use scratchy_target_metal::tape::kernel_constants::CodesLayout;
use scratchy_target_metal::tape::lowered::{GenClass, WeightTensor};
use scratchy_target_metal::tape::lowering::TapeHalf;

use scratchy_forward_compiler_macro::codegen::ModelDims;
use scratchy_forward_compiler_macro::stored::{Held, HeldTensor};
use scratchy_tensors::bundle_roles::BundleRole;
use scratchy_tensors::stored::Role as StoredRole;

use crate::static_tape::{SourceBound, SourcesBound};

use crate::steps_from_tape::{
    Assembled, MoeBits, OpColours, Recording, RowOperand, StepRefusal, UnrolledSteps, WeightRead,
    assemble, proves,
};

/// A model's SOURCE MANIFEST: every weight family its tapes bind — a `(kind, accessor)` bundle on
/// the model's `Weights`, every layer — in first-seen order. A family's position is the
/// [`SourceIx`] its rows' `Binding::Source`s carry; [`Self::resolver`] is the model's resolver.
#[derive(Default)]
pub struct SourceManifest {
    families: Vec<WeightSlot>,
    /// The families the model names itself, not an op's operand: the rotary tables and the
    /// embedding table ([`ModelNamed`]). Only these are bound with no read naming their weight.
    named: std::collections::HashSet<SourceIx>,
}

/// A family a row names because the model does, not because an op reads it through an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelNamed {
    /// A rotary table (`rotary`, `rotary_local`): no field holds it.
    Rotary,
    /// The embedding table, named by the model's `embed_base`: the embed op reads token ids, not
    /// the table, so no operand of it is the weight.
    Embedding,
}

impl ModelNamed {
    /// Which, if either, `site` is, the model's embedding table being under `embed_base`.
    fn of(site: &WeightSlot, embed_base: &str) -> Option<Self> {
        match site.kind {
            WeightKind::CosSin => Some(Self::Rotary),
            WeightKind::Embedding if site.base == embed_base => Some(Self::Embedding),
            WeightKind::Embedding
            | WeightKind::RmsNorm
            | WeightKind::LayerNorm
            | WeightKind::Linear
            | WeightKind::FusedMoe
            | WeightKind::SharedFusedMoe
            | WeightKind::GemmaRouter
            | WeightKind::GemmaSwitchGlu
            | WeightKind::GatedDeltaNet
            | WeightKind::AttnSinks
            | WeightKind::Tensor
            | WeightKind::GptOssMoe => None,
        }
    }
}

impl SourceManifest {
    /// `family`'s index, interning it on first sight.
    pub fn intern(&mut self, family: &WeightSlot) -> SourceIx {
        let at = self.families.iter().position(|f| f == family);
        let at = at.unwrap_or_else(|| {
            self.families.push(family.clone());
            self.families.len() - 1
        });
        SourceIx(at as u32)
    }

    /// `family`'s index when a row has already interned it, `None` when no row of any canonical
    /// reads through it. A lookup, never an intern: a family nothing binds must not take an index.
    pub fn family(&self, family: &WeightSlot) -> Option<SourceIx> {
        self.families
            .iter()
            .position(|f| f == family)
            .map(|at| SourceIx(at as u32))
    }

    /// A row's reads, each with the family of the site it reads through. A read through no site
    /// the manifest interned names no family a command binds, so none is kept.
    fn reads(&self, reads: &[WeightRead]) -> Vec<(SourceIx, u32)> {
        (reads.iter())
            .filter_map(|(site, id)| {
                let at = self.families.iter().position(|f| f == site)?;
                Some((SourceIx(at as u32), *id))
            })
            .collect()
    }

    /// A row's sites' families, each interned; a site the model names itself ([`ModelNamed`],
    /// its embedding under `embed_base`) is noted as one.
    fn row(&mut self, site: &[WeightSlot], embed_base: &str) -> Vec<RowSource> {
        let mut source = |s: &WeightSlot| {
            let ix = self.intern(s);
            if ModelNamed::of(s, embed_base).is_some() {
                self.named.insert(ix);
            }
            RowSource {
                kind: s.kind.clone(),
                ix,
            }
        };
        site.iter().map(&mut source).collect()
    }

    /// The rotary table each attention class re-ropes cached K with: the global `rotary`, and
    /// for sliding layers `rotary_local` when the model declares one.
    pub fn rotary_tables(&mut self, local: bool) -> RotaryTables {
        let mut table = |base: &str| {
            let (kind, base) = (WeightKind::CosSin, base.to_string());
            let ix = self.intern(&WeightSlot { kind, base });
            self.named.insert(ix);
            ix
        };
        let global = table("rotary");
        let sliding = if local { table("rotary_local") } else { global };
        RotaryTables { global, sliding }
    }

    /// The model's source slots ([`slot`]): one per family whose field holds a typed handle
    /// (`handle`: its type and the marker of the DSL weights it stands in for, by field base),
    /// which reaches the field through the slot.
    pub fn resolver(
        &self,
        handle: &dyn Fn(&str) -> Option<(TokenStream, TokenStream)>,
    ) -> Resolver {
        let ids = quote!(::scratchy_target_metal::tape::ids);
        let (mut slots, mut typed) = (Vec::new(), std::collections::HashSet::new());
        for (n, f) in (0u32..).zip(&self.families) {
            let Some((ty, weights)) = handle(&f.base) else {
                continue;
            };
            let (ix, base) = (Literal::u32_unsuffixed(n), format_ident!("{}", f.base));
            let s = slot(SourceIx(n));
            typed.insert(SourceIx(n));
            slots.push(quote! {
                pub enum #s {}
                impl ::scratchy_target_metal::tape::typed::Source for #s {
                    type Model = Weights;
                    type Handle = #ty;
                    type Weights = #weights;
                    const IX: #ids::SourceIx = #ids::SourceIx(#ix);
                    fn at(w: &Weights, layer: #ids::LayerId) -> &#ty {
                        w.#base(layer.get())
                    }
                }
            });
        }
        Resolver {
            tokens: quote!(#(#slots)*),
            typed,
            named: self.named.clone(),
        }
    }

    /// The model's `BindSources` impl: per device class, every tensor its tapes bind (`bound`),
    /// each a straight read of its field at each layer they bind it at — through its family's
    /// typed handle (`typed`) where it has one, its role's field of the struct its storage
    /// generates (`dims`) — and the store of its packed codes as every command reading them reads
    /// them, each range once: by the field whose tensors it is ([`ModelDims::tensors_of`]: a tied
    /// head's are its embedding's), whichever families read it, at any layer for a field of one
    /// tensor for every layer (`unindexed`); none of a weight `lent` names it borrows, which it
    /// reads as its lender stored it — plain, never planes. A weight it lends is stored, plain, on
    /// every class it binds anything on, or the model does not build.
    pub fn binder(
        &self,
        typed: &std::collections::HashSet<SourceIx>,
        dims: &ModelDims,
        bound: &SourcesBound,
        lent: &Lent<'_>,
        unindexed: &std::collections::BTreeSet<String>,
    ) -> Result<TokenStream, String> {
        let m = quote!(::scratchy_target_metal::interpreter::metal);
        let lowered = quote!(::scratchy_target_metal::tape::lowered);
        let (mut arms, mut store_arms) = (Vec::new(), Vec::new());
        let (mut binds_any, mut binds_rope) = (false, false);
        let mut lent_stored = Vec::new();
        for class in crate::static_tape::CLASSES {
            let slots = (bound.classes().iter()).find(|c| c.class == class);
            let slots = slots.map_or(&[][..], |c| c.sources.as_slice());
            let (mut binds, mut stores) = (Vec::new(), CodesStores::default());
            for b in slots {
                let (bind, codes) = self.bind_one(b, typed, dims)?;
                binds.push(bind);
                let base = &self.families[b.ix.0 as usize].base;
                match (codes, lent) {
                    (Some((_, runs)), Lent::Borrows(borrowed)) if borrowed.contains(base) => {
                        if let Some((codes, _)) = (runs.iter()).find(|(c, _)| !c.plain()) {
                            return Err(format!(
                                "field `{base}` {:?} on {class:?}: a head reads the codes it is \
                                 lent as {codes:?}, but its lender stores them plain",
                                b.which
                            ));
                        }
                    }
                    (Some((path, runs)), _) => {
                        let layered = !unindexed.contains(base);
                        stores.note(dims.tensors_of(base), b.which, path, runs, layered)?;
                    }
                    (None, _) => {}
                }
                binds_rope |= self.families[b.ix.0 as usize].kind == WeightKind::CosSin;
            }
            if !binds.is_empty()
                && let Lent::Lends(lendable) = lent
            {
                for (name, base) in *lendable {
                    lent_stored.push((class, name.as_str(), stores.at(dims.tensors_of(base))));
                }
            }
            binds_any |= !binds.is_empty();
            let v = format_ident!("{class:?}");
            arms.push(quote!(#lowered::GenClass::#v => { #(#binds)* }));
            let stores = stores.tokens();
            store_arms.push(quote!(#lowered::GenClass::#v => { #(#stores)* }));
        }
        // The RoPE tables, which a model binding no rotary table reads nothing of.
        let rope = match binds_rope {
            true => format_ident!("rope"),
            false => format_ident!("_rope"),
        };
        // A model every canonical of which metal refused (dense MoE) binds no source at all.
        let (body, stores) = if binds_any {
            (
                quote! {
                    let mut table = #m::SourceTable::default();
                    match class {
                        #(#arms)*
                    }
                    table
                },
                quote! {
                    match class {
                        #(#store_arms)*
                    }
                },
            )
        } else {
            (
                quote! {
                    let _ = class;
                    #m::SourceTable::default()
                },
                quote!(let _ = class;),
            )
        };
        let lent_codes = match lent {
            Lent::Lends(lendable) => self.lent_codes(typed, dims, lendable, &lent_stored)?,
            Lent::Borrows(_) => quote!(::std::vec::Vec::new()),
        };
        Ok(quote! {
            impl #m::BindSources for Weights {
                type RopeTables = RopeTables;

                unsafe fn store_codes(&self, class: #lowered::GenClass) {
                    #stores
                }

                fn bind_sources(
                    &self,
                    class: #lowered::GenClass,
                    #rope: &RopeTables,
                ) -> #m::SourceTable {
                    #body
                }

                fn lent_codes(
                    &self,
                ) -> ::std::vec::Vec<(
                    &'static str,
                    ::scratchy_target_metal::GpuTensor<::scratchy_target_metal::MetalHome>,
                )> {
                    #lent_codes
                }
            }
        })
    }

    /// The packed codes of each weight this model lends a head (`lendable`: the name a lend
    /// relocates, the field it is held at), as its load placed and stored them: plain, on every
    /// class this model binds anything on (`stored`: each class's layout of each lent name, if
    /// its load stores it), which a head reads them as.
    fn lent_codes(
        &self,
        typed: &std::collections::HashSet<SourceIx>,
        dims: &ModelDims,
        lendable: &[(String, String)],
        stored: &[(GenClass, &str, Option<CodesLayout>)],
    ) -> Result<TokenStream, String> {
        let mut lent = Vec::new();
        for (name, base) in lendable {
            let what = format!("lent weight `{name}` (field `{base}`)");
            let Some(n) = (self.families.iter()).position(|f| {
                &f.base == base && matches!(f.kind, WeightKind::Linear | WeightKind::Embedding)
            }) else {
                return Err(format!(
                    "{what}: no linear or embedding family reads its field"
                ));
            };
            let (layer, value) = self.layer_value(SourceIx(n as u32), typed);
            let held = held_tensor(dims, base, &what, (layer, value), |held, under| {
                held.tensor(None, StoredRole::Codes, under)
            })?;
            if !held.packed {
                continue;
            }
            for (class, _, codes) in (stored.iter()).filter(|(_, n, _)| n == name) {
                match codes {
                    Some(codes) if codes.plain() => {}
                    Some(codes) => {
                        return Err(format!(
                            "{what} on {class:?}: its load stores its codes {codes:?}, but a \
                             head reads the codes it is lent plain"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "{what} on {class:?}: its load stores none of its codes, which a \
                             head reads as stored"
                        ));
                    }
                }
            }
            let path = held.path;
            lent.push(quote!({ let l = 0u32; (#name, #path) }));
        }
        Ok(quote!(::std::vec![#(#lent),*]))
    }

    /// A family's layer `l`, by reference (`layer`, whose fields a read reaches through its
    /// handle's `Deref`) and copied out (`value`): through its typed handle where it has one.
    fn layer_value(
        &self,
        ix: SourceIx,
        typed: &std::collections::HashSet<SourceIx>,
    ) -> (TokenStream, TokenStream) {
        let ids = quote!(::scratchy_target_metal::tape::ids);
        let base = format_ident!("{}", self.families[ix.0 as usize].base);
        if typed.contains(&ix) {
            let s = slot(ix);
            let at = quote!(<#s as ::scratchy_target_metal::tape::typed::Source>::at(self, #ids::LayerId(l)));
            (at.clone(), quote!(**#at))
        } else {
            (quote!(self.#base(l)), quote!(*self.#base(l)))
        }
    }

    /// The binding of the tensor `b` at each layer its tapes bind it at, and, for packed codes,
    /// their path under a layer `l` and each run of layers their readers read alike.
    fn bind_one(
        &self,
        b: &SourceBound,
        typed: &std::collections::HashSet<SourceIx>,
        dims: &ModelDims,
    ) -> Result<(TokenStream, Option<(TokenStream, CodesRuns)>), String> {
        let m = quote!(::scratchy_target_metal::interpreter::metal);
        let ids = quote!(::scratchy_target_metal::tape::ids);
        let (ix, which) = (b.ix, b.which);
        let f = &self.families[ix.0 as usize];
        let (name, base) = (f.base.as_str(), format_ident!("{}", f.base));
        let what = format!("family `{name}` ({:?}) {which:?}", f.kind);
        let (layer, value) = self.layer_value(ix, typed);
        let plain = |t: TokenStream| HeldTensor {
            path: t,
            packed: false,
        };
        use StoredRole as R;
        use WeightKind as K;
        use WeightTensor as T;
        let tensor = match (&f.kind, which) {
            (K::CosSin, T::Weight) => plain(quote!(rope.#base.cos_sin_cache)),
            (K::RmsNorm | K::LayerNorm, T::Weight) => plain(quote!(#layer.weight)),
            (K::LayerNorm, T::Bias) => plain(quote!(#layer.bias)),
            (K::AttnSinks | K::Tensor, T::Weight) => plain(value),
            (K::Linear | K::Embedding, _) => {
                let role = match which {
                    T::Weight => R::Codes,
                    T::Scale => R::Scale,
                    T::Offset => R::Offset,
                    T::Bias => R::Bias,
                    _ => return Err(format!("{what}: a stored weight holds no such tensor")),
                };
                held_tensor(dims, name, &what, (layer, value), |held, under| {
                    held.tensor(None, role, under)
                })?
            }
            (
                K::GemmaSwitchGlu
                | K::GemmaRouter
                | K::FusedMoe
                | K::SharedFusedMoe
                | K::GptOssMoe
                | K::GatedDeltaNet,
                _,
            ) => held_tensor(dims, name, &what, (layer, value), |held, under| {
                (BUNDLE_ROLES.iter())
                    .filter(|&&(t, _, _)| t == which)
                    .find_map(|&(_, at, role)| held.tensor(Some(at), role, under.clone()))
            })?,
            (_, _) => return Err(format!("{what}: its family holds no such tensor")),
        };
        let n = Literal::u32_unsuffixed(ix.0);
        let which_v = format_ident!("{which:?}");
        let HeldTensor { path, packed } = tensor;
        let at = quote! {
            let at = #m::SourceAt {
                ix: #ids::SourceIx(#n),
                source: #name,
                which: ::scratchy_target_metal::tape::lowered::WeightTensor::#which_v,
                layer: #ids::LayerId(l),
            };
        };
        let layers: Vec<Literal> = b
            .layers
            .keys()
            .copied()
            .map(Literal::u32_suffixed)
            .collect();
        let bind = quote!(table.bind(at, #path););
        let bind = match &layers[..] {
            [one] => quote!({ let l = #one; #at #bind }),
            many => quote!(for l in [#(#many),*] { #at #bind }),
        };
        let codes = match packed {
            true => Some((path, b.codes(&what).map_err(|e| e.0)?)),
            false => None,
        };
        Ok((bind, codes))
    }
}

/// Each run of layers whose commands read a tensor's packed codes alike, and how.
type CodesRuns = Vec<(CodesLayout, Vec<u32>)>;

/// What a model's binder knows of the weights a head borrows of its target or any other model
/// may lend one: a head is lent its target's embedding and lm_head, which the target's load
/// stored ([`SourceManifest::binder`]); a target lends them, by the name a lend relocates and the
/// field each is held at.
#[derive(Clone, Copy)]
pub enum Lent<'a> {
    Borrows(&'a std::collections::BTreeSet<String>),
    Lends(&'a [(String, String)]),
}

/// One device class's codes stores: each packed codes tensor by the field whose tensors it is,
/// which of them it is, and its layer — so a tensor several families or fields read is stored
/// once — with how its readers read it and its path under a layer `l`.
#[derive(Default)]
struct CodesStores(
    std::collections::BTreeMap<(String, String, u32), (CodesLayout, String, TokenStream)>,
);

impl CodesStores {
    /// Note `which` of the tensors of the field `base`, at `path`, read per `runs`: one tensor a
    /// layer when `layered`, else one for every layer (its accessor reads no layer), stored at
    /// layer 0. Two families reading one tensor read it alike, or the model does not build.
    fn note(
        &mut self,
        base: &str,
        which: WeightTensor,
        path: TokenStream,
        runs: CodesRuns,
        layered: bool,
    ) -> Result<(), String> {
        for (codes, layers) in runs {
            for layer in layers {
                let layer = if layered { layer } else { 0 };
                let key = (base.to_string(), format!("{which:?}"), layer);
                match self.0.get(&key) {
                    Some((first, _, _)) if *first != codes => {
                        return Err(format!(
                            "field `{base}` {which:?} at layer {layer}: one family reads its codes \
                             {first:?}, another {codes:?}"
                        ));
                    }
                    Some(_) => {}
                    None => {
                        self.0.insert(key, (codes, path.to_string(), path.clone()));
                    }
                }
            }
        }
        Ok(())
    }

    /// How the codes of the field `base`'s weight are stored, by its tensor at layer 0 (a lent
    /// weight is one tensor for every layer), if this class stores them.
    fn at(&self, base: &str) -> Option<CodesLayout> {
        let key = (base.to_string(), format!("{:?}", WeightTensor::Weight), 0);
        self.0.get(&key).map(|(codes, _, _)| *codes)
    }

    /// The stores, each run of layers one path reads alike in one statement.
    fn tokens(self) -> Vec<TokenStream> {
        let mut runs: Vec<(CodesLayout, String, TokenStream, Vec<u32>)> = Vec::new();
        for ((_, _, layer), (codes, key, path)) in self.0 {
            match runs
                .iter_mut()
                .find(|(c, k, _, _)| *c == codes && *k == key)
            {
                Some((_, _, _, layers)) => layers.push(layer),
                None => runs.push((codes, key, path, vec![layer])),
            }
        }
        let store = quote!(::scratchy_target_metal::metal_allocator::store_affine_codes);
        (runs.into_iter())
            .map(|(codes, _, path, layers)| {
                let codes = codes_tokens(codes);
                let layers: Vec<Literal> = layers.into_iter().map(Literal::u32_suffixed).collect();
                // SAFETY: the load that placed it stores it, once: one statement per tensor.
                let one = quote!(unsafe { #store(#path, #codes) };);
                match &layers[..] {
                    [one_layer] => quote!({ let l = #one_layer; #one }),
                    many => quote!(for l in [#(#many),*] { #one }),
                }
            })
            .collect()
    }
}

/// The tensor `of` picks out of the struct field family `base` is held as, read off `layer` (a
/// reference to its value, and the value): the struct's, or, for a family whose layers are held
/// at several structs, a `match` over the enum of them, each arm its struct's. Every struct must
/// hold it, and all of them alike packed or not.
fn held_tensor(
    dims: &ModelDims,
    base: &str,
    what: &str,
    (layer, value): (TokenStream, TokenStream),
    of: impl Fn(&Held, TokenStream) -> Option<HeldTensor>,
) -> Result<HeldTensor, String> {
    let Some((family, helds)) = dims.held(base) else {
        return Err(format!("{what}: its field is held at no storage"));
    };
    let missing =
        |held: &Held| format!("{what}: its struct `{}` holds no such tensor", held.ident());
    match helds {
        [one] => of(one, layer).ok_or_else(|| missing(one)),
        layers => {
            let mut arms = Vec::new();
            let mut packed = None;
            for held in layers {
                let v = held.ident();
                let t = of(held, quote!(x)).ok_or_else(|| missing(held))?;
                if packed.is_some_and(|p| p != t.packed) {
                    return Err(format!(
                        "{what}: its layers' structs hold it packed and not"
                    ));
                }
                packed = Some(t.packed);
                let path = t.path;
                arms.push(quote!(__stored::#family::#v(x) => #path,));
            }
            Ok(HeldTensor {
                path: quote!(match #value { #(#arms)* }),
                packed: packed.unwrap_or(false),
            })
        }
    }
}

/// `codes`, as an expression.
fn codes_tokens(codes: CodesLayout) -> TokenStream {
    let c = quote!(::scratchy_target_metal::tape::kernel_constants::CodesLayout);
    match codes {
        CodesLayout::AsWritten => quote!(#c::AsWritten),
        CodesLayout::Offset8 => quote!(#c::Offset8),
        CodesLayout::Planes { k } => {
            let k = Literal::u32_unsuffixed(k);
            quote!(#c::Planes { k: #k })
        }
    }
}

/// The bundle role and stored role each bundle tensor binding reads: the one table of which
/// role's codes, scale and offset each is. A binding several roles answer (the router: a linear,
/// a corrected router's bare parameter or gpt-oss's; the score bias: a correction or gpt-oss's
/// router bias) reads the one its bundle holds; no bundle kind holds two.
const BUNDLE_ROLES: [(WeightTensor, BundleRole, StoredRole); 26] = {
    use BundleRole as P;
    use StoredRole as R;
    use WeightTensor as T;
    [
        (T::GemmaRouterGate, P::Proj, R::Codes),
        (T::GemmaPerExpertScale, P::PerExpertScale, R::Codes),
        (T::GemmaRouterScale, P::Scale, R::Codes),
        (T::MoeRouterGate, P::Router, R::Codes),
        (T::MoeRouterGate, P::CorrectedRouter, R::Codes),
        (T::MoeRouterGate, P::GptOssRouter, R::Codes),
        (T::MoeRouterBias, P::Correction, R::Codes),
        (T::MoeRouterBias, P::RouterBias, R::Codes),
        (T::MoeExpertGateLinearBias, P::GateBias, R::Codes),
        (T::MoeExpertUpLinearBias, P::UpBias, R::Codes),
        (T::MoeExpertDownLinearBias, P::DownBias, R::Codes),
        (T::MoeExpertGateW, P::Gate, R::Codes),
        (T::MoeExpertGateS, P::Gate, R::Scale),
        (T::MoeExpertGateB, P::Gate, R::Offset),
        (T::MoeExpertUpW, P::Up, R::Codes),
        (T::MoeExpertUpS, P::Up, R::Scale),
        (T::MoeExpertUpB, P::Up, R::Offset),
        (T::MoeExpertDownW, P::Down, R::Codes),
        (T::MoeExpertDownS, P::Down, R::Scale),
        (T::MoeExpertDownB, P::Down, R::Offset),
        (T::GdnConv1d, P::Conv, R::Codes),
        (T::GdnConvBias, P::ConvBias, R::Codes),
        (T::GdnALog, P::ALog, R::Codes),
        (T::GdnDtBias, P::DtBias, R::Codes),
        (T::GdnSkip, P::D, R::Codes),
        (T::GdnNorm, P::Norm, R::Codes),
    ]
};

/// The model's source slots, the families it declared one for ([`slot`]), and the families the
/// model names itself ([`ModelNamed`]).
pub struct Resolver {
    pub tokens: TokenStream,
    pub typed: std::collections::HashSet<SourceIx>,
    pub named: std::collections::HashSet<SourceIx>,
}

/// The source slot marker of family `ix`, beside the model's `Weights`.
pub fn slot(ix: SourceIx) -> proc_macro2::Ident {
    format_ident!("__Source{}", ix.0)
}

/// How a preset binds a gated MLP's gate and up projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpForm {
    /// ONE packed `__fused__` buffer, read by the fused gate/up kernel (dense).
    Packed,
    /// Two projections, then the activation-multiply (affine quant).
    Split,
}

/// The per-model facts the step records need beyond the tape — DATA, because the weight table,
/// program and model params they come from are the macro crate's types.
pub struct MetalStepFacts<'a> {
    /// The fields the weights' layers are held in: a site's base is its weight's family's, by
    /// `WeightId` and layer.
    pub families: &'a scratchy_forward_compiler_macro::weight_bindings::Families,
    /// The DSL weights (`WeightId`s) whose subtree declares its own `shared_expert`: that subtree
    /// owns the shared expert of the bank the weight is, so a fused MoE's internal shared tail is
    /// disabled. Looked up by the weight the bank's op reads, never by its accessor base.
    pub shared_expert_banks: &'a std::collections::BTreeSet<u32>,
    /// The embedding table's accessor base (the embed weight is not a tape source).
    pub embed_base: &'a str,
    /// The embedding's MLX-affine storage; `None` = dense.
    pub embed_quant: Option<(PackedGroupSize, PackedBits)>,
    /// The head weight the model's logits read (`codegen::head_weight`: a decoder's terminal
    /// gemm), `None` for an encoder. The head is the one weight a drafter borrows of its target
    /// (`LentWeight::LmHead`), reading its codes as the device stores them — and a tied head is
    /// the table's weight under another name — so the family reading it votes as-stored
    /// (`MetalStepTape::as_stored_sources`), whichever half reads it. A weight id, not a role:
    /// the rows' recordings name the ids they read, so the family resolves from them.
    pub head_weight: Option<WeightId>,
    pub mlp: MlpForm,
    /// A MoE layer's routed-expert projection widths, gate/up/down (`None` = the op's own).
    /// `None` altogether for an unquantized model: its MoE bits are never repacked.
    pub moe_expert_bits: Option<&'a MoeExpertBits<'a>>,
}

/// A MoE layer's routed-expert projection widths, gate/up/down (`None` = the op's own), for the
/// bank that DSL weight `WeightId` is (the weight its op reads) at a layer, its projections those
/// of the expert body's form.
pub type MoeExpertBits<'f> = dyn Fn(u32, LayerId, ExpertBody) -> [Option<PackedBits>; 3] + 'f;

/// Which canonical this is, for the log and the refusals.
#[derive(Clone, Copy)]
pub struct CanonicalAt<'a> {
    pub stem: &'a str,
    pub m: u64,
    /// The buckets it stands for, `m` among them: each runs its tape, codec guards realized at `m`.
    pub buckets: &'a [u64],
    /// The rows of its result the forward's caller reads: a decoder's sampled logits, an
    /// encoder's every row.
    pub rows: ResultRows,
}

/// Where the backbone's layer loop was cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollOutcome {
    /// Rolled, with `peel` leading iterations in the prologue.
    Rolled { peel: u32 },
    /// Every layer rolled by its class ([`scratchy_target_metal::from_tape::roll_layer_classes`]).
    LayerClasses,
    /// No cut proved: the unrolled layout.
    Unrolled,
}

/// One decode canonical, lowered.
pub struct MetalCanonical {
    pub steps: MetalStepTape,
    /// Parallel to `steps`' rows: the arena operands each row's step names.
    pub operands: StepOperands,
    pub colours: ColourCount,
    /// The colour holding the forward's result.
    pub result: Colour,
    /// The colour holding every row's final hidden state after the forward ran.
    pub hidden: ArenaSlotIdx,
    /// `(tile, output)` → colour, what the arena statics are sized from.
    pub arena: SlotMap,
    pub roll: RollOutcome,
}

/// A step tape's rows' arena operands: per backbone row, then per lm_head row, what each slot its
/// step names holds (`MetalStepTape::backbone` / `lm_head` index them alike).
#[derive(Clone, Debug, Default)]
pub struct StepOperands {
    pub backbone: Vec<Vec<RowOperand>>,
    pub lm_head: Vec<Vec<RowOperand>>,
    /// Per backbone row, then per lm_head row, the DSL weights its op reads, each with the family
    /// of the site it reads it through (`Recording::read`).
    pub backbone_weights: Vec<Vec<(SourceIx, u32)>>,
    pub lm_head_weights: Vec<Vec<(SourceIx, u32)>>,
}

impl StepOperands {
    /// The operands of row `row` of `half`.
    pub fn row(&self, half: TapeHalf, row: u32) -> &[RowOperand] {
        let rows = match half {
            TapeHalf::Backbone => &self.backbone,
            TapeHalf::LmHead => &self.lm_head,
        };
        rows.get(row as usize).map_or(&[], Vec::as_slice)
    }

    /// The DSL weights row `row` of `half`'s op reads, each with its site's family.
    pub fn weights(&self, half: TapeHalf, row: u32) -> &[(SourceIx, u32)] {
        let rows = match half {
            TapeHalf::Backbone => &self.backbone_weights,
            TapeHalf::LmHead => &self.lm_head_weights,
        };
        rows.get(row as usize).map_or(&[], Vec::as_slice)
    }
}

/// Why a canonical could not be lowered. The macro panics with it: a declared pilot has no
/// fallback.
#[derive(Debug)]
pub enum CanonicalRefusal {
    KvCodec(KvCodecError),
    SampleRows(SampleRowsError),
    Fold(FoldError),
    Colour(ColourError),
    Steps(StepRefusal),
    /// A bucket the canonical stands for realizes its codec guards unlike the canonical's rows.
    Guards {
        bucket: u64,
    },
}

impl std::fmt::Display for CanonicalRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KvCodec(e) => write!(f, "the shared KV codec pass refused: {e}"),
            Self::SampleRows(e) => write!(f, "the shared sample-rows pass refused: {e}"),
            Self::Fold(e) => write!(f, "the shared fold pass refused: {e}"),
            Self::Colour(e) => write!(f, "tape colorer refused a DECLARED pilot: {e}"),
            Self::Steps(e) => write!(f, "the step records refused a DECLARED pilot: {e}"),
            Self::Guards { bucket } => write!(
                f,
                "bucket {bucket} realizes its codec guards unlike this canonical's rows, which \
                 would realize them for it: the bucket folding must key on them"
            ),
        }
    }
}

/// The barriers a decode step of `m` sequences runs on the unrolled tape `t` (flags `flags`): the
/// fenced rows whose runtime gate lets them run on it.
fn decode_barriers(t: &Assembled, flags: &[Fence], m: u64) -> usize {
    use scratchy_target_metal::interpreter::metal::worker::{StepFacts, gate_matches};
    use scratchy_target_metal::tape::step::StepRow;
    let rows = m as u32;
    let decode = StepFacts {
        num_tokens: rows,
        num_seqs: rows,
        // A decode step samples its every row.
        sampled_rows: scratchy_target_metal::tape::ids::SampledRowCount(rows),
        unrotated_blocks: false,
        gdn_plain: true,
        // A decode step's sequences are one row each.
        gdn_plain_rows: false,
        draft_cycle: false,
        // A decode step's sequences are one row each.
        lane_rows: true,
    };
    let runs = |r: &StepRow| matches!(r, StepRow::Step(_, g) if gate_matches(*g, decode));
    (t.rows.iter().zip(flags))
        .filter(|&(r, f)| *f != Fence::None && runs(r))
        .count()
}

/// Lower one decode canonical: step tape (its weights interned into the model's `sources`),
/// colours and arena. `fusions` is the fold table this lowering runs under — the routed band
/// a chip class takes ([`lower_canonical_classed`]).
pub fn lower_canonical(
    l: &LoweredDecode,
    facts: &MetalStepFacts<'_>,
    consts: &ModelFacts,
    at: CanonicalAt<'_>,
    sources: &mut SourceManifest,
    fusions: &FusionTable<MetalFusion>,
) -> Result<MetalCanonical, CanonicalRefusal> {
    use CanonicalRefusal::Steps;
    let CanonicalAt {
        stem,
        m,
        buckets,
        rows,
    } = at;
    let guards = |m: u64| metal_guard_gates(m as u32);
    // ⭐ THE MODEL'S ATTENTION FACTS ride the ops themselves now, minted once at the
    // bridge: the codec, the tape program and its rolls read the op's own value, so a
    // canonical needs no attention facts of its own — a vision-tower canonical lowers
    // with none.
    if let Some(&bucket) = buckets.iter().find(|&&b| guards(b) != guards(m)) {
        return Err(CanonicalRefusal::Guards { bucket });
    }
    // Metal's int8 KV: the codec steps its declared facts insert.
    // Only on a model built with it (`ModelFacts::kv_codec`): a dense model runs none.
    let coded;
    // At metal's stores: a float8 model is a build error by name here (`MetalKvCodec::of`).
    let l = if scratchy_target_metal::MetalKvCodec::of(consts.kv_codec()).is_int8() {
        coded = expand_kv_codec(l, &METAL_KV_CODEC).map_err(CanonicalRefusal::KvCodec)?;
        &coded
    } else {
        l
    };
    // Metal's lm_head slice: the sampled rows its declared facts insert.
    let l =
        &expand_sample_rows(l, &METAL_SAMPLE_ROWS, rows).map_err(CanonicalRefusal::SampleRows)?;
    // Whether the gate/up projections fold is this model's fact: a dense preset has the fused
    // projection kernel, and an affine one the fused one-row matvec, for its one-row bucket.
    let fold_projections = facts.mlp == MlpForm::Packed || m == 1;
    // The affine matvecs add into the residual on every bucket in the matvec band (floor
    // `QMV_MATVEC_BAND_ROWS`, the qmv batch limit's minimum, so the fold can never ask the
    // matmul band, qmm_t, to lower one) but take their input's norm only on the one-row bucket:
    // the fast kernel re-loads the norm's gain per row, so past it the fold costs more L2 than
    // the dispatch it saves.
    //
    // The row programs take the whole band, not the one-row bucket alone: a bucket's row-wise
    // steps dispatch the same whether it holds one row or several, and the program that groups
    // them runs the row work the separate dispatches do — the `m == 1` fold already ships on
    // every host. Measured on an M5 Max (PR #437): the ~190 dispatches the one-row gate left
    // Gemma 4's 4-row verify bucket (RmsNorm x131, FusedAddRmsNorm x60, Add/ScalarWeightMul
    // x30) collapse into 60 programs, the drafting step -8% (10.7 -> 9.9 ms mean ITL), plain
    // 2- and 4-row serve steps +5.8%/+9.5%, and the buckets past the band byte-identical.
    let model = ModelFoldFacts {
        fold_projections,
        matvec_ends: m <= u64::from(scratchy_target_metal::tape::quantized::QMV_MATVEC_BAND_ROWS),
        matvec_norms: m == 1,
        row_programs: m <= u64::from(scratchy_target_metal::tape::quantized::QMV_MATVEC_BAND_ROWS),
        hidden_out: consts.spec_drafts().is_some(),
    };
    // Metal's barriers drain everything in flight: independent branches run between the same ones.
    // A fused command reads what its fold absorbed and writes its epilogues, so the folds the tape
    // order makes keep every absorbed step ahead of the step it folds into, and every epilogue
    // with it: they fold the same again.
    let waved;
    let l = if m <= METAL_WAVE_ORDER_ROWS {
        let tp = crate::tape_program::tape_program(l, stem, m);
        let folds =
            fold_tape(&tp.graph, &tp.tape, l, fusions, model).map_err(CanonicalRefusal::Fold)?;
        // What runs no command of its own: a step a fold computes inside another, and the expert
        // sort of a bake that gathers (its readers bind what it views).
        let mut free = vec![false; l.input.ops.len()];
        for &(a, _) in folds.absorbed_ops() {
            free[a] = true;
        }
        for (j, od) in l.input.ops.iter().enumerate() {
            if let scratchy_subtile::subtile_ir::SubOp::ExpertSort { k, .. } = od.op {
                free[j] |= od.m.len().saturating_mul(k.get())
                    < scratchy_target_metal::op_abi::METAL_SORTED_PAIRS;
            }
        }
        let (absorbed, epilogues) = (folds.absorbed_ops(), folds.epilogue_ops());
        waved = wave_order(l, metal_colour_rule, absorbed, epilogues, &free);
        &waved
    } else {
        l
    };
    let tp = crate::tape_program::tape_program(l, stem, m);
    let folds =
        fold_tape(&tp.graph, &tp.tape, l, fusions, model).map_err(CanonicalRefusal::Fold)?;
    let colouring = colour_tape(
        &tp.graph,
        &tp.tape,
        l.bindings(),
        &folds.fold_facts(),
        &METAL_COLOUR_FACTS,
    )
    .map_err(CanonicalRefusal::Colour)?;
    let steps = UnrolledSteps::read(l, &tp.unrolled).map_err(Steps)?;
    let colours = OpColours::project(l, &steps, &colouring).map_err(Steps)?;
    let records = Recording {
        l,
        graph: &tp.graph,
        steps: &steps,
        colours: &colours,
        folds: &folds,
        facts,
        hidden: HiddenSize(consts.hidden().get() as u32),
        bucket_m: m as u32,
        named: Default::default(),
        read: Default::default(),
    }
    .records()
    .map_err(Steps)?;
    let rolled = assemble(&tp.rolled, &records, MoeBits::Repacked).map_err(Steps)?;
    let unrolled = assemble(&tp.unrolled, &records, MoeBits::Repacked).map_err(Steps)?;
    // ⛔ THE LM_HEAD'S FLAGS ARE THE ROLLED WALK'S, whichever backbone layout is kept.
    let (rolled_flags, lm_head_barriers) = rolled.flags();
    let (unrolled_flags, _) = unrolled.flags();
    let barriers = decode_barriers(&unrolled, &unrolled_flags, m);
    let proof = |b: &Assembled, flags: &[Fence]| proves(b, flags, &unrolled, &unrolled_flags);

    // ⭐ THE ROLL IS KEPT ONLY IF IT IS PROVABLY THE SAME PROGRAM, AND THE CUT IS MOVED UNTIL IT
    // IS. A body drawn from layer 0 lowers layer 0's unfused norm for every layer (metal folds a
    // layer's residual add into the NEXT layer's norm), so leading iterations are peeled into the
    // prologue. ⛔ NOT AN ARCH LIST: the proof decides, per model, per bucket — and every failing
    // cut is reported.
    let mut why: Vec<String> = Vec::new();
    let candidate = |items: &[TapeItem]| {
        let b = assemble(items, &records, MoeBits::Raw).map_err(|e| e.to_string())?;
        let (flags, _) = b.flags();
        proof(&b, &flags).map(|()| (b, flags))
    };
    let (rolled_live, unrolled_live) = (rolled.play_live(), unrolled.play_live());
    let mut cut = match proof(&rolled, &rolled_flags) {
        Ok(()) => Some((
            RollOutcome::Rolled { peel: 0 },
            rolled.rows,
            rolled_flags,
            (rolled.sites, rolled.operands, rolled.weights),
            rolled_live,
        )),
        Err(e) => {
            why.push(format!("peel=0: {e}"));
            None
        }
    };
    // ⭐ EVERY LAYER BY ITS CLASS — kept when it proves and is shorter than the shared tape's own
    // roll. Consecutive layers of one class are the same program, so they loop: gemma-3's
    // six-layer `SSSSSG` cell becomes one sliding body plus one global, and a mixed-precision
    // model — whose IDENTICAL cells are too few for the whole-cell cut to find — still rolls every
    // run of layers that match.
    if let Some(items) = &tp.layer_rolled {
        match candidate(items) {
            Ok((b, flags)) if cut.as_ref().is_none_or(|c| b.rows.len() < c.1.len()) => {
                let live = b.play_live();
                let sites = (b.sites, b.operands, b.weights);
                cut = Some((RollOutcome::LayerClasses, b.rows, flags, sites, live));
            }
            Ok(_) => {}
            Err(e) => why.push(format!("layer-class: {e}")),
        }
    }
    // Whole cells, with leading iterations peeled — what gemma-4-31b needs: its arena is not
    // periodic at one layer, so the per-layer cut above does not prove there.
    if cut.is_none() {
        for peel in 1..4u32 {
            let Some(items) = roll_at(&tp.unrolled, &tp.rolled, peel) else {
                continue;
            };
            match candidate(&items) {
                Ok((b, flags)) => {
                    let live = b.play_live();
                    let sites = (b.sites, b.operands, b.weights);
                    cut = Some((RollOutcome::Rolled { peel }, b.rows, flags, sites, live));
                    break;
                }
                Err(e) => why.push(format!("peel={peel}: {e}")),
            }
        }
    }
    let from = unrolled.rows.len();
    let (
        roll,
        backbone,
        backbone_barriers,
        (backbone_sites, backbone_operands, backbone_weights),
        (backbone_live, lm_head_live),
    ) = cut.unwrap_or((
        RollOutcome::Unrolled,
        unrolled.rows,
        unrolled_flags,
        (unrolled.sites, unrolled.operands, unrolled.weights),
        unrolled_live,
    ));
    match roll {
        RollOutcome::Unrolled => eprintln!(
            "[m2-roll] {stem} m={m}: NO cut rolls — emitting the un-rolled tape. {}",
            why.join(" | ")
        ),
        roll => eprintln!(
            "[m2-roll] {stem} m={m}: rolled {roll:?} ({} rows from {from})",
            backbone.len()
        ),
    }
    let (colour_count, result) = (colours.count(), colours.result());
    let hidden = colours.hidden(l).map_err(Steps)?;
    eprintln!(
        "[m2-flip] {stem} m={m}: TAPE-SCHEDULED stream ACTIVE ({} instr, slots={} final={}, \
         {} barriers a decode step)",
        backbone.len(),
        colour_count.get(),
        result.index(),
        barriers,
    );
    // Intern the rows' sites first: the tie lookup below reads the manifest those interning
    // calls build (`SourceManifest::row` interns each family), and the first canonical lowered
    // for a model starts from an empty manifest.
    let backbone_sources: Vec<_> = backbone_sites
        .iter()
        .map(|s| sources.row(s, facts.embed_base))
        .collect();
    let lm_head_sources: Vec<_> = rolled
        .lm_sites
        .iter()
        .map(|s| sources.row(s, facts.embed_base))
        .collect();
    // One weight, one vote: the source families whose codes some reader reads as the device
    // stores them, never planes — the head (a drafter borrows it of its target, reading
    // as-stored; a tied head is the table's weight under another name) and the embedding tables
    // this band's gathers read row-whole. Resolved from the model's own facts — the head's
    // weight id, matched against the rows' recorded reads; the tables, against the gather rows'
    // sites — never from where a reader sits: every band and bucket resolves the same families
    // for the same weights, so every command's vote (`tape::lowering::codes_for`) reads one
    // weight one way. A head no read names is a head no row binds: the family and the id come
    // from the same recording, so a miss means this band votes no head family at all.
    let head = facts.head_weight.and_then(|head| {
        (backbone_weights.iter().chain(&rolled.lm_weights))
            .flat_map(|r| r.iter())
            .find(|(_, id)| *id == head.0)
            .and_then(|(slot, _)| sources.family(slot))
    });
    let mut as_stored_sources = head.into_iter().collect::<Vec<SourceIx>>();
    for (row, sources_of_row) in backbone.iter().zip(&backbone_sources) {
        if matches!(row, StepRow::Step(MetalStep::PackedEmbed(..), _)) {
            as_stored_sources.extend(
                sources_of_row
                    .iter()
                    .filter(|s| s.kind == WeightKind::Embedding)
                    .map(|s| s.ix),
            );
        }
    }
    Ok(MetalCanonical {
        steps: MetalStepTape {
            backbone,
            backbone_barriers,
            backbone_sources,
            backbone_live,
            lm_head: rolled.lm_rows,
            lm_head_barriers,
            lm_head_sources,
            lm_head_live,
            as_stored_sources,
        },
        operands: StepOperands {
            backbone: backbone_operands,
            lm_head: rolled.lm_operands,
            backbone_weights: backbone_weights.iter().map(|r| sources.reads(r)).collect(),
            lm_head_weights: rolled.lm_weights.iter().map(|r| sources.reads(r)).collect(),
        },
        colours: colour_count,
        result,
        hidden,
        arena: colours.arena().clone(),
        roll,
    })
}

/// One decode canonical, lowered under both routed bands. The bands change WHICH steps the
/// routed fold merges — and with them the colouring those steps were coloured under, so each
/// band carries its own whole lowering: the macro emits one bucket row per band and the pool
/// picks the row its device's class lowers under.
pub struct ClassedCanonical {
    /// The narrow band's lowering: what every chip but the wide-M5 class runs — by construction
    /// the pre-fold decision at every bucket (`rows_through: 1`; the band alone decides).
    pub narrow: MetalCanonical,
    /// The wide band's lowering, `None` when the bands fold the same step tape (no routing ops,
    /// or the fold refused at this bucket), so `narrow` serves every class.
    pub wide: Option<MetalCanonical>,
}

/// Lower one canonical under both of metal's routed bands ([`METAL_FUSIONS`] wide,
/// [`METAL_FUSIONS_NARROW`] narrow): the routed-experts fold is the one pattern whose band the
/// target chip decides — its per-threadgroup routing hides behind cores a Max-scale M5 has and a
/// 10-core one does not (PR #847's A/B and its base-M5 review). A model with no routing ops
/// cannot tell the bands apart, so it lowers once.
pub fn lower_canonical_classed(
    l: &LoweredDecode,
    facts: &MetalStepFacts<'_>,
    consts: &ModelFacts,
    at: CanonicalAt<'_>,
    sources: &mut SourceManifest,
) -> Result<ClassedCanonical, CanonicalRefusal> {
    let narrow = lower_canonical(l, facts, consts, at, sources, &METAL_FUSIONS_NARROW)?;
    let routed = l
        .input
        .ops
        .iter()
        .any(|od| matches!(od.op, scratchy_subtile::subtile_ir::SubOp::RouteTopK { .. }));
    if !routed {
        return Ok(ClassedCanonical { narrow, wide: None });
    }
    let wide = lower_canonical(l, facts, consts, at, sources, &METAL_FUSIONS)?;
    // The bands folding the same step tape (the fold refused at this bucket) need one lowering:
    // `narrow` serves every class.
    let wide = (wide.steps != narrow.steps).then_some(wide);
    Ok(ClassedCanonical { narrow, wide })
}
