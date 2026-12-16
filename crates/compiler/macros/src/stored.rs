// SPDX-License-Identifier: Apache-2.0
//! A quantized weight's generated storage: the struct `#[forward]` emits for each storage a
//! model's quantized weights (its linears, its embedding table) are held at, and the load of one
//! from its checkpoint tensors.
//!
//! Both are read off the [`Storage`] alone: a field per role it states (its codes, scale,
//! offset, stored activation scale), each taken at the checkpoint suffix and element the storage
//! states, through the one neutral take (`scratchy_layers::stored`). No format is named here.

use proc_macro2::{Ident, Literal, TokenStream};
use quote::{format_ident, quote};

use scratchy_tensors::bundle_roles::{BundleKind, BundleRole};
use scratchy_tensors::stored::Role as StoredRole;

use crate::quantization::{
    Act, ActScale, Axis, Blocked, Blocks, CodesElem, Extent, Number, PackedRow, ScaleElem, Storage,
};

/// Where a stored weight's tensors come from.
#[derive(Clone)]
pub enum StoredSource {
    /// The checkpoint.
    Checkpoint(Checkpoint),
    /// A tied head: the embedding field's tensors, which the head shares.
    Tied(Ident),
}

/// A stored weight's tensors in the checkpoint.
#[derive(Clone)]
pub struct Checkpoint {
    /// Its prefixes: one, or the parts a weights manifest packs it from, whose rows it holds in
    /// order.
    pub prefixes: Vec<String>,
    /// Its rows (`N`, a per-head stack's `H·N`, a table's vocab) and its inner dim `K` (a
    /// table's hidden).
    pub rows: u32,
    pub k: u32,
    /// Whether the arch's weights manifest declares the linear's own bias.
    pub bias: bool,
}

/// The load of a weight held at its storage.
#[derive(Clone)]
pub struct StoredLoad {
    pub storage: Storage,
    pub source: StoredSource,
}

/// The struct holding a weight at `storage`, with a linear's bias or without.
pub fn ident(storage: &Storage, bias: bool) -> Ident {
    let mut name =
        scratchy_forward_compiler_frontend::typed_emit::marker(&storage.name.replace('-', "_"));
    for (param, value) in &storage.params {
        name.push_str(&scratchy_forward_compiler_frontend::typed_emit::marker(
            param,
        ));
        name.push_str(&value.to_string());
    }
    if bias {
        name.push_str("Biased");
    }
    format_ident!("{name}")
}

/// A role of the storage: its field, its checkpoint suffix, its element, and the extent of the
/// blocks it holds one element of (`None` for the codes, one a weight element).
struct Role {
    field: Ident,
    role: StoredRole,
    suffix: String,
    elem: TokenStream,
    block: Option<[Extent; 2]>,
}

fn dtype(number: Number, what: &str, storage: &Storage) -> TokenStream {
    let Some(d) = number.dtype() else {
        panic!(
            "storage `{}`: its {what} element {number:?} is held as no dtype",
            storage.name
        );
    };
    let d = format_ident!("{d:?}");
    quote!(::scratchy_layers::stored::Stated::<::scratchy_layers::stored::dtype::#d>::RULE)
}

/// The model's scale dtype, as its target's rules take a scale stated in a float.
fn scale_rule() -> TokenStream {
    quote!(<__stored::Scale as ::core::default::Default>::default())
}

/// The model's activation dtype, as its target's rules take a weight held at it.
fn act_rule() -> TokenStream {
    quote!(<__stored::Act as ::core::default::Default>::default())
}

/// A norm's gain, at the model's scale dtype, as its target's rules take it.
fn gain_rule() -> TokenStream {
    quote!(<__stored::Gain as ::core::default::Default>::default())
}

/// A norm's load: its tensors, each of `len` elements, taken at their names and the rules its
/// form states, and its `eps`.
#[derive(Clone)]
pub struct NormLoad {
    pub form: NormForm,
    /// The tensor its gain is (layer 0's, for a layered norm).
    pub gain: String,
    /// Its extent, the weights manifest's.
    pub len: u32,
    pub eps: f32,
}

/// What a norm scales by.
#[derive(Clone)]
pub enum NormForm {
    /// An RMSNorm: its gain, at the model's scale dtype ([`gain_rule`]).
    Rms,
    /// A LayerNorm: its gain and its `bias` tensor, at the activation dtype ([`act_rule`]).
    Layer { bias: String },
}

/// A bare tensor's load: one tensor at `name` (layer 0's, for a layered one), of `numel`
/// elements, at the activation rule: a parameter its op reads at the model's dtype (attention
/// sinks, a DFlash2 drafter's base kernels and codebooks), each element in order, whatever extents
/// its checkpoint gives it (a drafter's `[8192]` base kernel is stored `[2, 2, 2048]`).
#[derive(Clone)]
pub struct TensorLoad {
    pub name: String,
    pub numel: u64,
}

/// The `anyhow::Result` of a bare tensor's load, at its `names`.
pub fn tensor_load_expr(load: &TensorLoad, names: Names) -> TokenStream {
    let name = name_tokens(names(&load.name));
    let numel = Literal::u64_unsuffixed(load.numel);
    let rule = act_rule();
    quote!(::scratchy_layers::stored::take_elements(gw, #name, #rule, #numel,))
}

/// The `anyhow::Result` of a norm's load, its tensors at their `names`.
pub fn norm_load_expr(load: &NormLoad, names: Names) -> TokenStream {
    let (len, eps) = (Literal::usize_unsuffixed(load.len as usize), load.eps);
    let take = |name: &str, rule: TokenStream| {
        let name = name_tokens(names(name));
        quote!(::scratchy_layers::stored::take_shaped(gw, #name, #rule, [#len],)?)
    };
    match &load.form {
        NormForm::Rms => {
            let gain = take(&load.gain, gain_rule());
            quote!(::anyhow::Ok(crate::__gpu::layers::RmsNorm::new(#gain, #eps)))
        }
        NormForm::Layer { bias } => {
            let (gain, bias) = (take(&load.gain, act_rule()), take(bias, act_rule()));
            quote!(::anyhow::Ok(crate::__gpu::layers::LayerNorm::new(#gain, #bias, #eps)))
        }
    }
}

fn blocked(b: &Blocked, field: &str, role: StoredRole, storage: &Storage) -> Role {
    let elem = match b.elem {
        ScaleElem::Stated(n) => dtype(n, field, storage),
        ScaleElem::Checkpoint => scale_rule(),
    };
    Role {
        field: format_ident!("{field}"),
        role,
        suffix: b.suffix.clone(),
        elem,
        block: Some(b.block),
    }
}

/// The roles `storage` states, a linear's bias with them when it has one.
fn roles(storage: &Storage, bias: bool) -> Vec<Role> {
    let mut roles = vec![Role {
        field: format_ident!("codes"),
        role: StoredRole::Codes,
        suffix: storage.codes.suffix.clone(),
        elem: match storage.codes.elem {
            CodesElem::Stated { word, .. } => dtype(word, "codes word", storage),
            CodesElem::Act => act_rule(),
        },
        block: None,
    }];
    if let Blocks::Stored(b) = &storage.scale {
        roles.push(blocked(b, "scale", StoredRole::Scale, storage));
    }
    if let Blocks::Stored(b) = &storage.offset {
        roles.push(blocked(b, "offset", StoredRole::Offset, storage));
    }
    if let Act::Quantized {
        scale: ActScale::Stored(suffix),
        block,
        ..
    } = &storage.act
    {
        roles.push(Role {
            field: format_ident!("act_scale"),
            role: StoredRole::ActScale,
            suffix: suffix.clone(),
            elem: scale_rule(),
            block: Some(*block),
        });
    }
    if bias {
        roles.push(Role {
            field: format_ident!("bias"),
            role: StoredRole::Bias,
            suffix: "bias".to_string(),
            elem: act_rule(),
            block: None,
        });
    }
    roles
}

/// The struct `name` holding `roles`, a `GpuTensor` each.
fn stored_struct(name: &Ident, roles: &[Role]) -> TokenStream {
    let fields = roles.iter().map(|r| &r.field);
    quote! {
        #[derive(Clone, Copy)]
        pub struct #name {
            #(pub #fields: ::scratchy_tensors::GpuTensor<crate::__gpu::weights::Home>,)*
        }
    }
}

/// A tensor a stored field holds, as a target binds it: the path of its field under the field's
/// value, and whether it is packed codes (codes several to a word).
pub struct HeldTensor {
    pub path: TokenStream,
    pub packed: bool,
}

/// The tensor at `role` of a weight at `storage` (with its own bias or without), under `under`.
fn weight_tensor(
    storage: &Storage,
    bias: bool,
    role: StoredRole,
    under: TokenStream,
) -> Option<HeldTensor> {
    let r = roles(storage, bias).into_iter().find(|r| r.role == role)?;
    let (elem, word) = storage.packing();
    let field = r.field;
    Some(HeldTensor {
        path: quote!(#under.#field),
        packed: role == StoredRole::Codes && elem != word,
    })
}

/// The inputs a row of `words` codes at `storage` holds (`words` a `usize` expression).
fn code_inputs(storage: &Storage, words: TokenStream) -> TokenStream {
    match storage.packing() {
        (elem, word) if elem == word => words,
        (elem, word) => {
            let (elem, word) = (Literal::u32_unsuffixed(elem), Literal::u32_unsuffixed(word));
            quote!(#words * #word / #elem)
        }
    }
}

/// The struct of a weight at `storage`: a `GpuTensor` per role, its declared
/// extents `[K, N]` read off its codes, and, for codes packed into words in groups along a row
/// ([`Storage::packed_width`]), the codes a quantized handle states.
pub fn struct_def(storage: &Storage, bias: bool) -> TokenStream {
    let name = ident(storage, bias);
    let stored = stored_struct(&name, &roles(storage, bias));
    let inputs = code_inputs(storage, quote!(self.codes.dim(1)));
    let codes = storage.packed_width().map(|width| {
        let (bits, group) = (
            format_ident!("B{}", width.code_bits),
            format_ident!("G{}", width.group),
        );
        quote! {
            impl ::scratchy_tensors::typed::PackedCodes for #name {
                type Bits = ::scratchy_tensors::typed::#bits;
                type Group = ::scratchy_tensors::typed::#group;
            }
        }
    });
    quote! {
        #stored

        /// A weight's declared shape is `[in, out]` (a table's `[hidden, vocab]`): its codes'
        /// rows are its outputs.
        impl ::scratchy_tensors::typed::Extents<2> for #name {
            fn extents(&self) -> [usize; 2] {
                [#inputs, self.codes.dim(0)]
            }
        }

        #codes
    }
}

/// `extent` over `axis` of `of` elements: the count of blocks it tiles the axis into.
fn blocks(extent: Extent, axis: Axis, of: u32, storage: &Storage, role: &str) -> u32 {
    match extent {
        Extent::Whole(a) if a == axis => 1,
        Extent::Count(c) if c > 0 && of.is_multiple_of(c) => of / c,
        _ => panic!(
            "storage `{}`: its {role} block {extent:?} does not tile the {axis:?} axis of {of}",
            storage.name
        ),
    }
}

/// The words a row of `k` codes at `storage` fills.
fn code_words(storage: &Storage, k: u32) -> u32 {
    let (elem, word) = storage.packing();
    if !(k * elem).is_multiple_of(word) {
        panic!(
            "storage `{}`: {k} inputs of {elem}-bit codes fill no whole {word}-bit word",
            storage.name
        );
    }
    k * elem / word
}

/// Element count of `role` for a weight of `load.rows` rows over `load.k` inputs.
fn numel(role: &Role, storage: &Storage, load: &Checkpoint) -> u32 {
    let name = role.field.to_string();
    match (role.block, name.as_str()) {
        (None, "codes") => load.rows * code_words(storage, load.k),
        (None, _) => load.rows,
        (Some([Extent::Whole(Axis::M), k]), "act_scale") => {
            blocks(k, Axis::K, load.k, storage, &name)
        }
        (Some([m, _]), "act_scale") => panic!(
            "storage `{}`: its stored activation scale is per block {m:?} of the activation's \
             rows, which no checkpoint holds",
            storage.name
        ),
        (Some([n, k]), _) => {
            blocks(n, Axis::N, load.rows, storage, &name)
                * blocks(k, Axis::K, load.k, storage, &name)
        }
    }
}

/// Element count of each row of `role`, for a weight of `k` inputs whose rows are held apart (a
/// linear packed from several parts' rows, an expert's rows in its bank): a role blocked along a
/// row only.
fn row_width(role: &Role, storage: &Storage, k: u32) -> u32 {
    let name = role.field.to_string();
    match role.block {
        None => code_words(storage, k),
        Some([Extent::Count(1), block]) => blocks(block, Axis::K, k, storage, &name),
        Some(block) => panic!(
            "storage `{}`: its {name} block {block:?} spans rows, so a weight whose rows are held \
             apart (packed from several parts', an expert's in its bank) holds no {name} of its \
             own",
            storage.name
        ),
    }
}

/// Each checkpoint name of the tensor whose layer-0 name is the argument, one per layer of the
/// field a load runs over (one, a field of no layers).
pub type Names<'a> = &'a dyn Fn(&str) -> Vec<String>;

/// The `&'static str` expression of a tensor's name, its `names` one per layer, at the load's
/// `layer`: its literal, or a static table of every layer's literal, indexed.
fn name_tokens(names: Vec<String>) -> TokenStream {
    match &names[..] {
        [one] => quote!(#one),
        _ => {
            let n = Literal::usize_unsuffixed(names.len());
            quote!({
                static __NAMES: [&str; #n] = [#(#names),*];
                __NAMES[layer as usize]
            })
        }
    }
}

/// The `[&'static str; E]` expression of `E` tensors' names, each's `per_tensor` one per layer,
/// at the load's `layer`: their literals, or a static table of every layer's, indexed.
fn names_tokens(per_tensor: Vec<Vec<String>>) -> TokenStream {
    let layers = per_tensor.first().map_or(0, Vec::len);
    let per_layer: Vec<Vec<&String>> = (0..layers)
        .map(|l| per_tensor.iter().map(|names| &names[l]).collect())
        .collect();
    match &per_layer[..] {
        [one] => quote!([#(#one),*]),
        _ => {
            let (n, e) = (
                Literal::usize_unsuffixed(per_layer.len()),
                Literal::usize_unsuffixed(per_tensor.len()),
            );
            let rows = per_layer.iter().map(|names| quote!([#(#names),*]));
            quote!({
                static __NAMES: [[&str; #e]; #n] = [#(#rows),*];
                __NAMES[layer as usize]
            })
        }
    }
}

/// The expression loading a linear at `load`, evaluating to `anyhow::Result<__stored::_>`, its
/// tensors at `names`.
pub fn load_expr(load: &StoredLoad, names: Names) -> TokenStream {
    let storage = &load.storage;
    let checkpoint = match &load.source {
        StoredSource::Checkpoint(c) => c,
        // The head reads its table's own tensors, role for role: a field of the same storage.
        StoredSource::Tied(embed) => {
            let name = ident(storage, false);
            let fields = roles(storage, false).into_iter().map(|r| {
                let f = r.field;
                quote!(#f: #embed.#f)
            });
            return quote!(::anyhow::Ok(__stored::#name { #(#fields,)* }));
        }
    };
    let name = ident(storage, checkpoint.bias);
    let parts = &checkpoint.prefixes[..];
    let fields = roles(storage, checkpoint.bias)
        .iter()
        .map(|r| {
            let (f, elem) = (&r.field, &r.elem);
            let suffix = &r.suffix;
            match parts {
                [p] => {
                    let n = Literal::usize_unsuffixed(numel(r, storage, checkpoint) as usize);
                    let name = name_tokens(names(&format!("{p}.{suffix}")));
                    quote! {
                        #f: ::scratchy_layers::stored::take(gw, #name, #elem, #n)?
                    }
                }
                _ => {
                    // Each part's rows, in order: of its row width (a matrix role's), or of one
                    // element (its bias).
                    let row = match r.field == "bias" {
                        true => Vec::new(),
                        false => {
                            let w = row_width(r, storage, checkpoint.k) as usize;
                            vec![Literal::usize_unsuffixed(w)]
                        }
                    };
                    let rows = Literal::usize_unsuffixed(checkpoint.rows as usize);
                    let names = parts
                        .iter()
                        .map(|p| name_tokens(names(&format!("{p}.{suffix}"))));
                    quote! {
                        #f: ::scratchy_layers::stored::take_rows(
                            gw, [#(#names),*], #elem, #rows, [#(#row),*],
                        )?
                    }
                }
            }
        })
        .collect::<Vec<_>>();
    quote!(::anyhow::Ok(__stored::#name { #(#fields,)* }))
}

/// What a stored field family is held as.
#[derive(Clone, Debug, PartialEq)]
pub enum Held {
    /// A weight at its storage, with its own bias or without.
    Weight { storage: Storage, bias: bool },
    /// A bundle, each of its roles as held.
    Bundle(BundleHeld),
}

/// How a bundle holds one of its roles.
#[derive(Clone, Debug, PartialEq)]
pub enum RoleHeld {
    /// An expert projection: every expert's, stacked, a bank at the storage.
    Bank(Storage),
    /// A weight its op reads dense: a dense storage's as it is, any other's dequantized at load.
    Dense(Storage),
    /// A tensor, as the checkpoint stores it.
    Tensor,
    /// A depthwise conv, as the checkpoint stores it (its unit axis where the checkpoint puts
    /// it), read `[channels, taps]`.
    Conv,
}

impl RoleHeld {
    /// The storage it is held at; `None` for a tensor.
    fn storage(&self) -> Option<&Storage> {
        match self {
            Self::Bank(s) | Self::Dense(s) => Some(s),
            Self::Tensor | Self::Conv => None,
        }
    }
}

/// A bundle of `kind`, each of its roles (in the kind's order) as held.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleHeld {
    pub kind: BundleKind,
    pub roles: Vec<(BundleRole, RoleHeld)>,
}

impl BundleHeld {
    /// Its struct: the kind's, at its roles' one storage, or at each role's where they differ.
    fn ident(&self) -> Ident {
        let stored: Vec<(BundleRole, &Storage)> = (self.roles.iter())
            .filter_map(|(role, held)| Some((*role, held.storage()?)))
            .collect();
        let kind = self.kind;
        match &stored[..] {
            [] => format_ident!("{kind:?}"),
            [(_, first), rest @ ..] if rest.iter().all(|(_, s)| s == first) => {
                format_ident!("{}{kind:?}", ident(first, false))
            }
            _ => {
                let roles = stored.iter().map(|(role, storage)| {
                    let role = scratchy_forward_compiler_frontend::typed_emit::marker(role.name());
                    format!("{role}{}", ident(storage, false))
                });
                format_ident!("{kind:?}{}", roles.collect::<String>())
            }
        }
    }

    /// Its banks' storages, each once.
    fn bank_storages(&self) -> Vec<&Storage> {
        let mut storages: Vec<&Storage> = Vec::new();
        for (_, held) in &self.roles {
            if let RoleHeld::Bank(s) = held
                && !storages.contains(&s)
            {
                storages.push(s);
            }
        }
        storages
    }
}

impl Held {
    /// The struct holding it.
    pub fn ident(&self) -> Ident {
        match self {
            Self::Weight { storage, bias } => ident(storage, *bias),
            Self::Bundle(bundle) => bundle.ident(),
        }
    }

    /// Its struct's items, and those of the structs it holds, each by its struct's name.
    fn defs(&self) -> Vec<(String, TokenStream)> {
        match self {
            Self::Weight { storage, bias } => {
                vec![(self.ident().to_string(), struct_def(storage, *bias))]
            }
            Self::Bundle(bundle) => (bundle.bank_storages().into_iter())
                .map(|s| (bank_ident(s).to_string(), bank_def(s)))
                .chain([(self.ident().to_string(), bundle_def(bundle))])
                .collect(),
        }
    }

    /// The tensor at stored role `role` of its bundle role `of` (`None`: a weight's own), under
    /// `under` (an expression of its struct); `None` when it holds no such tensor. A role it
    /// holds dense or as a tensor is that tensor alone, its codes.
    pub fn tensor(
        &self,
        of: Option<BundleRole>,
        role: StoredRole,
        under: TokenStream,
    ) -> Option<HeldTensor> {
        match (self, of) {
            (Self::Weight { storage, bias }, None) => weight_tensor(storage, *bias, role, under),
            (Self::Bundle(bundle), Some(of)) => {
                let (_, held) = bundle.roles.iter().find(|(r, _)| *r == of)?;
                let f = format_ident!("{}", of.name());
                match held {
                    RoleHeld::Bank(s) => weight_tensor(s, false, role, quote!(#under.#f)),
                    RoleHeld::Dense(_) | RoleHeld::Tensor | RoleHeld::Conv => {
                        (role == StoredRole::Codes).then(|| HeldTensor {
                            path: quote!(#under.#f),
                            packed: false,
                        })
                    }
                }
            }
            (Self::Weight { .. }, Some(_)) | (Self::Bundle(_), None) => None,
        }
    }

    /// Its storages' names.
    pub fn storage(&self) -> String {
        match self {
            Self::Weight { storage, .. } => storage.name.clone(),
            Self::Bundle(bundle) => {
                let names = (bundle.roles.iter()).filter_map(|(_, h)| Some(&h.storage()?.name));
                names.cloned().collect::<Vec<_>>().join(", ")
            }
        }
    }
}

/// The struct of one projection's experts at `storage` (its bank).
fn bank_ident(storage: &Storage) -> Ident {
    format_ident!("{}Bank", ident(storage, false))
}

/// A bank at `storage`: a `GpuTensor` per role, every expert's `[E, N, K']`,
/// and its experts' extents `[E, K, N]` read off its codes.
fn bank_def(storage: &Storage) -> TokenStream {
    let name = bank_ident(storage);
    let stored = stored_struct(&name, &roles(storage, false));
    let inputs = code_inputs(storage, quote!(self.codes.dim(2)));
    quote! {
        #stored

        impl #name {
            /// Its experts' extents `[E, K, N]`: its codes are `[E, N, K']`.
            pub fn extents(&self) -> ::std::vec::Vec<usize> {
                ::std::vec![
                    self.codes.dim(0),
                    #inputs,
                    self.codes.dim(1),
                ]
            }
        }
    }
}

/// A bundle's struct: a field per role as it holds it, and its `RoleExtents`
/// in each role's declared orientation (a bank's experts' `[E, K, N]`, a dense weight's
/// `[in, out]`, a tensor's own).
fn bundle_def(bundle: &BundleHeld) -> TokenStream {
    let name = bundle.ident();
    let role = quote!(::scratchy_tensors::bundle_roles::BundleRole);
    let field = |r: &BundleRole| format_ident!("{}", r.name());
    let fields = bundle.roles.iter().map(|(r, held)| {
        let f = field(r);
        match held {
            RoleHeld::Bank(s) => {
                let bank = bank_ident(s);
                quote!(pub #f: #bank)
            }
            RoleHeld::Dense(_) | RoleHeld::Tensor | RoleHeld::Conv => {
                quote!(pub #f: ::scratchy_tensors::GpuTensor<crate::__gpu::weights::Home>)
            }
        }
    });
    let extents = bundle.roles.iter().map(|(r, held)| {
        let (f, v) = (field(r), format_ident!("{r:?}"));
        let of = match held {
            RoleHeld::Bank(_) => quote!(self.#f.extents()),
            RoleHeld::Dense(_) => quote!(::std::vec![self.#f.dim(1), self.#f.dim(0)]),
            RoleHeld::Tensor => quote!(self.#f.shape().iter().map(|&d| d as usize).collect()),
            RoleHeld::Conv => quote!(::std::vec![self.#f.dim(0), self.#f.numel() / self.#f.dim(0)]),
        };
        quote!(#role::#v => Some(#of),)
    });
    quote! {
        #[derive(Clone, Copy)]
        pub struct #name {
            #(#fields,)*
        }

        impl ::scratchy_tensors::typed::RoleExtents for #name {
            fn role_extents(&self, role: #role) -> Option<::std::vec::Vec<usize>> {
                match role {
                    #(#extents)*
                    _ => None,
                }
            }
        }
    }
}

/// Where a checkpoint holds an expert bank.
#[derive(Clone, Debug)]
pub enum BankLayout {
    /// Each of its roles one tensor, every expert's stacked: `{stem}.<leaf>.<suffix>`.
    Stacked,
    /// Each expert's own: `{stem}.{e}.<leaf>.<suffix>`.
    PerExpert,
    /// A dense checkpoint's: each tensor `{stem}.<leaf>` `[E, P·N, K]` holding its `P` banks'
    /// rows, per expert, in order.
    Fused(&'static [(&'static str, &'static [BundleRole])]),
}

/// One expert bank of a bundle: its projection and storage, where its checkpoint holds it (under
/// `stem`, at `leaf`), and its experts' `[E, N, K]`.
#[derive(Clone, Debug)]
pub struct Bank {
    pub role: BundleRole,
    pub storage: Storage,
    pub layout: BankLayout,
    pub stem: String,
    pub leaf: &'static str,
    pub experts: u32,
    pub rows: u32,
    pub k: u32,
}

/// The load of one role of a bundle.
#[derive(Clone, Debug)]
pub enum RoleLoad {
    /// An expert projection's bank.
    Bank(Bank),
    /// A weight its op reads dense, `[rows, k]`, its tensors at `path` and its storage's suffixes.
    Dense {
        role: BundleRole,
        path: String,
        storage: Storage,
        rows: u32,
        k: u32,
    },
    /// A tensor at `path`, of extents `shape`, read as `read` states.
    Tensor {
        role: BundleRole,
        path: String,
        shape: Vec<u32>,
        read: scratchy_tensors::bundle_roles::TensorRead,
    },
    /// A depthwise conv at `path`, of `[channels, taps]` and a unit axis, as stored.
    Conv {
        role: BundleRole,
        path: String,
        shape: [u32; 2],
    },
}

impl RoleLoad {
    /// The role it loads, and how the bundle holds it.
    fn held(&self) -> (BundleRole, RoleHeld) {
        match self {
            Self::Bank(b) => (b.role, RoleHeld::Bank(b.storage.clone())),
            Self::Dense { role, storage, .. } => (*role, RoleHeld::Dense(storage.clone())),
            Self::Tensor { role, .. } => (*role, RoleHeld::Tensor),
            Self::Conv { role, .. } => (*role, RoleHeld::Conv),
        }
    }
}

/// The load of a bundle of `kind`: each of its roles', in the kind's order, into its field
/// family's type (`__stored::<family>`: its struct, or the enum over its layers' structs).
#[derive(Clone, Debug)]
pub struct BundleLoad {
    pub kind: BundleKind,
    pub roles: Vec<RoleLoad>,
    pub family: Ident,
}

impl BundleLoad {
    /// What its field family is held as.
    pub fn held(&self) -> Held {
        Held::Bundle(BundleHeld {
            kind: self.kind,
            roles: self.roles.iter().map(RoleLoad::held).collect(),
        })
    }

    /// Its banks.
    fn banks(&self) -> impl Iterator<Item = &Bank> {
        self.roles.iter().filter_map(|r| match r {
            RoleLoad::Bank(b) => Some(b),
            _ => None,
        })
    }

    /// The rows of its weights a checkpoint names whole that it reads packed
    /// ([`Storage::packed_width`]): each role it dequantizes at load, and each bank the checkpoint
    /// holds pre-stacked (a bank held per expert is named per expert).
    pub fn packed_rows(&self) -> Vec<PackedRow> {
        (self.roles.iter())
            .filter_map(|r| {
                let (stem, storage) = match r {
                    RoleLoad::Dense { path, storage, .. } => (path.clone(), storage),
                    RoleLoad::Bank(b) if matches!(b.layout, BankLayout::Stacked) => {
                        (format!("{}.{}", b.stem, b.leaf), &b.storage)
                    }
                    _ => return None,
                };
                let width = storage.packed_width()?;
                Some(PackedRow { stem, width })
            })
            .collect()
    }
}

/// `number`, as the expression of its `scratchy_tensors::stored::Number`.
fn number_tokens(number: Number) -> TokenStream {
    let n = quote!(::scratchy_tensors::stored::Number);
    match number {
        Number::Float { signed, exp, man } => {
            quote!(#n::Float { signed: #signed, exp: #exp, man: #man })
        }
        Number::Uint(w) => quote!(#n::Uint(#w)),
        Number::Int(w) => quote!(#n::Int(#w)),
    }
}

/// `number`, held as the dtype a tensor of it is, as a `scratchy_layers::stored::Numbered`.
fn numbered_tokens(number: Number, what: &str, storage: &Storage) -> TokenStream {
    let Some(d) = number.dtype() else {
        panic!(
            "storage `{}`: its {what} element {number:?} is held as no dtype",
            storage.name
        );
    };
    let (number, d) = (number_tokens(number), format_ident!("{d:?}"));
    quote!(::scratchy_layers::stored::Numbered::<::scratchy_layers::stored::dtype::#d>::of(#number))
}

/// A scale's or offset's tensor as `take_dequant` reads it, of the weight whose tensors sit under
/// `path`.
fn blocks_tokens(
    b: &Blocked,
    what: &str,
    storage: &Storage,
    path: &str,
    names: Names,
) -> TokenStream {
    let elem = match b.elem {
        ScaleElem::Stated(n) => numbered_tokens(n, what, storage),
        ScaleElem::Checkpoint => scale_rule(),
    };
    let side = |extent: Extent, axis: Axis| match extent {
        Extent::Count(c) => {
            let c = Literal::usize_unsuffixed(c as usize);
            quote!(Some(#c))
        }
        Extent::Whole(a) if a == axis => quote!(None),
        Extent::Whole(a) => panic!(
            "storage `{}`: its {what} block spans the {a:?} axis where a weight has {axis:?}",
            storage.name
        ),
    };
    let (rows, cols) = (side(b.block[0], Axis::N), side(b.block[1], Axis::K));
    let name = name_tokens(names(&format!("{path}.{}", b.suffix)));
    quote!(::scratchy_layers::stored::Blocks { name: #name, elem: #elem, block: [#rows, #cols] })
}

/// The expression taking a weight `[rows, k]` at `storage` whose tensors sit under `path` (its
/// layer-0 name), as the dense weight its op reads.
fn dense_expr(storage: &Storage, path: &str, names: Names, [rows, k]: [u32; 2]) -> TokenStream {
    let (rows, k) = (
        Literal::usize_unsuffixed(rows as usize),
        Literal::usize_unsuffixed(k as usize),
    );
    let (elem, word) = match storage.codes.elem {
        CodesElem::Act => {
            let name = name_tokens(names(&format!("{path}.{}", storage.codes.suffix)));
            let act = act_rule();
            return quote! {
                ::scratchy_layers::stored::take_shaped(gw, #name, #act, [#rows, #k],)?
            };
        }
        CodesElem::Stated { elem, word } => (elem, word),
    };
    let Blocks::Stored(scale) = &storage.scale else {
        panic!(
            "storage `{}`: its codes are scaled by nothing, so no dense weight is read off them",
            storage.name
        );
    };
    let name = name_tokens(names(&format!("{path}.{}", storage.codes.suffix)));
    let (code, word) = (
        number_tokens(elem),
        numbered_tokens(word, "codes word", storage),
    );
    let scale = blocks_tokens(scale, "scale", storage, path, names);
    let offset = match &storage.offset {
        Blocks::Stored(o) => {
            let o = blocks_tokens(o, "offset", storage, path, names);
            quote!(Some(#o))
        }
        Blocks::Absent => quote!(
            ::core::option::Option::<::scratchy_layers::stored::Blocks<__stored::Scale>>::None
        ),
    };
    let act = act_rule();
    quote! {
        ::scratchy_layers::stored::take_dequant(
            gw,
            ::scratchy_layers::stored::Codes { name: #name, code: #code, word: #word },
            #scale, #offset, #act, [#rows, #k],
        )?
    }
}

/// The expression loading the bundle `load`, evaluating to `anyhow::Result<__stored::_>`, its
/// tensors at `names`.
pub fn bundle_load_expr(load: &BundleLoad, names: Names) -> TokenStream {
    let name = load.held().ident();
    let lit = |n: u32| Literal::usize_unsuffixed(n as usize);
    let lets = fused_lets(load, names);
    let fields = load.roles.iter().map(|r| match r {
        RoleLoad::Bank(b) => {
            let (field, bank) = (format_ident!("{}", b.role.name()), bank_ident(&b.storage));
            if let BankLayout::Fused(_) = b.layout {
                let var = format_ident!("__{}", b.role.name());
                return quote!(#field: __stored::#bank { codes: #var });
            }
            let tensors = roles(&b.storage, false).into_iter().map(|r| {
                let (f, elem) = (&r.field, &r.elem);
                let leaf = format!("{}.{}", b.leaf, r.suffix);
                let (experts, rows, w) = (
                    lit(b.experts),
                    lit(b.rows),
                    lit(row_width(&r, &b.storage, b.k)),
                );
                match b.layout {
                    BankLayout::PerExpert => {
                        let each = (0..b.experts)
                            .map(|e| names(&format!("{}.{e}.{leaf}", b.stem)))
                            .collect();
                        let each = names_tokens(each);
                        quote! {
                            #f: ::scratchy_layers::stored::take_experts(
                                gw, #each, #elem, [#rows, #w],
                            )?
                        }
                    }
                    _ => {
                        let name = name_tokens(names(&format!("{}.{leaf}", b.stem)));
                        quote! {
                            #f: ::scratchy_layers::stored::take_shaped(
                                gw, #name, #elem, [#experts, #rows, #w],
                            )?
                        }
                    }
                }
            });
            quote!(#field: __stored::#bank { #(#tensors,)* })
        }
        RoleLoad::Dense {
            role,
            path: at,
            storage,
            rows,
            k,
        } => {
            let field = format_ident!("{}", role.name());
            let expr = dense_expr(storage, at, names, [*rows, *k]);
            quote!(#field: #expr)
        }
        RoleLoad::Tensor {
            role,
            path: at,
            shape,
            read,
        } => {
            use scratchy_tensors::bundle_roles::TensorRead;
            let field = format_ident!("{}", role.name());
            let (name, shape) = (name_tokens(names(at)), shape.iter().map(|&d| lit(d)));
            let elem = match read {
                TensorRead::AsStored => quote!(::scratchy_layers::stored::AsStored),
                TensorRead::Act => act_rule(),
                TensorRead::F32 => quote!(::scratchy_layers::stored::To::<
                    ::scratchy_layers::stored::dtype::F32,
                >::default()),
            };
            quote! {
                #field: ::scratchy_layers::stored::take_shaped(gw, #name, #elem, [#(#shape),*],)?
            }
        }
        RoleLoad::Conv {
            role,
            path: at,
            shape,
        } => {
            let field = format_ident!("{}", role.name());
            let (name, shape) = (name_tokens(names(at)), shape.map(lit));
            quote! {
                #field: ::scratchy_layers::stored::take_squeezed(
                    gw,
                    #name,
                    ::scratchy_layers::stored::AsStored,
                    [#(#shape),*],
                )?
            }
        }
    });
    let family = &load.family;
    quote!({
        #(#lets)*
        ::anyhow::Ok(__stored::#family::from(__stored::#name { #(#fields,)* }))
    })
}

/// The takes of a dense checkpoint's fused tensors, each binding its banks' codes (`__<role>`):
/// one per tensor its banks' layout names, every fused bank in exactly one.
fn fused_lets(load: &BundleLoad, names: Names) -> Vec<TokenStream> {
    let fused: Vec<&Bank> = (load.banks())
        .filter(|b| matches!(b.layout, BankLayout::Fused(_)))
        .collect();
    let Some(BankLayout::Fused(tensors)) = fused.first().map(|b| &b.layout) else {
        return Vec::new();
    };
    let bank_of = |role: BundleRole| {
        (fused.iter()).find(|b| b.role == role).unwrap_or_else(|| {
            panic!("a fused tensor holds the {role:?} bank, which the bundle has none of")
        })
    };
    if let Some(b) =
        (fused.iter()).find(|b| tensors.iter().filter(|(_, p)| p.contains(&b.role)).count() != 1)
    {
        panic!("the {:?} bank is in no one fused tensor", b.role);
    }
    (tensors.iter())
        .map(|(leaf, parts)| {
            let first = bank_of(parts[0]);
            if let Some(other) = (parts.iter().map(|r| bank_of(*r))).find(|b| {
                (b.experts, b.rows, b.k, &b.storage, &b.stem)
                    != (
                        first.experts,
                        first.rows,
                        first.k,
                        &first.storage,
                        &first.stem,
                    )
            }) {
                panic!(
                    "the fused `{leaf}` holds the {:?} and {:?} banks, which differ in their \
                     experts' extents, storage or stem",
                    first.role, other.role
                );
            }
            // A dense checkpoint fuses its banks' codes, which are all a dense bank holds.
            let [codes] = &roles(&first.storage, false)[..] else {
                panic!(
                    "storage `{}`: a checkpoint fusing its experts' projections holds their codes \
                     alone",
                    first.storage.name
                );
            };
            let vars = parts.iter().map(|r| format_ident!("__{}", r.name()));
            let elem = &codes.elem;
            let extents = [
                first.experts,
                first.rows,
                row_width(codes, &first.storage, first.k),
            ]
            .map(|n| Literal::usize_unsuffixed(n as usize));
            let name = name_tokens(names(&format!("{}.{leaf}", first.stem)));
            match parts {
                // A lone bank is the tensor, whole.
                [_] => quote! {
                    let #(#vars),* = ::scratchy_layers::stored::take_shaped(
                        gw, #name, #elem, [#(#extents),*],
                    )?;
                },
                _ => quote! {
                    let [#(#vars),*] = ::scratchy_layers::stored::take_parts(
                        gw, #name, #elem, [#(#extents),*],
                    )?;
                },
            }
        })
        .collect()
}

/// The `__stored` module: each storage's struct, once, and each stored field family's type — its
/// one struct, or, for a bundle family whose layers are held apart (an OptiQ map's per-layer
/// expert widths), the enum over its layers' structs. Either is built `from` a layer's struct.
pub fn module(
    families: &[(Ident, Vec<Held>)],
    scale: scratchy_ir::model_facts::ScaleDtype,
    act: scratchy_ir::model_facts::ActDtype,
) -> TokenStream {
    use scratchy_ir::model_facts::{ActDtype, ScaleDtype};
    let scale = match scale {
        ScaleDtype::F16 => quote!(F16),
        ScaleDtype::Bf16 => quote!(BF16),
    };
    let act = match act {
        ActDtype::F16 => quote!(F16),
        ActDtype::Bf16 => quote!(BF16),
    };
    let structs: std::collections::BTreeMap<String, TokenStream> = (families.iter())
        .flat_map(|(_, helds)| helds.iter().flat_map(Held::defs))
        .collect();
    let structs = structs.values();
    let families = families.iter().map(|(family, helds)| match &helds[..] {
        [one] => {
            let name = one.ident();
            quote!(pub type #family = #name;)
        }
        layers => layers_enum(family, layers),
    });
    quote! {
        /// The rules the model's weights are taken by, and the storages its quantized weights are
        /// held at, a struct each, and each such field's.
        pub mod __stored {
            /// A scale the checkpoint states in a float, at the model's scale dtype, as the
            /// target's rules take it.
            pub type Scale = <crate::__gpu::weights::Rules as ::scratchy_layers::stored::Rules>
                ::Scale<::scratchy_layers::stored::dtype::#scale>;
            /// A weight held at the model's activation dtype, as the target's rules take it.
            pub type Act = <crate::__gpu::weights::Rules as ::scratchy_layers::stored::Rules>
                ::Act<::scratchy_layers::stored::dtype::#act>;
            /// A norm's gain, at the model's scale dtype, as the target's rules take it.
            pub type Gain = <crate::__gpu::weights::Rules as ::scratchy_layers::stored::Rules>
                ::Gain<::scratchy_layers::stored::dtype::#scale>;
            #(#structs)*
            #(#families)*
        }
    }
}

/// A bundle family whose layers are held at different structs: the enum of them, each built
/// `from` its struct, its `RoleExtents` its layer's.
fn layers_enum(family: &Ident, layers: &[Held]) -> TokenStream {
    let names: Vec<Ident> = (layers.iter())
        .map(|held| match held {
            Held::Bundle(_) => held.ident(),
            Held::Weight { .. } => panic!("`{family}`: a weight's layers are held as one struct"),
        })
        .collect();
    let role = quote!(::scratchy_tensors::bundle_roles::BundleRole);
    quote! {
        #[derive(Clone, Copy)]
        pub enum #family {
            #(#names(#names),)*
        }

        #(
            impl ::core::convert::From<#names> for #family {
                fn from(layer: #names) -> Self {
                    Self::#names(layer)
                }
            }
        )*

        impl ::scratchy_tensors::typed::RoleExtents for #family {
            fn role_extents(&self, role: #role) -> Option<::std::vec::Vec<usize>> {
                match self {
                    #(Self::#names(layer) => {
                        ::scratchy_tensors::typed::RoleExtents::role_extents(layer, role)
                    })*
                }
            }
        }
    }
}

impl StoredLoad {
    /// What its field family is held as.
    pub fn held(&self) -> Held {
        Held::Weight {
            storage: self.storage.clone(),
            bias: self.bias(),
        }
    }

    /// The codes it keeps packed on device, `(bits, group)`: its storage's
    /// ([`Storage::packed_width`]).
    pub fn packed_codes(&self) -> Option<(u32, u32)> {
        let width = self.storage.packed_width()?;
        Some((width.code_bits, width.group))
    }

    /// Its checkpoint prefixes; none for a tied head.
    pub fn prefixes(&self) -> &[String] {
        match &self.source {
            StoredSource::Checkpoint(c) => &c.prefixes,
            StoredSource::Tied(_) => &[],
        }
    }

    /// Whether it carries a bias of its own.
    pub fn bias(&self) -> bool {
        matches!(&self.source, StoredSource::Checkpoint(c) if c.bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gate bank of 4 experts of 8 rows over 64 inputs at `storage`, laid out `layout`.
    fn gate(storage: Storage, layout: BankLayout) -> Bank {
        Bank {
            role: BundleRole::Gate,
            storage,
            layout,
            stem: "x".to_string(),
            leaf: "gate_proj",
            experts: 4,
            rows: 8,
            k: 64,
        }
    }

    /// A load's expression as text, each checkpoint name the literal it is at layer 0.
    fn text(load: &BundleLoad) -> String {
        bundle_load_expr(load, &|p: &str| vec![p.to_string()])
            .to_string()
            .replace(' ', "")
    }

    /// The load of a one-bank bundle, as text.
    fn load_text(bank: Bank) -> String {
        text(&BundleLoad {
            kind: BundleKind::ExpertBank,
            roles: vec![RoleLoad::Bank(bank)],
            family: format_ident!("Experts"),
        })
    }

    /// An llm-compressor fp8 bank takes each expert's own codes and per-channel scale, the codes at
    /// their stated e4m3 and the scale at the checkpoint's element, one per row.
    #[test]
    fn a_per_expert_fp8_bank_takes_each_experts_codes_and_scale() {
        let storage = Storage::instantiate("fp8-per-channel-dynamic", Vec::new()).expect("reads");
        let text = load_text(gate(storage, BankLayout::PerExpert));
        assert!(
            text.contains(
                "codes:::scratchy_layers::stored::take_experts(gw,[\"x.0.gate_proj.weight\",\
                 \"x.1.gate_proj.weight\",\"x.2.gate_proj.weight\",\"x.3.gate_proj.weight\"],\
                 ::scratchy_layers::stored::Stated::<::scratchy_layers::stored::dtype::Fp8E4m3>\
                 ::RULE,[8,64],)?"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "scale:::scratchy_layers::stored::take_experts(gw,[\"x.0.gate_proj.weight_scale\",\
                 \"x.1.gate_proj.weight_scale\",\"x.2.gate_proj.weight_scale\",\
                 \"x.3.gate_proj.weight_scale\"],<__stored::Scaleas::core::default::Default>::default(),\
                 [8,1],)?"
            ),
            "{text}"
        );
    }

    /// A layered field's tensors are named by literals: one static table of every layer's names
    /// a tensor (or a per-expert bank's experts) has, indexed by the load's layer.
    #[test]
    fn a_layered_load_names_each_layers_tensors_by_literals() {
        let layered = |load: &BundleLoad| {
            bundle_load_expr(load, &|p: &str| {
                vec![format!("l.0.{p}"), format!("l.1.{p}")]
            })
            .to_string()
            .replace(' ', "")
        };
        let storage = Storage::instantiate(
            "mlx-affine",
            vec![("bits".into(), 4), ("group_size".into(), 32)],
        )
        .expect("reads");
        let bundle = |bank| BundleLoad {
            kind: BundleKind::ExpertBank,
            roles: vec![RoleLoad::Bank(bank)],
            family: format_ident!("Experts"),
        };
        let text = layered(&bundle(gate(storage, BankLayout::Stacked)));
        assert!(
            text.contains(
                "{static__NAMES:[&str;2]=[\"l.0.x.gate_proj.weight\",\"l.1.x.gate_proj.weight\"];\
                 __NAMES[layerasusize]}"
            ),
            "{text}"
        );
        let storage = Storage::instantiate("fp8-per-channel-dynamic", Vec::new()).expect("reads");
        let text = layered(&bundle(gate(storage, BankLayout::PerExpert)));
        assert!(
            text.contains(
                "{static__NAMES:[[&str;4];2]=[[\"l.0.x.0.gate_proj.weight\",\
                 \"l.0.x.1.gate_proj.weight\",\"l.0.x.2.gate_proj.weight\",\
                 \"l.0.x.3.gate_proj.weight\"],[\"l.1.x.0.gate_proj.weight\",\
                 \"l.1.x.1.gate_proj.weight\",\"l.1.x.2.gate_proj.weight\",\
                 \"l.1.x.3.gate_proj.weight\"]];__NAMES[layerasusize]}"
            ),
            "{text}"
        );
    }

    /// An mlx_lm bank takes each role's one stacked tensor, its codes packed eight 4-bit codes to
    /// a word and its scale and offset one per group of 32 inputs.
    #[test]
    fn a_stacked_affine_bank_takes_each_roles_stack() {
        let storage = Storage::instantiate(
            "mlx-affine",
            vec![("bits".into(), 4), ("group_size".into(), 32)],
        )
        .expect("reads");
        let text = load_text(gate(storage, BankLayout::Stacked));
        for (role, leaf, cols) in [
            ("codes", "gate_proj.weight", 8),
            ("scale", "gate_proj.scales", 2),
            ("offset", "gate_proj.biases", 2),
        ] {
            assert!(
                text.contains(&format!(
                    "{role}:::scratchy_layers::stored::take_shaped(gw,\"x.{leaf}\","
                )) && text.contains(&format!("[4,8,{cols}],)?")),
                "{role}: {text}"
            );
        }
    }

    /// A storage that packs its codes into words under a `[1, group]` scale states them on its
    /// struct, as the marker types of its code width and group: MLX-affine at its parameters,
    /// MLX-MXFP4 at its 4-bit codes and 32-wide groups. A storage of unpacked codes (fp8) and the
    /// dense one state none.
    #[test]
    fn a_packed_storages_struct_states_its_codes_as_types() {
        let codes = |storage: &str, params: Vec<(String, u32)>| {
            let storage = Storage::instantiate(storage, params).expect("reads");
            let text = struct_def(&storage, false).to_string().replace(' ', "");
            let typed = "::scratchy_tensors::typed::";
            let at = text.find(&format!("impl{typed}PackedCodesfor"))?;
            let bits = text[at..].split(&format!("typeBits={typed}")).nth(1)?;
            let group = text[at..].split(&format!("typeGroup={typed}")).nth(1)?;
            Some((
                bits[..bits.find(';')?].to_string(),
                group[..group.find(';')?].to_string(),
            ))
        };
        let affine = vec![("bits".into(), 3), ("group_size".into(), 64)];
        assert_eq!(
            codes("mlx-affine", affine),
            Some(("B3".into(), "G64".into()))
        );
        assert_eq!(
            codes("mlx-mxfp4", Vec::new()),
            Some(("B4".into(), "G32".into()))
        );
        assert_eq!(codes("fp8-per-channel-dynamic", Vec::new()), None);
        assert_eq!(codes("dense", Vec::new()), None);
    }

    /// A dense checkpoint's fused tensor splits into the banks it names, by their order.
    #[test]
    fn a_dense_fused_bank_splits_its_tensor() {
        let fused = BankLayout::Fused(&[
            ("gate_up_proj", &[BundleRole::Gate, BundleRole::Up]),
            ("down_proj", &[BundleRole::Down]),
        ]);
        let gate = gate(Storage::dense(), fused);
        let load = BundleLoad {
            kind: BundleKind::ExpertBank,
            roles: vec![
                RoleLoad::Bank(gate.clone()),
                RoleLoad::Bank(Bank {
                    role: BundleRole::Up,
                    leaf: "up_proj",
                    ..gate.clone()
                }),
                RoleLoad::Bank(Bank {
                    role: BundleRole::Down,
                    leaf: "down_proj",
                    rows: 64,
                    k: 8,
                    ..gate
                }),
            ],
            family: format_ident!("Experts"),
        };
        let text = text(&load);
        assert!(
            text.contains(
                "let[__gate,__up]=::scratchy_layers::stored::take_parts(gw,\
                 \"x.gate_up_proj\",<__stored::Actas::core::default::Default>::default(),\
                 [4,8,64],)?;"
            ),
            "{text}"
        );
        assert!(text.contains("[4,64,8],)?;"), "{text}");
        assert!(
            text.contains("up:__stored::DenseBank{codes:__up}"),
            "{text}"
        );
    }

    /// A router read dense is dequantized from an affine storage (its codes, its scale and offset
    /// one per group of 64 along a row), or taken as it is at the dense storage; its other
    /// tensors are taken as stored.
    #[test]
    fn a_router_is_dequantized_or_taken_dense_and_its_gains_as_stored() {
        let router = |storage: Storage| BundleLoad {
            kind: BundleKind::ScaledRouter,
            roles: vec![
                RoleLoad::Dense {
                    role: BundleRole::Proj,
                    path: "r.proj".to_string(),
                    storage,
                    rows: 4,
                    k: 128,
                },
                RoleLoad::Tensor {
                    role: BundleRole::Scale,
                    path: "r.scale".to_string(),
                    shape: vec![128],
                    read: scratchy_tensors::bundle_roles::TensorRead::AsStored,
                },
                RoleLoad::Tensor {
                    role: BundleRole::PerExpertScale,
                    path: "r.per_expert_scale".to_string(),
                    shape: vec![4],
                    read: scratchy_tensors::bundle_roles::TensorRead::AsStored,
                },
            ],
            family: format_ident!("Router"),
        };
        let affine = Storage::instantiate(
            "mlx-affine",
            vec![("bits".into(), 8), ("group_size".into(), 64)],
        )
        .expect("reads");
        let load = router(affine);
        assert_eq!(
            load.held().ident().to_string(),
            "MlxAffineBits8GroupSize64ScaledRouter"
        );
        assert_eq!(
            load.packed_rows(),
            [PackedRow {
                stem: "r.proj".to_string(),
                width: crate::quantization::PackedWidth {
                    codes: "weight".to_string(),
                    scale: "scales".to_string(),
                    code_bits: 8,
                    word_bits: 32,
                    group: 64,
                },
            }]
        );
        let text = text(&load);
        for want in [
            "proj:::scratchy_layers::stored::take_dequant(gw,\
             ::scratchy_layers::stored::Codes{name:\"r.proj.weight\",\
             code:::scratchy_tensors::stored::Number::Uint(8u8),",
            "::scratchy_layers::stored::Blocks{name:\"r.proj.scales\",\
             elem:<__stored::Scaleas::core::default::Default>::default(),\
             block:[Some(1),Some(64)]},\
             Some(::scratchy_layers::stored::Blocks{name:\"r.proj.biases\",",
            "<__stored::Actas::core::default::Default>::default(),[4,128],)?",
            "scale:::scratchy_layers::stored::take_shaped(gw,\"r.scale\",\
             ::scratchy_layers::stored::AsStored,[128],)?",
        ] {
            assert!(text.contains(want), "{want}: {text}");
        }
        let text = self::text(&router(Storage::dense()));
        assert!(
            text.contains(
                "proj:::scratchy_layers::stored::take_shaped(gw,\"r.proj.weight\",\
                 <__stored::Actas::core::default::Default>::default(),[4,128],)?"
            ),
            "{text}"
        );
    }

    /// A bundle whose projections sit at different storages names each projection's.
    #[test]
    fn a_bundle_of_storages_apart_names_each_roles() {
        let at = |bits| {
            Storage::instantiate(
                "mlx-affine",
                vec![("bits".into(), bits), ("group_size".into(), 64)],
            )
            .expect("reads")
        };
        let held = |gate, down| BundleHeld {
            kind: BundleKind::ExpertBank,
            roles: vec![
                (BundleRole::Gate, RoleHeld::Bank(at(gate))),
                (BundleRole::Up, RoleHeld::Bank(at(4))),
                (BundleRole::Down, RoleHeld::Bank(at(down))),
            ],
        };
        assert_eq!(
            held(4, 4).ident().to_string(),
            "MlxAffineBits4GroupSize64ExpertBank"
        );
        assert_ne!(held(2, 4).ident(), held(4, 2).ident());
    }
}
