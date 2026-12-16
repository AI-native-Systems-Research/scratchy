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

use crate::quantization::{
    Act, ActScale, Axis, Blocked, Blocks, CodesElem, Extent, Number, ScaleElem, Storage,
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
    variant: Ident,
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
    let d = format_ident!("{d}");
    quote!(::scratchy_layers::stored::Elem::Stated(::scratchy_tensors::DType::#d))
}

fn blocked(b: &Blocked, field: &str, variant: &str, storage: &Storage) -> Role {
    let elem = match b.elem {
        ScaleElem::Stated(n) => dtype(n, field, storage),
        ScaleElem::Checkpoint => quote!(::scratchy_layers::stored::Elem::Checkpoint),
    };
    Role {
        field: format_ident!("{field}"),
        variant: format_ident!("{variant}"),
        suffix: b.suffix.clone(),
        elem,
        block: Some(b.block),
    }
}

/// The roles `storage` states, a linear's bias with them when it has one.
fn roles(storage: &Storage, bias: bool) -> Vec<Role> {
    let mut roles = vec![Role {
        field: format_ident!("codes"),
        variant: format_ident!("Codes"),
        suffix: storage.codes.suffix.clone(),
        elem: match storage.codes.elem {
            CodesElem::Stated { word, .. } => dtype(word, "codes word", storage),
            CodesElem::Act => quote!(::scratchy_layers::stored::Elem::Act),
        },
        block: None,
    }];
    if let Blocks::Stored(b) = &storage.scale {
        roles.push(blocked(b, "scale", "Scale", storage));
    }
    if let Blocks::Stored(b) = &storage.offset {
        roles.push(blocked(b, "offset", "Offset", storage));
    }
    if let Act::Quantized {
        scale: ActScale::Stored(suffix),
        block,
        ..
    } = &storage.act
    {
        roles.push(Role {
            field: format_ident!("act_scale"),
            variant: format_ident!("ActScale"),
            suffix: suffix.clone(),
            elem: quote!(::scratchy_layers::stored::Elem::Checkpoint),
            block: Some(*block),
        });
    }
    if bias {
        roles.push(Role {
            field: format_ident!("bias"),
            variant: format_ident!("Bias"),
            suffix: "bias".to_string(),
            elem: quote!(::scratchy_layers::stored::Elem::Act),
            block: None,
        });
    }
    roles
}

/// Every `Role` variant, each with the field holding it when the struct has one.
const ROLE_VARIANTS: [&str; 5] = ["Codes", "Scale", "Offset", "ActScale", "Bias"];

/// The struct `name` holding `roles`, a `GpuTensor` each, and its `Stored` impl.
fn stored_struct(name: &Ident, roles: &[Role], storage: &Storage) -> TokenStream {
    let fields = roles.iter().map(|r| &r.field);
    let arms = ROLE_VARIANTS.iter().map(|v| {
        let variant = format_ident!("{v}");
        match roles.iter().find(|r| r.variant == variant) {
            Some(r) => {
                let f = &r.field;
                quote!(::scratchy_tensors::stored::Role::#variant => Some(self.#f),)
            }
            None => quote!(::scratchy_tensors::stored::Role::#variant => None,),
        }
    });
    let (elem, word) = storage.packing();
    let packed = elem != word;
    quote! {
        #[derive(Clone, Copy)]
        pub struct #name {
            #(pub #fields: ::scratchy_tensors::GpuTensor,)*
        }

        impl ::scratchy_tensors::stored::Stored for #name {
            fn tensor(&self, role: ::scratchy_tensors::stored::Role) -> Option<::scratchy_tensors::GpuTensor> {
                match role {
                    #(#arms)*
                }
            }

            fn packed_codes(&self) -> bool {
                #packed
            }
        }
    }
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

/// The struct of a weight at `storage`: a `GpuTensor` per role, its `Stored` roles, its declared
/// extents `[K, N]` read off its codes, and, for codes of an unsigned width in groups along a
/// row, the codes a quantized handle states.
pub fn struct_def(storage: &Storage, bias: bool) -> TokenStream {
    let name = ident(storage, bias);
    let stored = stored_struct(&name, &roles(storage, bias), storage);
    let inputs = code_inputs(storage, quote!(self.codes.dim(1)));
    let codes = match (storage.codes.elem, &storage.scale) {
        (
            CodesElem::Stated {
                elem: Number::Uint(bits),
                ..
            },
            Blocks::Stored(Blocked {
                block: [Extent::Count(1), Extent::Count(group)],
                ..
            }),
        ) => {
            let (bits, group) = (
                Literal::u32_unsuffixed(u32::from(bits)),
                Literal::u32_unsuffixed(*group),
            );
            Some(quote! {
                impl ::scratchy_tensors::typed::AffineCodes for #name {
                    fn affine_codes(&self) -> (u32, u32) {
                        (#bits, #group)
                    }
                }
            })
        }
        _ => None,
    };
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

/// The expression loading a linear at `load`, evaluating to `anyhow::Result<__stored::_>`.
/// `parts` are the expressions of its checkpoint prefixes (each a `String`), one per part.
pub fn load_expr(load: &StoredLoad, parts: &[TokenStream]) -> TokenStream {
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
    let fields = roles(storage, checkpoint.bias).iter().map(|r| {
        let (f, elem) = (&r.field, &r.elem);
        let suffix = &r.suffix;
        match parts {
            [p] => {
                let n = Literal::usize_unsuffixed(numel(r, storage, checkpoint) as usize);
                quote! {
                    #f: ::scratchy_layers::stored::take(
                        gw, &::std::format!("{}.{}", #p, #suffix), #elem, #n,
                    )?
                }
            }
            _ => {
                if r.field == "bias" {
                    panic!(
                        "storage `{}`: a linear packed from several parts' rows carries no bias",
                        storage.name
                    );
                }
                let w = Literal::usize_unsuffixed(row_width(r, storage, checkpoint.k) as usize);
                let names = parts
                    .iter()
                    .map(|p| quote!(&::std::format!("{}.{}", #p, #suffix)));
                quote! {
                    #f: ::scratchy_layers::stored::take_rows(gw, [#(#names),*], #elem, #w)?
                }
            }
        }
    }).collect::<Vec<_>>();
    quote!(::anyhow::Ok(__stored::#name { #(#fields,)* }))
}

/// What a stored field family is held as.
#[derive(Clone, Debug, PartialEq)]
pub enum Held {
    /// A weight at its storage, with its own bias or without.
    Weight { storage: Storage, bias: bool },
    /// A bundle of `kind`, each of its expert banks at `storage`.
    Bundle { storage: Storage, kind: BundleKind },
}

impl Held {
    /// The struct holding it.
    pub fn ident(&self) -> Ident {
        match self {
            Self::Weight { storage, bias } => ident(storage, *bias),
            Self::Bundle { storage, kind } => bundle_ident(storage, *kind),
        }
    }

    /// Its struct's items, and those of the structs it holds, each by its struct's name.
    fn defs(&self) -> Vec<(String, TokenStream)> {
        match self {
            Self::Weight { storage, bias } => {
                vec![(self.ident().to_string(), struct_def(storage, *bias))]
            }
            Self::Bundle { storage, kind } => vec![
                (bank_ident(storage).to_string(), bank_def(storage)),
                (self.ident().to_string(), bundle_def(storage, *kind)),
            ],
        }
    }

    /// Its storage's name.
    pub fn storage(&self) -> &str {
        match self {
            Self::Weight { storage, .. } | Self::Bundle { storage, .. } => &storage.name,
        }
    }
}

/// The struct of one projection's experts at `storage` (its bank).
fn bank_ident(storage: &Storage) -> Ident {
    format_ident!("{}Bank", ident(storage, false))
}

/// The struct of a bundle of `kind` whose banks are at `storage`.
fn bundle_ident(storage: &Storage, kind: BundleKind) -> Ident {
    format_ident!("{}{kind:?}", ident(storage, false))
}

/// The expert banks a bundle of `kind` holds: every one of its roles, each a projection.
pub fn banks(kind: BundleKind) -> &'static [BundleRole] {
    let roles = kind.roles();
    if let Some(r) = (roles.iter()).find(|r| r.layout(None).is_some()) {
        panic!(
            "a {kind:?} bundle's {r:?} is no expert projection: its bundle holds more than its \
             banks"
        );
    }
    roles
}

/// A bank at `storage`: a `GpuTensor` per role, every expert's `[E, N, K']`, its `Stored` roles
/// and its experts' extents `[E, K, N]` read off its codes.
fn bank_def(storage: &Storage) -> TokenStream {
    let name = bank_ident(storage);
    let stored = stored_struct(&name, &roles(storage, false), storage);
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

/// A bundle of `kind` whose banks are at `storage`: a bank per projection role, its `Bundle`
/// banks and its `RoleExtents`, each bank's experts' extents.
fn bundle_def(storage: &Storage, kind: BundleKind) -> TokenStream {
    let name = bundle_ident(storage, kind);
    let bank = bank_ident(storage);
    let banks = banks(kind);
    let fields: Vec<Ident> = banks
        .iter()
        .map(|r| format_ident!("{}", r.name()))
        .collect();
    let variants: Vec<Ident> = banks.iter().map(|r| format_ident!("{r:?}")).collect();
    let role = quote!(::scratchy_tensors::bundle_roles::BundleRole);
    quote! {
        #[derive(Clone, Copy)]
        pub struct #name {
            #(pub #fields: #bank,)*
        }

        impl ::scratchy_tensors::stored::Bundle for #name {
            fn bank(&self, role: #role) -> Option<&dyn ::scratchy_tensors::stored::Stored> {
                match role {
                    #(#role::#variants => Some(&self.#fields),)*
                    _ => None,
                }
            }
        }

        impl ::scratchy_tensors::typed::RoleExtents for #name {
            fn role_extents(&self, role: #role) -> Option<::std::vec::Vec<usize>> {
                match role {
                    #(#role::#variants => Some(self.#fields.extents()),)*
                    _ => None,
                }
            }
        }
    }
}

/// Where a checkpoint holds a bundle's banks.
#[derive(Clone)]
pub enum BankLayout {
    /// Each bank's roles one tensor each, every expert's stacked: `{stem}.<leaf>.<suffix>`.
    Stacked,
    /// Each expert's own: `{stem}.{e}.<leaf>.<suffix>`.
    PerExpert,
    /// A dense checkpoint's: each tensor `{stem}.<leaf>` `[E, P·N, K]` holding its `P` banks'
    /// rows, per expert, in order.
    Fused(&'static [(&'static str, &'static [BundleRole])]),
}

/// One bank of a bundle: its projection, its checkpoint leaf, and its experts' `[E, N, K]`.
#[derive(Clone)]
pub struct Bank {
    pub role: BundleRole,
    pub leaf: &'static str,
    pub experts: u32,
    pub rows: u32,
    pub k: u32,
}

/// The load of a bundle whose banks are at `storage`, from where `layout` puts them under `stem`.
#[derive(Clone)]
pub struct BundleLoad {
    pub storage: Storage,
    pub kind: BundleKind,
    pub layout: BankLayout,
    pub stem: String,
    pub banks: Vec<Bank>,
}

impl BundleLoad {
    /// What its field family is held as.
    pub fn held(&self) -> Held {
        Held::Bundle {
            storage: self.storage.clone(),
            kind: self.kind,
        }
    }
}

/// The expression loading the bundle `load`, evaluating to `anyhow::Result<__stored::_>`. `stem`
/// is the expression of its stem (a `String`).
pub fn bundle_load_expr(load: &BundleLoad, stem: &TokenStream) -> TokenStream {
    let storage = &load.storage;
    let (name, bank) = (bundle_ident(storage, load.kind), bank_ident(storage));
    let roles = roles(storage, false);
    let lit = |n: u32| Literal::usize_unsuffixed(n as usize);
    let field = |b: &Bank| format_ident!("{}", b.role.name());
    let tensors: &[(&str, &[BundleRole])] = match &load.layout {
        BankLayout::Fused(tensors) => tensors,
        BankLayout::Stacked | BankLayout::PerExpert => {
            let banks = load.banks.iter().map(|b| {
                let field = field(b);
                let tensors = roles.iter().map(|r| {
                    let (f, elem) = (&r.field, &r.elem);
                    let leaf = format!("{}.{}", b.leaf, r.suffix);
                    let (experts, rows, w) =
                        (lit(b.experts), lit(b.rows), lit(row_width(r, storage, b.k)));
                    match load.layout {
                        BankLayout::PerExpert => quote! {
                            #f: ::scratchy_layers::stored::take_experts::<_, #experts>(
                                gw, &#stem, #leaf, #elem, [#rows, #w],
                            )?
                        },
                        _ => quote! {
                            #f: ::scratchy_layers::stored::take_bank(
                                gw, &::std::format!("{}.{}", #stem, #leaf), #elem,
                                [#experts, #rows, #w],
                            )?
                        },
                    }
                });
                quote!(#field: __stored::#bank { #(#tensors,)* })
            });
            return quote!(::anyhow::Ok(__stored::#name { #(#banks,)* }));
        }
    };
    // A dense checkpoint fuses its banks' codes, which are all a dense bank holds.
    let [codes] = &roles[..] else {
        panic!(
            "storage `{}`: a checkpoint fusing its experts' projections holds their codes alone, \
             and the storage states {} roles",
            storage.name,
            roles.len()
        );
    };
    let bank_of = |role: BundleRole| {
        (load.banks.iter())
            .find(|b| b.role == role)
            .unwrap_or_else(|| {
                panic!("a fused tensor holds the {role:?} bank, which the bundle has none of")
            })
    };
    let lets = tensors.iter().map(|(leaf, parts)| {
        let first = bank_of(parts[0]);
        if let Some(other) = (parts.iter().map(|r| bank_of(*r)))
            .find(|b| (b.experts, b.rows, b.k) != (first.experts, first.rows, first.k))
        {
            panic!(
                "the fused `{leaf}` holds the {:?} and {:?} banks, whose experts' extents differ",
                first.role, other.role
            );
        }
        let vars = parts.iter().map(|r| format_ident!("__{}", r.name()));
        let elem = &codes.elem;
        let extents = [
            first.experts,
            first.rows,
            row_width(codes, storage, first.k),
        ]
        .map(lit);
        quote! {
            let [#(#vars),*] = ::scratchy_layers::stored::take_parts(
                gw, &::std::format!("{}.{}", #stem, #leaf), #elem, [#(#extents),*],
            )?;
        }
    });
    if let Some(b) = (load.banks.iter())
        .find(|b| tensors.iter().filter(|(_, p)| p.contains(&b.role)).count() != 1)
    {
        panic!("the {:?} bank is in no one fused tensor", b.role);
    }
    let banks = load.banks.iter().map(|b| {
        let (field, var) = (field(b), format_ident!("__{}", b.role.name()));
        quote!(#field: __stored::#bank { codes: #var })
    });
    quote!({
        #(#lets)*
        ::anyhow::Ok(__stored::#name { #(#banks,)* })
    })
}

/// `__stored`: each struct a model's stored fields are held as, once, and each such field's alias
/// of its struct (`aliases`: the field's marker, what it is held as).
pub fn module(aliases: &[(Ident, Held)]) -> TokenStream {
    let structs: std::collections::BTreeMap<String, TokenStream> =
        aliases.iter().flat_map(|(_, held)| held.defs()).collect();
    let structs = structs.values();
    let aliases = aliases.iter().map(|(alias, held)| {
        let name = held.ident();
        quote!(pub type #alias = #name;)
    });
    quote! {
        /// The storages the model's quantized weights are held at, a struct each, and each such
        /// field's.
        pub mod __stored {
            #(#structs)*
            #(#aliases)*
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

    /// Its MLX-affine codes, `(bits, group)`, when its storage's weight form is theirs.
    pub fn affine_codes(&self) -> Option<(u32, u32)> {
        match self.storage.form() {
            Ok(crate::quantization::StorageFormat::Mlx(c)) if c.is_affine() => {
                Some((c.bits(), c.group()))
            }
            _ => None,
        }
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

    /// A gate bank of 4 experts of 8 rows over 64 inputs.
    fn gate() -> Bank {
        Bank {
            role: BundleRole::Gate,
            leaf: "gate_proj",
            experts: 4,
            rows: 8,
            k: 64,
        }
    }

    /// The load of a one-bank bundle at `storage`, laid out `layout`, as text.
    fn load_text(storage: Storage, layout: BankLayout) -> String {
        let load = BundleLoad {
            storage,
            kind: BundleKind::ExpertBank,
            layout,
            stem: "x".to_string(),
            banks: vec![gate()],
        };
        bundle_load_expr(&load, &quote!(stem))
            .to_string()
            .replace(' ', "")
    }

    /// An llm-compressor fp8 bank takes each expert's own codes and per-channel scale, the codes at
    /// their stated e4m3 and the scale at the checkpoint's element, one per row.
    #[test]
    fn a_per_expert_fp8_bank_takes_each_experts_codes_and_scale() {
        let storage = Storage::instantiate("fp8-per-channel-dynamic", Vec::new()).expect("reads");
        let text = load_text(storage, BankLayout::PerExpert);
        assert!(
            text.contains(
                "codes:::scratchy_layers::stored::take_experts::<_,4>(gw,&stem,\
                 \"gate_proj.weight\",\
                 ::scratchy_layers::stored::Elem::Stated(::scratchy_tensors::DType::Fp8E4m3),\
                 [8,64],)?"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "scale:::scratchy_layers::stored::take_experts::<_,4>(gw,&stem,\
                 \"gate_proj.weight_scale\",::scratchy_layers::stored::Elem::Checkpoint,[8,1],)?"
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
        let text = load_text(storage, BankLayout::Stacked);
        for (role, leaf, cols) in [
            ("codes", "gate_proj.weight", 8),
            ("scale", "gate_proj.scales", 2),
            ("offset", "gate_proj.biases", 2),
        ] {
            assert!(
                text.contains(&format!(
                    "{role}:::scratchy_layers::stored::take_bank(gw,&::std::format!(\"{{}}.{{}}\",\
                     stem,\"{leaf}\"),"
                )) && text.contains(&format!("[4,8,{cols}],)?")),
                "{role}: {text}"
            );
        }
    }

    /// A dense checkpoint's fused tensor splits into the banks it names, by their order.
    #[test]
    fn a_dense_fused_bank_splits_its_tensor() {
        let load = BundleLoad {
            storage: Storage::dense(),
            kind: BundleKind::ExpertBank,
            layout: BankLayout::Fused(&[
                ("gate_up_proj", &[BundleRole::Gate, BundleRole::Up]),
                ("down_proj", &[BundleRole::Down]),
            ]),
            stem: "x".to_string(),
            banks: vec![
                gate(),
                Bank {
                    role: BundleRole::Up,
                    leaf: "up_proj",
                    ..gate()
                },
                Bank {
                    role: BundleRole::Down,
                    leaf: "down_proj",
                    experts: 4,
                    rows: 64,
                    k: 8,
                },
            ],
        };
        let text = bundle_load_expr(&load, &quote!(stem))
            .to_string()
            .replace(' ', "");
        assert!(
            text.contains(
                "let[__gate,__up]=::scratchy_layers::stored::take_parts(gw,&::std::format!(\
                 \"{}.{}\",stem,\"gate_up_proj\"),::scratchy_layers::stored::Elem::Act,[4,8,64],)?;"
            ),
            "{text}"
        );
        assert!(text.contains("[4,64,8],)?;"), "{text}");
        assert!(
            text.contains("up:__stored::DenseBank{codes:__up}"),
            "{text}"
        );
    }
}
