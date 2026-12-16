// SPDX-License-Identifier: Apache-2.0
//! A quantized linear's generated storage: the struct `#[forward]` emits for each storage a
//! model's linears are held at, and the load of one from its checkpoint tensors.
//!
//! Both are read off the [`Storage`] alone: a field per role it states (its codes, scale,
//! offset, stored activation scale), each taken at the checkpoint suffix and element the storage
//! states, through the one neutral take (`scratchy_layers::stored`). No format is named here.

use proc_macro2::{Ident, Literal, TokenStream};
use quote::{format_ident, quote};

use crate::quantization::{
    Act, ActScale, Axis, Blocked, Extent, Number, Offset, ScaleElem, Storage,
};

/// Where a stored linear's tensors come from.
#[derive(Clone)]
pub enum StoredSource {
    /// The checkpoint.
    Checkpoint(Checkpoint),
    /// A tied head: the embedding field's tensors, which the head shares.
    Tied(Ident),
}

/// A stored linear's tensors in the checkpoint.
#[derive(Clone)]
pub struct Checkpoint {
    /// Its prefixes: one, or the parts a weights manifest packs it from, whose rows it holds in
    /// order.
    pub prefixes: Vec<String>,
    /// Its rows (`N`, or a per-head stack's `H·N`) and its inner dim `K`.
    pub rows: u32,
    pub k: u32,
    /// Whether the arch's weights manifest declares the linear's own bias.
    pub bias: bool,
}

/// The load of a linear held at its storage.
#[derive(Clone)]
pub struct StoredLoad {
    pub storage: Storage,
    pub source: StoredSource,
}

/// The struct holding a linear at `storage`, with its bias or without.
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
    let mut roles = vec![
        Role {
            field: format_ident!("codes"),
            variant: format_ident!("Codes"),
            suffix: storage.codes.suffix.clone(),
            elem: dtype(storage.codes.word, "codes word", storage),
            block: None,
        },
        blocked(&storage.scale, "scale", "Scale", storage),
    ];
    if let Offset::Stored(b) = &storage.offset {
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

/// The struct of a linear at `storage`: a `GpuTensor` per role, its `Stored` roles, its declared
/// extents `[K, N]` read off its codes, and, for codes of an unsigned width in groups along a
/// row, the codes a quantized handle states.
pub fn struct_def(storage: &Storage, bias: bool) -> TokenStream {
    let name = ident(storage, bias);
    let roles = roles(storage, bias);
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
    let (elem, word) = (storage.codes.elem.bits(), storage.codes.word.bits());
    let packed = elem != word;
    let (elem, word) = (Literal::u32_unsuffixed(elem), Literal::u32_unsuffixed(word));
    let codes = match (storage.codes.elem, storage.scale.block) {
        (Number::Uint(bits), [Extent::Count(1), Extent::Count(group)]) => {
            let (bits, group) = (
                Literal::u32_unsuffixed(u32::from(bits)),
                Literal::u32_unsuffixed(group),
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

        /// A linear's declared shape is `[in, out]`: its codes' rows are its outputs.
        impl ::scratchy_tensors::typed::Extents<2> for #name {
            fn extents(&self) -> [usize; 2] {
                [self.codes.dim(1) * #word / #elem, self.codes.dim(0)]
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

/// Element count of `role` for a linear of `load.rows` outputs over `load.k` inputs.
fn numel(role: &Role, storage: &Storage, load: &Checkpoint) -> u32 {
    let name = role.field.to_string();
    match (role.block, name.as_str()) {
        (None, "codes") => {
            let (elem, word) = (storage.codes.elem.bits(), storage.codes.word.bits());
            if !(load.k * elem).is_multiple_of(word) {
                panic!(
                    "storage `{}`: {} inputs of {elem}-bit codes fill no whole {word}-bit word",
                    storage.name, load.k
                );
            }
            load.rows * (load.k * elem / word)
        }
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

/// Element count of each row of `role`, for a linear of `load.k` inputs whose rows are packed
/// from several parts: a role blocked along a row only.
fn row_width(role: &Role, storage: &Storage, load: &Checkpoint) -> u32 {
    let name = role.field.to_string();
    match role.block {
        None => {
            let (elem, word) = (storage.codes.elem.bits(), storage.codes.word.bits());
            load.k * elem / word
        }
        Some([Extent::Count(1), k]) => blocks(k, Axis::K, load.k, storage, &name),
        Some(block) => panic!(
            "storage `{}`: its {name} block {block:?} spans rows, so a linear packed from \
             several parts' rows holds no {name} of its own",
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
        StoredSource::Tied(embed) => {
            let name = ident(storage, false);
            let take = |r: &Role| {
                let f = &r.field;
                match f.to_string().as_str() {
                    "codes" => quote!(#f: #embed.weight),
                    "scale" => quote!(#f: #embed.scales),
                    "offset" => quote!(#f: #embed.affine_biases),
                    other => panic!(
                        "storage `{}`: a tied head shares its embedding's codes, scale and \
                         offset, and holds no {other} of its own",
                        storage.name
                    ),
                }
            };
            let fields = roles(storage, false).iter().map(take).collect::<Vec<_>>();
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
                let w = Literal::usize_unsuffixed(row_width(r, storage, checkpoint) as usize);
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

/// `__stored`: each storage struct a model's linears use, once, and each stored field's alias
/// of its struct (`aliases`: the field's marker, the struct's storage and bias).
pub fn module(aliases: &[(Ident, Storage, bool)]) -> TokenStream {
    let structs: std::collections::BTreeMap<String, TokenStream> = (aliases.iter())
        .map(|(_, s, bias)| (ident(s, *bias).to_string(), struct_def(s, *bias)))
        .collect();
    let structs = structs.values();
    let aliases = aliases.iter().map(|(alias, s, bias)| {
        let name = ident(s, *bias);
        quote!(pub type #alias = #name;)
    });
    quote! {
        /// The storages the model's quantized linears are held at, a struct each, and each such
        /// field's.
        pub mod __stored {
            #(#structs)*
            #(#aliases)*
        }
    }
}

impl StoredLoad {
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
