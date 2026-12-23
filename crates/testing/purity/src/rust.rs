//! The Rust meters: one walk over a file's items, each item an *owner* (the second half of a site
//! key), its signature read from the syntax tree and its tokens scanned for expression-level sites.

use std::collections::BTreeSet;

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::ToTokens;
use syn::spanned::Spanned;

use crate::leaves::Leaf;
use crate::lex::{self, Lang};
use crate::ratchet::{self, is_ident, is_joint, is_punct};
use crate::tree::{File, Place};
use crate::vocab::vocab;
use crate::{Body, FILE_OWNER, Site};

/// The names P7 looks for: every arch directory, config stem, `model_type` and architecture class
/// of the checked-in model configs, read off the tree.
#[derive(Debug, Default)]
pub struct Names(BTreeSet<String>);

impl Names {
    /// The names under `crates/models/arch/configs`.
    pub fn of(repo: &std::path::Path) -> Names {
        let dir = repo.join("crates/models/arch/configs");
        let mut names = BTreeSet::new();
        let arches = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        for arch in arches.flatten().filter(|e| e.path().is_dir()) {
            let arch_name = arch.file_name().to_string_lossy().into_owned();
            names.insert(arch_name.replace('_', "-"));
            names.insert(arch_name.replace('-', "_"));
            let configs = std::fs::read_dir(arch.path())
                .unwrap_or_else(|e| panic!("{}: {e}", arch.path().display()));
            for config in configs.flatten() {
                let file = config.file_name().to_string_lossy().into_owned();
                let Some(stem) = file.strip_suffix(".json") else {
                    continue;
                };
                let text = std::fs::read_to_string(config.path())
                    .unwrap_or_else(|e| panic!("{}: {e}", config.path().display()));
                let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                // A checkpoint's config names its model; an arch's own schema files do not.
                if json.get("model_type").is_none() && json.get("architectures").is_none() {
                    continue;
                }
                names.insert(stem.trim_end_matches(".overrides").to_string());
                if let Some(t) = json.get("model_type").and_then(|v| v.as_str()) {
                    names.insert(t.to_string());
                }
                for a in json
                    .get("architectures")
                    .and_then(|v| v.as_array())
                    .into_iter()
                    .flatten()
                {
                    if let Some(a) = a.as_str() {
                        names.insert(a.to_string());
                    }
                }
            }
        }
        Names(names)
    }

    fn has(&self, s: &str) -> bool {
        self.0.contains(s)
    }
}

/// What the walk knows of the owner it is in.
#[derive(Clone)]
struct Own {
    name: String,
    place: Place,
}

/// One owner's extent, for placing a comment.
struct Extent {
    start: usize,
    end: usize,
    own: Own,
}

struct Walk<'a> {
    file: &'a File,
    names: &'a Names,
    sites: Vec<Site>,
    bodies: Vec<Body>,
    extents: Vec<Extent>,
    ratchet: bool,
    /// The directory a `mod name;` at the file's top level resolves in.
    mod_dir: String,
    /// Where each test-only `mod name;` (`#[cfg(test)] mod name;`) lives: its file, and its
    /// directory for the modules under it.
    test_mods: Vec<String>,
    /// The file's newtypes: each struct of one private field, whose `new` and `get` are the one
    /// way in and the one way out (P5.b), not a raw scalar crossing an API.
    newtypes: std::collections::HashSet<String>,
}

/// What one Rust file holds: its sites, its fn bodies for the duplicate meter, and the paths of
/// the files its test-only modules live in.
pub struct Scanned {
    pub(crate) sites: Vec<Site>,
    pub(crate) bodies: Vec<Body>,
    pub(crate) test_mods: Vec<String>,
}

/// Every site in one Rust file.
pub fn scan(file: &File, text: &str, names: &Names) -> Scanned {
    let ast = syn::parse_file(text).unwrap_or_else(|e| panic!("{} does not parse: {e}", file.rel));
    let (dir, stem) = match file.rel.rsplit_once('/') {
        Some((dir, name)) => (format!("{dir}/"), name.trim_end_matches(".rs").to_string()),
        None => (String::new(), file.rel.trim_end_matches(".rs").to_string()),
    };
    let mod_dir = if matches!(stem.as_str(), "mod" | "lib" | "main") {
        dir
    } else {
        format!("{dir}{stem}/")
    };
    let mut w = Walk {
        file,
        names,
        sites: Vec::new(),
        bodies: Vec::new(),
        extents: Vec::new(),
        ratchet: ratchet::reads(&file.rel),
        mod_dir,
        test_mods: Vec::new(),
        newtypes: newtypes(&ast.items),
    };
    let top = Own {
        name: FILE_OWNER.to_string(),
        place: file.place,
    };
    let inner: TokenStream = ast.attrs.iter().map(ToTokens::to_token_stream).collect();
    w.tokens(inner, &top);
    w.items(&ast.items, "", &top);
    w.comments(text);
    Scanned {
        sites: w.sites,
        bodies: w.bodies,
        test_mods: w.test_mods,
    }
}

impl Walk<'_> {
    fn site(&mut self, leaf: Leaf, own: &Own, line: usize, note: String) {
        self.sites.push(Site {
            leaf,
            file: self.file.rel.clone(),
            owner: own.name.clone(),
            line,
            note,
            place: own.place,
        });
    }

    fn enter(&mut self, span: proc_macro2::Span, own: &Own) {
        self.extents.push(Extent {
            start: span.start().line,
            end: span.end().line,
            own: own.clone(),
        });
    }

    fn items(&mut self, items: &[syn::Item], prefix: &str, parent: &Own) {
        for item in items {
            self.item(item, prefix, parent);
        }
    }

    fn item(&mut self, item: &syn::Item, prefix: &str, parent: &Own) {
        let child = |name: String, attrs: &[syn::Attribute]| Own {
            name: format!("{prefix}{name}"),
            place: place_in(parent.place, attrs),
        };
        match item {
            syn::Item::Mod(m) => {
                let own = child(format!("mod {}", m.ident), &m.attrs);
                self.enter(m.span(), &own);
                self.tokens(
                    m.attrs.iter().map(ToTokens::to_token_stream).collect(),
                    &own,
                );
                match &m.content {
                    Some((_, inner)) => self.items(inner, &format!("{prefix}{}::", m.ident), &own),
                    None if own.place == Place::Test => {
                        let nested = prefix.replace("::", "/");
                        let at = path_attr(&m.attrs).map_or_else(
                            || format!("{}{nested}{}", self.mod_dir, m.ident),
                            |p| {
                                let dir = self.file.rel.rsplit_once('/').map_or("", |(d, _)| d);
                                format!("{dir}/{}", p.trim_end_matches(".rs"))
                            },
                        );
                        self.test_mods.push(format!("{at}.rs"));
                        self.test_mods.push(format!("{at}/"));
                    }
                    None => {}
                }
            }
            syn::Item::Impl(i) => self.imp(i, prefix, parent),
            syn::Item::Trait(t) => {
                let own = child(format!("trait {}", t.ident), &t.attrs);
                self.enter(t.span(), &own);
                self.tokens(
                    t.attrs.iter().map(ToTokens::to_token_stream).collect(),
                    &own,
                );
                for it in &t.items {
                    let (name, attrs): (String, &[syn::Attribute]) = match it {
                        syn::TraitItem::Fn(f) => (f.sig.ident.to_string(), f.attrs.as_slice()),
                        syn::TraitItem::Const(c) => (c.ident.to_string(), c.attrs.as_slice()),
                        syn::TraitItem::Type(ty) => (ty.ident.to_string(), ty.attrs.as_slice()),
                        syn::TraitItem::Macro(m) => ("macro".to_string(), m.attrs.as_slice()),
                        _ => ("item".to_string(), &[]),
                    };
                    let own = Own {
                        name: format!("{prefix}{}::{name}", t.ident),
                        place: place_in(own.place, attrs),
                    };
                    self.enter(it.span(), &own);
                    if let syn::TraitItem::Fn(f) = it {
                        self.sig(&f.sig, &t.vis, &own, Sig::Api);
                        if let Some(block) = &f.default {
                            self.body(block, &own);
                        }
                    }
                    self.owner_tokens(it.to_token_stream(), &own);
                }
            }
            syn::Item::Fn(f) => {
                let own = child(f.sig.ident.to_string(), &f.attrs);
                self.enter(f.span(), &own);
                self.sig(&f.sig, &f.vis, &own, Sig::Api);
                self.body(&f.block, &own);
                self.owner_tokens(f.to_token_stream(), &own);
            }
            syn::Item::Struct(s) => {
                let own = child(s.ident.to_string(), &s.attrs);
                self.enter(s.span(), &own);
                self.strukt(s, &own);
                self.tokens(s.to_token_stream(), &own);
            }
            syn::Item::Enum(e) => {
                let own = child(e.ident.to_string(), &e.attrs);
                self.enter(e.span(), &own);
                self.enm(e, &own);
                self.tokens(e.to_token_stream(), &own);
            }
            syn::Item::Const(c) => {
                let own = child(c.ident.to_string(), &c.attrs);
                self.enter(c.span(), &own);
                self.owner_tokens(c.to_token_stream(), &own);
            }
            syn::Item::Static(s) => {
                let own = child(s.ident.to_string(), &s.attrs);
                self.enter(s.span(), &own);
                self.owner_tokens(s.to_token_stream(), &own);
            }
            syn::Item::Macro(m) => {
                let name = m
                    .ident
                    .as_ref()
                    .map_or_else(|| "macro".to_string(), |i| format!("{i}!"));
                let own = child(name, &m.attrs);
                self.enter(m.span(), &own);
                self.tokens(
                    m.attrs.iter().map(ToTokens::to_token_stream).collect(),
                    &own,
                );
                self.owner_tokens(m.mac.tokens.clone(), &own);
            }
            other => {
                let (name, attrs): (String, &[syn::Attribute]) = match other {
                    syn::Item::Use(u) => ("use".to_string(), u.attrs.as_slice()),
                    syn::Item::Type(t) => (format!("type {}", t.ident), t.attrs.as_slice()),
                    syn::Item::Union(u) => (u.ident.to_string(), u.attrs.as_slice()),
                    syn::Item::ExternCrate(e) => {
                        (format!("extern crate {}", e.ident), e.attrs.as_slice())
                    }
                    syn::Item::ForeignMod(f) => ("extern".to_string(), f.attrs.as_slice()),
                    syn::Item::TraitAlias(t) => (format!("trait {}", t.ident), t.attrs.as_slice()),
                    _ => ("item".to_string(), &[]),
                };
                let own = child(name, attrs);
                self.enter(other.span(), &own);
                self.tokens(other.to_token_stream(), &own);
            }
        }
    }

    fn imp(&mut self, i: &syn::ItemImpl, prefix: &str, parent: &Own) {
        let ty = last_segment(&i.self_ty);
        let (block_name, item_prefix, of_trait) = match &i.trait_ {
            Some((path, _)) => {
                let tr = path
                    .segments
                    .last()
                    .map_or_else(|| "_".to_string(), |s| s.ident.to_string());
                (
                    format!("impl {tr} for {ty}"),
                    format!("<{ty} as {tr}>"),
                    true,
                )
            }
            None => (format!("impl {ty}"), ty.clone(), false),
        };
        let own = Own {
            name: format!("{prefix}{block_name}"),
            place: place_in(parent.place, &i.attrs),
        };
        self.enter(i.span(), &own);
        self.tokens(
            i.attrs.iter().map(ToTokens::to_token_stream).collect(),
            &own,
        );
        let fns: Vec<&syn::ImplItemFn> = i
            .items
            .iter()
            .filter_map(|it| match it {
                syn::ImplItem::Fn(f) if !is_test(&f.attrs) => Some(f),
                _ => None,
            })
            .collect();
        if self.ratchet && own.place == Place::Library {
            let mut found = Vec::new();
            ratchet::door(&format!("{prefix}{ty}"), &fns, &mut found);
            self.found(found, &own, i.span().start().line);
        }
        for it in &i.items {
            let (name, attrs): (String, &[syn::Attribute]) = match it {
                syn::ImplItem::Fn(f) => (f.sig.ident.to_string(), f.attrs.as_slice()),
                syn::ImplItem::Const(c) => (c.ident.to_string(), c.attrs.as_slice()),
                syn::ImplItem::Type(t) => (t.ident.to_string(), t.attrs.as_slice()),
                syn::ImplItem::Macro(m) => ("macro".to_string(), m.attrs.as_slice()),
                _ => ("item".to_string(), &[]),
            };
            let item_own = Own {
                name: format!("{prefix}{item_prefix}::{name}"),
                place: place_in(own.place, attrs),
            };
            self.enter(it.span(), &item_own);
            match it {
                syn::ImplItem::Fn(f) => {
                    // A trait impl's signature is the trait's, counted once at the trait.
                    if !of_trait {
                        let of = if self.newtypes.contains(&ty) && is_door(&f.sig) {
                            Sig::Door
                        } else {
                            Sig::Api
                        };
                        self.sig(&f.sig, &f.vis, &item_own, of);
                    }
                    self.body(&f.block, &item_own);
                    self.owner_tokens(f.to_token_stream(), &item_own);
                }
                syn::ImplItem::Macro(m) => {
                    if self.ratchet && item_own.place == Place::Library {
                        let mut found = Vec::new();
                        ratchet::scan_tokens(
                            m.mac.tokens.clone(),
                            &format!("{prefix}{ty}"),
                            &mut found,
                        );
                        self.found(found, &item_own, m.span().start().line);
                    }
                    self.tokens(it.to_token_stream(), &item_own);
                }
                _ => self.tokens(it.to_token_stream(), &item_own),
            }
        }
    }

    /// An owner's tokens: the expression-level scan, and the #1094 scan where it applies.
    fn owner_tokens(&mut self, tokens: TokenStream, own: &Own) {
        if self.ratchet && own.place == Place::Library {
            let mut found = Vec::new();
            ratchet::scan_tokens(tokens.clone(), &own.name, &mut found);
            let line = tokens
                .clone()
                .into_iter()
                .next()
                .map_or(0, |t| t.span().start().line);
            self.found(found, own, line);
        }
        self.tokens(tokens, own);
    }

    fn found(&mut self, found: Vec<ratchet::Found>, own: &Own, line: usize) {
        for f in found {
            let placed = Own {
                name: f.owner,
                place: own.place,
            };
            self.site(f.leaf, &placed, line, f.note);
        }
    }

    /// A signature: string errors, raw scalars and bools across it, and escape-hatch names.
    fn sig(&mut self, sig: &syn::Signature, vis: &syn::Visibility, own: &Own, of: Sig) {
        let door = of == Sig::Door;
        let public = matches!(vis, syn::Visibility::Public(_)) && !door;
        let line = sig.span().start().line;
        let name = sig.ident.to_string();
        if name == "from_untyped"
            || name.starts_with("conflated_with_")
            || name.ends_with("_unchecked")
        {
            self.site(Leaf::P11EscapeHatch, own, line, name.clone());
        }
        if let syn::ReturnType::Type(_, ty) = &sig.output
            && let Some(err) = string_error(ty)
        {
            self.site(
                Leaf::P4StringErrors,
                own,
                line,
                format!("`Result<_, {err}>`"),
            );
        }
        for input in &sig.inputs {
            let syn::FnArg::Typed(arg) = input else {
                continue;
            };
            let pat = arg.pat.to_token_stream().to_string();
            if is_path(&arg.ty, "bool") && !door {
                self.site(Leaf::P5BoolParams, own, line, format!("`{pat}: bool`"));
            }
            if public && raw_scalar(&arg.ty).is_some() {
                let ty = arg.ty.to_token_stream().to_string();
                self.site(
                    Leaf::P5RawScalarApi,
                    own,
                    line,
                    format!("parameter `{pat}: {ty}`"),
                );
            }
        }
        if let syn::ReturnType::Type(_, ty) = &sig.output
            && public
            && let Some(scalar) = raw_scalar(ty)
        {
            self.site(
                Leaf::P5RawScalarApi,
                own,
                line,
                format!("returns `{}`", scalar.text()),
            );
        }
    }

    /// A fn body, kept for the duplicate meter when it is long enough to be a routine.
    fn body(&mut self, block: &syn::Block, own: &Own) {
        if own.place == Place::Test {
            return;
        }
        let tokens = block.to_token_stream();
        if leaf_tokens(tokens.clone()) < crate::DUPLICATE_MIN_TOKENS {
            return;
        }
        self.bodies.push(Body {
            file: self.file.rel.clone(),
            owner: own.name.clone(),
            line: block.span().start().line,
            text: tokens.to_string(),
        });
    }

    fn strukt(&mut self, s: &syn::ItemStruct, own: &Own) {
        let line = s.span().start().line;
        match &s.fields {
            syn::Fields::Unnamed(u) if u.unnamed.len() == 1 => {
                let field = &u.unnamed[0];
                if !matches!(field.vis, syn::Visibility::Inherited) {
                    let ty = field.ty.to_token_stream().to_string();
                    self.site(
                        Leaf::P5PubNewtype,
                        own,
                        line,
                        format!("`{}({ty})`", s.ident),
                    );
                }
            }
            syn::Fields::Named(n) => {
                for f in &n.named {
                    let Some(ident) = &f.ident else { continue };
                    let fname = ident.to_string();
                    let fline = f.span().start().line;
                    if fname.ends_with("_bits") && (is_path(&f.ty, "u32") || is_path(&f.ty, "u64"))
                    {
                        self.site(Leaf::P5FloatBits, own, fline, format!("`{fname}`"));
                    }
                    if matches!(f.vis, syn::Visibility::Public(_))
                        && let Some(scalar) = raw_scalar(&f.ty)
                    {
                        self.site(
                            Leaf::P5RawScalarApi,
                            own,
                            fline,
                            format!("field `{fname}: {}`", scalar.text()),
                        );
                    }
                    if s.ident == "MetalTargetProfile" {
                        self.site(
                            Leaf::P9RuntimeDeviceProfile,
                            own,
                            fline,
                            format!("field `{fname}`"),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn enm(&mut self, e: &syn::ItemEnum, own: &Own) {
        let name = e.ident.to_string();
        let errors = name.ends_with("Error") || name.ends_with("Refusal");
        for v in &e.variants {
            let line = v.span().start().line;
            if errors
                && !v
                    .fields
                    .iter()
                    .any(|f| last_segment(&f.ty).ends_with("Error"))
            {
                self.site(
                    Leaf::P4RefusalVariants,
                    own,
                    line,
                    format!("`{name}::{}`", v.ident),
                );
            }
            if name == "GenClass" {
                self.site(
                    Leaf::P9RuntimeDeviceProfile,
                    own,
                    line,
                    format!("variant `{}`", v.ident),
                );
            }
        }
    }

    /// A `const`/`static` at `tts[i]`, at any depth of its owner (a module item, an impl's or a
    /// trait's, one inside a fn body or a macro body), whose type is a table of `&str`.
    fn table(&mut self, tts: &[TokenTree], i: usize, own: &Own, line: usize) {
        let mut at = i + 1;
        if tts.get(at).is_some_and(|t| is_ident(t, "mut")) {
            at += 1;
        }
        let (Some(TokenTree::Ident(_)), Some(colon)) = (tts.get(at), tts.get(at + 1)) else {
            return;
        };
        if !is_punct(colon, ':') {
            return;
        }
        let ty: TokenStream = tts[at + 2..]
            .iter()
            .take_while(|t| !is_punct(t, '=') && !is_punct(t, ';'))
            .cloned()
            .collect();
        if let Ok(ty) = syn::parse2::<syn::Type>(ty)
            && str_table(&ty)
        {
            let ty = ty.to_token_stream().to_string();
            self.site(Leaf::P5StrTables, own, line, format!("`{ty}`"));
        }
    }

    /// The expression-level scan of one owner's tokens, at every depth.
    fn tokens(&mut self, tokens: TokenStream, own: &Own) {
        let tts: Vec<TokenTree> = tokens.into_iter().collect();
        self.level(&tts, own);
    }

    fn level(&mut self, tts: &[TokenTree], own: &Own) {
        let mut i = 0;
        while i < tts.len() {
            let t = &tts[i];
            let line = t.span().start().line;
            // An attribute: `#[…]` or `#![…]`. A doc attribute is prose, read as a comment.
            if is_punct(t, '#') {
                let bang = tts.get(i + 1).is_some_and(|t| is_punct(t, '!'));
                let at = if bang { i + 2 } else { i + 1 };
                if let Some(TokenTree::Group(g)) = tts.get(at)
                    && g.delimiter() == Delimiter::Bracket
                {
                    self.attribute(g.stream(), own, line);
                    i = at + 1;
                    continue;
                }
            }
            // A method call: `.name(…)`.
            if is_punct(t, '.')
                && let (Some(TokenTree::Ident(m)), Some(TokenTree::Group(g))) =
                    (tts.get(i + 1), tts.get(i + 2))
                && g.delimiter() == Delimiter::Parenthesis
            {
                self.method(&m.to_string(), g.stream(), own, line);
            }
            // A macro call: `name!`.
            if let TokenTree::Ident(id) = t
                && tts.get(i + 1).is_some_and(|t| is_punct(t, '!'))
                && !tts.get(i + 2).is_some_and(|t| is_punct(t, '='))
            {
                let leaf = match id.to_string().as_str() {
                    "unreachable" => Some(Leaf::P3Unreachable),
                    "debug_assert" | "debug_assert_eq" | "debug_assert_ne" => {
                        Some(Leaf::P3DebugAsserts)
                    }
                    "bail" | "anyhow" | "todo" | "unimplemented" => Some(Leaf::P4BailAnyhow),
                    "panic" if refuses(tts.get(i + 2)) => Some(Leaf::P4BailAnyhow),
                    _ => None,
                };
                if let Some(leaf) = leaf {
                    self.site(leaf, own, line, format!("`{id}!`"));
                }
            }
            if is_ident(t, "const") || is_ident(t, "static") {
                self.table(tts, i, own, line);
            }
            if let TokenTree::Literal(l) = t {
                self.literal(tts, i, &l.to_string(), own, line);
            }
            if let TokenTree::Group(g) = t {
                self.tokens(g.stream(), own);
            }
            i += 1;
        }
    }

    fn attribute(&mut self, body: TokenStream, own: &Own, line: usize) {
        let tts: Vec<TokenTree> = body.into_iter().collect();
        let Some(TokenTree::Ident(first)) = tts.first() else {
            return;
        };
        let lint_list = |tts: &[TokenTree], at: usize| matches!(tts.get(at + 1), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis);
        match first.to_string().as_str() {
            "doc" => {}
            "allow" | "expect" if lint_list(&tts, 0) => {
                let lints = tts[1].to_string();
                self.site(Leaf::P11Allows, own, line, format!("`#[{first}{lints}]`"));
            }
            "ignore" => self.site(Leaf::P11IgnoredTests, own, line, "`#[ignore]`".to_string()),
            "cfg_attr" => {
                let Some(TokenTree::Group(g)) = tts.get(1) else {
                    return;
                };
                let inner: Vec<TokenTree> = g.stream().into_iter().collect();
                for (k, t) in inner.iter().enumerate() {
                    if (is_ident(t, "allow") || is_ident(t, "expect")) && lint_list(&inner, k) {
                        self.site(
                            Leaf::P11Allows,
                            own,
                            line,
                            format!("`cfg_attr(…, {t}{})`", inner[k + 1]),
                        );
                    }
                    if is_ident(t, "ignore") {
                        self.site(
                            Leaf::P11IgnoredTests,
                            own,
                            line,
                            "`cfg_attr(…, ignore)`".to_string(),
                        );
                    }
                }
            }
            _ => self.tokens(tts.into_iter().collect(), own),
        }
    }

    fn method(&mut self, name: &str, args: TokenStream, own: &Own, line: usize) {
        let args: Vec<TokenTree> = args.into_iter().collect();
        match name {
            "validate" if args.is_empty() => {
                self.site(
                    Leaf::P1ValidateCalls,
                    own,
                    line,
                    "`.validate()`".to_string(),
                );
            }
            "expect" => {
                if let Some(TokenTree::Literal(l)) = args.first() {
                    let message = l.to_string().to_lowercase();
                    if Restating::ALL.iter().any(|w| message.contains(w.text())) {
                        self.site(
                            Leaf::P3RestatingExpects,
                            own,
                            line,
                            format!("`.expect({l})`"),
                        );
                    }
                }
            }
            // A classic Metal 3 call: a queue's command buffer, or a classic encoder or barrier.
            "commandBuffer" if args.is_empty() => {
                self.site(Leaf::P9ClassicMtl3, own, line, format!("`.{name}()`"));
            }
            "computeCommandEncoderWithDispatchType" | "memoryBarrierWithScope" => {
                self.site(Leaf::P9ClassicMtl3, own, line, format!("`.{name}(…)`"));
            }
            "contains" | "starts_with" | "ends_with" | "strip_prefix" | "strip_suffix" | "find"
            | "eq" | "get" | "contains_key" => {
                if let [TokenTree::Literal(l)] = args.as_slice()
                    && let Some(s) = plain_str(&l.to_string())
                    && self.names.has(s)
                {
                    self.site(
                        Leaf::P7ModelNameLiterals,
                        &keyed(own, s),
                        line,
                        format!("`.{name}(\"{s}\")`"),
                    );
                }
            }
            _ => {}
        }
    }

    fn literal(&mut self, tts: &[TokenTree], i: usize, text: &str, own: &Own, line: usize) {
        let Some(s) = plain_str(text) else {
            return;
        };
        if let Some(rest) = s.strip_prefix("SCRATCHY_")
            && !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        {
            self.site(Leaf::P8EnvNames, &keyed(own, s), line, format!("`{s}`"));
        }
        if !self.names.has(s) {
            return;
        }
        let before = |k: usize| i.checked_sub(k).map(|j| &tts[j]);
        let compared_before = before(2).is_some_and(|a| is_joint(a, '=') || is_joint(a, '!'))
            && before(1).is_some_and(|b| is_punct(b, '='));
        let after = |k: usize| tts.get(i + k);
        let compared_after = (after(1).is_some_and(|a| is_joint(a, '=') || is_joint(a, '!'))
            && after(2).is_some_and(|b| is_punct(b, '=')))
            || (after(1).is_some_and(|a| is_joint(a, '='))
                && after(2).is_some_and(|b| is_punct(b, '>')))
            || after(1).is_some_and(|a| is_punct(a, '|') && !is_joint(a, '|'));
        if compared_before || compared_after {
            self.site(
                Leaf::P7ModelNameLiterals,
                &keyed(own, s),
                line,
                format!("`\"{s}\"` compared or matched"),
            );
        }
    }

    /// The comment meters, each comment placed in the innermost owner holding it, or else the next
    /// owner below it (the item it documents).
    fn comments(&mut self, text: &str) {
        for c in lex::comments(text, Lang::Rust) {
            let own = self.place(c.line);
            let lower = c.text.to_lowercase();
            if Mirror::ALL.iter().any(|w| lower.contains(w.text())) {
                self.site(Leaf::P3MirrorComments, &own, c.line, excerpt(&c.text));
            }
            comment_sites(&c.text, c.line, &mut |leaf, line, note| {
                self.sites.push(Site {
                    leaf,
                    file: self.file.rel.clone(),
                    owner: own.name.clone(),
                    line,
                    note,
                    place: own.place,
                });
            });
            let doc =
                c.text.starts_with("///") || c.text.starts_with("//!") || c.text.starts_with("/**");
            if doc {
                for (k, l) in c.text.lines().enumerate() {
                    if l.contains("```") && l.contains("compile_fail") && !l.contains("E0") {
                        self.site(
                            Leaf::P12CompileFailWithoutCode,
                            &own,
                            c.line + k,
                            excerpt(l),
                        );
                    }
                }
            }
        }
    }

    fn place(&self, line: usize) -> Own {
        let inside = self
            .extents
            .iter()
            .filter(|e| e.start <= line && line <= e.end)
            .min_by_key(|e| e.end - e.start);
        let below = || {
            self.extents
                .iter()
                .filter(|e| e.start > line)
                .min_by_key(|e| (e.start, std::cmp::Reverse(e.end)))
        };
        inside.or_else(below).map_or_else(
            || Own {
                name: FILE_OWNER.to_string(),
                place: self.file.place,
            },
            |e| e.own.clone(),
        )
    }
}

vocab! {
    /// Words in an `.expect` message saying the fact was established elsewhere.
    enum Restating {
        Already => "already",
        Checked => "checked",
        Validated => "validated",
        Guarantee => "guarantee",
        Made => "made",
        Ensured => "ensured",
        Verified => "verified",
    }
}

vocab! {
    /// Phrases in a comment saying the code restates a rule kept elsewhere.
    enum Mirror {
        AlreadyChecked => "already checked",
        AlreadyRefuses => "already refuses",
        AlreadyValidated => "already validated",
        LaunchersRule => "launcher's rule",
        MirrorsTheKernel => "mirrors the kernel",
        TheKernelsRule => "the kernel's rule",
    }
}

vocab! {
    /// Phrases that narrate history rather than describe the code as it is.
    enum History {
        UsedToBe => "used to be",
        UsedToLive => "used to live",
        NowLives => "now lives",
        NowLiveIn => "now live in",
        WasMoved => "was moved",
        WereMoved => "were moved",
        HasBeenMoved => "has been moved",
        MovedHereFrom => "moved here from",
        WasRemoved => "was removed",
        WereRemoved => "were removed",
        HasBeenRemoved => "has been removed",
        HaveBeenRemoved => "have been removed",
        Formerly => "formerly",
        RenamedFrom => "renamed from",
        WasRenamed => "was renamed",
        NoLongerExists => "no longer exists",
        IsNowGone => "is now gone",
        AreNowGone => "are now gone",
        IsGoneFrom => "is gone from",
        AreGoneFrom => "are gone from",
        ChecksAreGone => "checks are gone",
        RemovedColon => "removed:",
        ParenPreviously => "(previously",
        PreviouslySaid => "previously said",
        WasCode => "was: `",
    }
}

/// The history and temp-directory meters on one comment, in any language.
pub(crate) fn comment_sites(text: &str, line: usize, emit: &mut impl FnMut(Leaf, usize, String)) {
    let lower = text.to_lowercase();
    if History::ALL.iter().any(|w| lower.contains(w.text())) {
        emit(Leaf::P11HistoryComments, line, excerpt(text));
    }
    if text.contains("/tmp/") {
        emit(Leaf::P11TmpPaths, line, excerpt(text));
    }
}

/// Whether a `panic!`'s arguments say it refuses a capability: its message calls something
/// unsupported.
fn refuses(args: Option<&TokenTree>) -> bool {
    let Some(TokenTree::Group(g)) = args else {
        return false;
    };
    g.stream().into_iter().any(|t| {
        matches!(&t, TokenTree::Literal(l)
            if l.to_string().to_lowercase().contains("support"))
    })
}

/// A comment's first line, trimmed and cut to a readable length.
pub fn excerpt(text: &str) -> String {
    let first = text.lines().next().unwrap_or_default().trim();
    let cut: String = first.chars().take(100).collect();
    if cut.len() < first.len() {
        format!("{cut}…")
    } else {
        cut
    }
}

/// An owner whose key carries a name, so a new name is a new site, never a swap.
fn keyed(own: &Own, name: &str) -> Own {
    Own {
        name: format!("{} {name}", own.name),
        place: own.place,
    }
}

/// A plain `"…"` literal's contents; `None` for any other literal.
fn plain_str(text: &str) -> Option<&str> {
    text.strip_prefix('"')?.strip_suffix('"')
}

fn leaf_tokens(tokens: TokenStream) -> usize {
    tokens
        .into_iter()
        .map(|t| match t {
            TokenTree::Group(g) => 2 + leaf_tokens(g.stream()),
            _ => 1,
        })
        .sum()
}

/// The place of an item in `parent` with attributes `attrs`: test code when its parent is, or when
/// its attributes take it out of library code.
fn place_in(parent: Place, attrs: &[syn::Attribute]) -> Place {
    if is_test(attrs) { Place::Test } else { parent }
}

/// Whether an item's attributes take it out of library code: `#[test]`, `#[cfg(test)]`, or a
/// `cfg(all(…))` that requires `test`.
fn is_test(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| {
        if a.path().is_ident("test") {
            return true;
        }
        if !a.path().is_ident("cfg") {
            return false;
        }
        let Ok(list) = a.meta.require_list() else {
            return false;
        };
        let mut tokens = list.tokens.clone().into_iter();
        match tokens.next() {
            Some(TokenTree::Ident(i)) if i == "test" => tokens.next().is_none(),
            Some(TokenTree::Ident(i)) if i == "all" => match tokens.next() {
                Some(TokenTree::Group(g)) => g
                    .stream()
                    .into_iter()
                    .any(|t| matches!(&t, TokenTree::Ident(i) if i == "test")),
                _ => false,
            },
            _ => false,
        }
    })
}

/// A `#[path = "…"]` attribute's path.
fn path_attr(attrs: &[syn::Attribute]) -> Option<String> {
    attrs.iter().find_map(|a| {
        let syn::Meta::NameValue(nv) = &a.meta else {
            return None;
        };
        if !nv.path.is_ident("path") {
            return None;
        }
        match &nv.value {
            syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) => Some(s.value()),
            _ => None,
        }
    })
}

/// The last path segment of a type, `_` for a type with none.
/// What a signature is to the scalar meters.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sig {
    /// A newtype's own `new` or `get`: its scalar is the newtype's, not an API's.
    Door,
    /// Any other fn.
    Api,
}

/// The structs of one private field among `items`, nested modules' included.
fn newtypes(items: &[syn::Item]) -> std::collections::HashSet<String> {
    let mut found = std::collections::HashSet::new();
    for item in items {
        match item {
            syn::Item::Struct(s) => {
                let mut fields = s.fields.iter();
                if let (Some(f), None) = (fields.next(), fields.next())
                    && matches!(f.vis, syn::Visibility::Inherited)
                {
                    found.insert(s.ident.to_string());
                }
            }
            syn::Item::Mod(m) => {
                if let Some((_, inner)) = &m.content {
                    found.extend(newtypes(inner));
                }
            }
            _ => {}
        }
    }
    found
}

/// A newtype's door: `new`, of one argument, to `Self`; or `get`, of its receiver alone.
fn is_door(sig: &syn::Signature) -> bool {
    let receiver = matches!(sig.inputs.first(), Some(syn::FnArg::Receiver(_)));
    match sig.ident.to_string().as_str() {
        "new" => {
            sig.inputs.len() == 1
                && !receiver
                && matches!(&sig.output, syn::ReturnType::Type(_, ty) if is_path(ty, "Self"))
        }
        "get" => sig.inputs.len() == 1 && receiver,
        _ => false,
    }
}

fn last_segment(ty: &syn::Type) -> String {
    match ty {
        syn::Type::Path(p) => p
            .path
            .segments
            .last()
            .map_or_else(|| "_".to_string(), |s| s.ident.to_string()),
        syn::Type::Reference(r) => last_segment(&r.elem),
        _ => "_".to_string(),
    }
}

/// Whether `ty` is exactly the one-segment path `name`.
fn is_path(ty: &syn::Type, name: &str) -> bool {
    matches!(ty, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident(name))
}

vocab! {
    /// Rust's raw integers and floats.
    enum RawScalar {
        U8 => "u8",
        U16 => "u16",
        U32 => "u32",
        U64 => "u64",
        U128 => "u128",
        Usize => "usize",
        I8 => "i8",
        I16 => "i16",
        I32 => "i32",
        I64 => "i64",
        I128 => "i128",
        Isize => "isize",
        F32 => "f32",
        F64 => "f64",
    }
}

/// The raw integer or float `ty` is, if it is one.
fn raw_scalar(ty: &syn::Type) -> Option<RawScalar> {
    RawScalar::ALL
        .iter()
        .copied()
        .find(|s| is_path(ty, s.text()))
}

/// The error type of a `Result<_, String>` or `Result<_, &str>`.
fn string_error(ty: &syn::Type) -> Option<&'static str> {
    let syn::Type::Path(p) = ty else { return None };
    let last = p.path.segments.last()?;
    if last.ident != "Result" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let syn::GenericArgument::Type(err) = args.args.iter().nth(1)? else {
        return None;
    };
    match err {
        t if is_path(t, "String") => Some("String"),
        syn::Type::Reference(r) if is_path(&r.elem, "str") => Some("&str"),
        _ => None,
    }
}

/// Whether `ty` is a slice or array of `&str`, or of tuples holding one, behind any references.
fn str_table(ty: &syn::Type) -> bool {
    fn holds_str(ty: &syn::Type) -> bool {
        match ty {
            syn::Type::Reference(r) => is_path(&r.elem, "str") || holds_str(&r.elem),
            syn::Type::Tuple(t) => t.elems.iter().any(holds_str),
            _ => false,
        }
    }
    match ty {
        syn::Type::Reference(r) => str_table(&r.elem),
        syn::Type::Slice(s) => holds_str(&s.elem),
        syn::Type::Array(a) => holds_str(&a.elem),
        _ => false,
    }
}
