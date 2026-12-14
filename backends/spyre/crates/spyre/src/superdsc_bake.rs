// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE OP TAPE'S RECORDER — the front writes every launch group down once; the models crate
//! compiles each, once.
//!
//! ## Two builds, one front
//!
//! The front (the shared pipeline and the Spyre lowering) runs in the op tape crate's build script
//! (`scratchy-target-spyre-tape`). Each launch group it lowers is written onto the tape
//! ([`Tape::group`]): the group as its programs, each under its op's name, and every program a
//! DISTINCT [`SdscOp`] — compared as the typed value it is — written once
//! ([`ktir_superdsc::tape`]). A group is distinct the same way: two groups of the same programs
//! under the same names are one tape group, so the 470 of 1,517 groups a granite-3.1-2b bake used
//! to find already compiled (the rung ladder's repeated projections, each bundle's fused twin) are
//! simply not on the tape twice. The tape crate writes it as typed `static`s ([`Tape::write`]).
//!
//! The models crate names the tape crate as a build-dependency: its build script is compiled
//! against those statics and hands each [`TapeGroup`] to dxp (`scratchy-target-spyre-bake`) —
//! `&'static SdscOp`s, rustc's constants, nothing lowered again. This crate never links dxp: the
//! front's build graph holds no device compiler, so an edit to dxp reruns the compile alone.
//!
//! What the emitted code needs of a compiled group — its `job_bin_ptr` and its device image — is a
//! [`Hole`] in the glue the front renders ([`Tape::hole`]), filled by the models crate.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use scratchy_tensors::dim::Dim;

// The dxp-group descriptor ceiling — ONE const, owned by the leaf crate beside the window-chunk
// split that targets it (re-exported from `lower_subtile_tape_to_superdsc` under this same name
// for the emission's own paths). See its doc in `sdsc_abstract` for 4204's measured pedigree.
use ktir_superdsc::collective::{CollectiveKind, Tp};
use ktir_superdsc::sdsc_abstract::DxGroupCeiling;
pub use ktir_superdsc::tape::{CompiledGroup, Hole, TapeGroup, TapeGroupIx};
use ktir_superdsc::tape::{PROGRAMS_PER_CHUNK, TAPE_SHARDS};

/// The tape as Rust source: the tape crate's file (what the programs, groups and laws share, the
/// holes) and each shard crate's (its programs, its groups and its share of the dims' laws).
pub struct TapeFiles {
    pub tape: String,
    pub shards: [String; TAPE_SHARDS],
}
use ktir_superdsc::wire::{Declared, Dsc, SdscOp, Shared};

/// What the front has written down: each distinct program, op name and group once, in first-met
/// order, and the glue's holes in the order they were minted.
#[derive(Default)]
struct Written {
    programs: HashMap<Hashed<SdscOp>, u32>,
    /// Each distinct descriptor, and each program's, by its index.
    dscs: HashMap<Hashed<Shared<Dsc>>, u32>,
    /// Each descriptor's declared iteration extents, by its index and its dim's position: every
    /// distinct dim a program the descriptor serves declared there. Descriptors are one by number,
    /// so the dims a declared program states are the dims of every program equal to it; which of
    /// several the tape spells is the writer's choice, by spelling ([`Tape::write`]), never the
    /// order the emit's threads met them in.
    dsc_dims: Vec<Vec<Vec<ktir_superdsc::extent::Extent>>>,
    program_dscs: Vec<u32>,
    names: HashMap<String, u32>,
    groups: HashMap<Vec<(u32, u32)>, u32>,
    holes: Vec<Hole>,
    tables: u32,
    /// Each model's facts as types (its dim markers, the glue's `__dims` spelling), by the
    /// model's module name: what the tape's `facts` module holds.
    facts: std::collections::BTreeMap<String, String>,
    /// Each model's spelling of a dim it declares as a type over its facts ([`DimSpeller`]), by the
    /// model's module name.
    spellers: std::collections::BTreeMap<String, DimSpeller>,
}

/// How a model spells one of its dims as a type over its facts (`codegen::dim_type`, the glue's own
/// spelling): the dim, the number the graph evaluated it to, and the graph's number for each bound
/// it names ([`scratchy_subtile::extent::Dims::bounds`]). A bound the graph holds at the model's own
/// value is the model's marker (`facts::<model>::__dims`); one it holds at a workload rung's
/// (`num_tokens`) is that rung's ([`Spelled::rung`]). A dim whose number is neither is spelled as
/// its number.
pub type DimSpeller =
    Box<dyn Fn(&Dim, u32, &std::collections::BTreeMap<String, u32>) -> Spelled + Send + Sync>;

/// A dim spelled as a type, and the workload rung whose bounds it names, if it names any.
pub struct Spelled {
    pub ty: String,
    pub rung: Option<RungFacts>,
}

/// ⭐ A WORKLOAD RUNG'S BOUNDS, AS TYPES: the module `facts::<model>::rungs::<name>` and the
/// markers it holds, one per bound the rung sets apart from the model's config.
pub struct RungFacts {
    pub name: String,
    pub items: String,
}

/// A model, by the name of its module: whose facts a declared dim names.
#[derive(Clone, Copy, Debug)]
pub struct ModelName<'a>(pub &'a str);

/// One dim the producer declared: the model it is of, the dim, the number the graph evaluated it
/// to, and the declaring graph's number for each bound the dim names (the row of
/// [`DimRows::graphs`]). The numbers are part of the row because a dim over a workload bound
/// (`num_tokens`) takes a number per rung.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DimRow {
    model: String,
    dim: Dim,
    n: u32,
    graph: u32,
}

/// ⭐ THE DIMS THE PRODUCER DECLARES, EACH ONCE — keyed by the model they are of and the dim, and
/// numbered in first-met order. A declared extent on a program names its dim by that number
/// ([`ktir_superdsc::extent::DimOf::Named`]), and the tape writes each descriptor's dims through
/// this table as types over the model's facts ([`Tape::write`]).
#[derive(Default)]
pub struct DimTable(Mutex<DimRows>);

#[derive(Default)]
struct DimRows {
    rows: Vec<DimRow>,
    index: HashMap<DimRow, u32>,
    /// The declaring graphs' numbers for the bounds a row's dim names, each set held once.
    graphs: Vec<std::collections::BTreeMap<String, u32>>,
    graph_index: HashMap<Vec<(String, u32)>, u32>,
}

impl DimRows {
    /// `e`'s dim, as the dim it is over the declaring graphs' dims, the model of the dims it
    /// names (`None` for a literal), and the graphs' numbers for the bounds it names. A derivation
    /// is its operation over its operands' dims.
    fn resolve(&self, e: ktir_superdsc::extent::Extent) -> Resolved<'_> {
        use ktir_superdsc::extent::{Derivation, DeriveOp, DimOf};
        match e.dim() {
            DimOf::Lit => (Dim::Lit(u64::from(e.get())), None, Default::default()),
            DimOf::Named(id) => {
                let row = &self.rows[id as usize];
                let bounds = self.graphs[row.graph as usize].clone();
                (row.dim.clone(), Some(row.model.as_str()), bounds)
            }
            DimOf::Derived(id) => {
                let d = Derivation::of(id);
                let (a, b) = d.operands();
                let ((a, ma, mut bounds), (b, mb, more)) = (self.resolve(a), self.resolve(b));
                bounds.extend(more);
                let dim = match d.op {
                    DeriveOp::Mul => {
                        let parts = [a, b].into_iter().flat_map(|p| match p {
                            Dim::Mul(ps) => ps,
                            p => vec![p],
                        });
                        Dim::Mul(parts.collect())
                    }
                    DeriveOp::Div => Dim::Div(Box::new(a), Box::new(b)),
                    DeriveOp::CeilDiv => Dim::CeilDiv(Box::new(a), Box::new(b)),
                    DeriveOp::Min => Dim::Min(Box::new(a), Box::new(b)),
                };
                (dim, ma.or(mb), bounds)
            }
        }
    }
}

/// What [`DimRows::resolve`] makes of an extent.
type Resolved<'a> = (
    Dim,
    Option<&'a str>,
    std::collections::BTreeMap<String, u32>,
);

impl DimTable {
    /// `e`, a dim of `model`'s graph `dims` ([`scratchy_subtile::extent::Dims`]), as the door's
    /// extent: a literal as itself, a graph dim named by this table's number for it.
    pub fn declare(
        &self,
        model: ModelName<'_>,
        dims: &scratchy_subtile::extent::Dims,
        e: ktir_superdsc::extent::Extent,
    ) -> ktir_superdsc::extent::Extent {
        let ktir_superdsc::extent::DimOf::Named(row) = e.dim() else {
            return e;
        };
        let mut t = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let dim = dims.of_row(row);
        let mut named = Vec::new();
        bounds_of(&dim, &mut named);
        let bounds: Vec<(String, u32)> = named
            .into_iter()
            .filter_map(|k| dims.bounds().get(k).map(|&v| (k.to_string(), v)))
            .collect();
        let next_graph = t.graphs.len() as u32;
        let graph = *t.graph_index.entry(bounds.clone()).or_insert(next_graph);
        if graph == next_graph {
            t.graphs.push(bounds.into_iter().collect());
        }
        let row = DimRow {
            model: model.0.to_string(),
            dim,
            n: e.get(),
            graph,
        };
        let next = t.rows.len() as u32;
        let id = *t.index.entry(row.clone()).or_insert(next);
        if id == next {
            t.rows.push(row);
        }
        ktir_superdsc::extent::Extent::named(e.get(), id)
    }
}

/// Every bound `dim` names, into `out`.
fn bounds_of<'d>(dim: &'d Dim, out: &mut Vec<&'d str>) {
    match dim {
        Dim::Lit(_) => {}
        Dim::Bound(name) => {
            if !out.contains(&name.as_str()) {
                out.push(name);
            }
        }
        Dim::Mul(parts) | Dim::Add(parts) => parts.iter().for_each(|p| bounds_of(p, out)),
        Dim::Div(n, d) | Dim::FloorDiv(n, d) | Dim::CeilDiv(n, d) | Dim::Min(n, d) => {
            bounds_of(n, out);
            bounds_of(d, out);
        }
    }
}

/// The build's one [`DimTable`]: every lowering's declarations, whatever model and rung.
pub fn dim_table() -> &'static DimTable {
    static T: std::sync::OnceLock<DimTable> = std::sync::OnceLock::new();
    T.get_or_init(DimTable::default)
}

/// A value and its hash under the tape's hasher, taken before the tape's lock is: the lock then
/// covers the table's probe and insert, never the walk over the value.
struct Hashed<T> {
    hash: u64,
    value: T,
}

impl<T: std::hash::Hash> Hashed<T> {
    fn of(hasher: &std::collections::hash_map::RandomState, value: T) -> Self {
        use std::hash::BuildHasher as _;
        Hashed {
            hash: hasher.hash_one(&value),
            value,
        }
    }
}

impl<T> std::hash::Hash for Hashed<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        h.write_u64(self.hash);
    }
}

impl<T: PartialEq> PartialEq for Hashed<T> {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.value == other.value
    }
}

impl<T: Eq> Eq for Hashed<T> {}

/// ⭐ THE TAPE, AS THE FRONT WRITES IT — one per build process ([`tape`]).
#[derive(Default)]
pub struct Tape {
    /// What hashes the programs and descriptors `written` holds.
    hasher: std::collections::hash_map::RandomState,
    written: Mutex<Written>,
}

impl Tape {
    fn written(&self) -> std::sync::MutexGuard<'_, Written> {
        self.written.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The group of `trips` (each program under its op's name, in launch order) on the tape: the
    /// one already there if a group of these programs under these names is, else this one, each
    /// program written once whatever groups it is in.
    pub fn group(&self, trips: Vec<(String, SdscOp)>) -> TapeGroupIx {
        let trips: Vec<(String, Hashed<SdscOp>, Vec<ktir_superdsc::extent::Extent>)> = trips
            .into_iter()
            .map(|(name, op)| {
                let sizes = op.dscs_.dsc.declared().map(|(_, e)| e).collect();
                (name, Hashed::of(&self.hasher, op), sizes)
            })
            .collect();
        // A program the tape does not hold yet is written down with its descriptor, hashed here,
        // before the lock; one another thread writes down first is the one the tape keeps.
        let held: Vec<bool> = {
            let w = self.written();
            trips
                .iter()
                .map(|(_, op, _)| w.programs.contains_key(op))
                .collect()
        };
        let mut readied: Vec<Option<Hashed<Shared<Dsc>>>> = trips
            .iter()
            .zip(held)
            .map(|((_, op, _), held)| {
                (!held).then(|| Hashed::of(&self.hasher, op.value.dscs_.dsc.clone()))
            })
            .collect();
        let mut w = self.written();
        let mut key = Vec::with_capacity(trips.len());
        for ((name, op, sizes), readied) in trips.into_iter().zip(&mut readied) {
            let n = w.names.len() as u32;
            let name = *w.names.entry(name).or_insert(n);
            let p = w.programs.len() as u32;
            let program = match w.programs.get(&op) {
                Some(&program) => program,
                None => {
                    let dsc = readied
                        .take()
                        .expect("a program the tape did not hold was readied before the lock");
                    let d = w.dscs.len() as u32;
                    let dsc = *w.dscs.entry(dsc).or_insert(d);
                    w.program_dscs.push(dsc);
                    w.programs.insert(op, p);
                    p
                }
            };
            let dsc = w.program_dscs[program as usize] as usize;
            if w.dsc_dims.len() <= dsc {
                w.dsc_dims.resize(dsc + 1, Vec::new());
            }
            let held = &mut w.dsc_dims[dsc];
            if held.len() < sizes.len() {
                held.resize(sizes.len(), Vec::new());
            }
            for (h, d) in held.iter_mut().zip(sizes) {
                if !matches!(d.dim(), ktir_superdsc::extent::DimOf::Lit)
                    && !h.iter().any(|x| x.dim() == d.dim())
                {
                    h.push(d);
                }
            }
            key.push((name, program));
        }
        let g = w.groups.len() as u32;
        TapeGroupIx::new(*w.groups.entry(key).or_insert(g))
    }

    /// The facts of the model whose module is `model`, as the Rust items that spell them: written
    /// once per model into the tape's `facts` module (`facts::<model>::__dims`), so whatever
    /// compiles against the tape names them as types.
    pub fn facts(&self, model: &str, items: String, speller: DimSpeller) {
        let mut w = self.written();
        w.facts.insert(model.to_string(), items);
        w.spellers.insert(model.to_string(), speller);
    }

    /// A new hole in the glue: the number its [`Hole::MARK`] carries.
    pub fn hole(&self, hole: Hole) -> u32 {
        let mut w = self.written();
        w.holes.push(hole);
        (w.holes.len() - 1) as u32
    }

    /// A new image table, for one emission's device images.
    pub fn table(&self) -> u32 {
        let mut w = self.written();
        w.tables += 1;
        w.tables - 1
    }

    /// The tape as Rust files of typed statics: each distinct program in a shard's arrays, each
    /// group in a shard (its programs by index, under their names), and `HOLES`.
    pub fn write(&self) -> TapeFiles {
        use ktir_superdsc::tape::{Interner, Names, TapeWriter};
        use rayon::prelude::*;
        use std::fmt::Write as _;
        let w = self.written();
        let mut out = TapeWriter::default();
        let mut programs: Vec<Option<&SdscOp>> = vec![None; w.programs.len()];
        for (op, &p) in &w.programs {
            programs[p as usize] = Some(&op.value);
        }
        let mut names: Vec<Option<&str>> = vec![None; w.names.len()];
        for (name, &n) in &w.names {
            names[n as usize] = Some(name);
        }
        let mut groups: Vec<Option<&Vec<(u32, u32)>>> = vec![None; w.groups.len()];
        for (trips, &g) in &w.groups {
            groups[g as usize] = Some(trips);
        }
        let groups: Vec<&Vec<(u32, u32)>> = groups
            .into_iter()
            .map(|g| g.expect("every group index is a group"))
            .collect();
        let programs: Vec<&SdscOp> = programs
            .into_iter()
            .map(|p| p.expect("every program index is a program"))
            .collect();
        let names: Vec<&str> = names
            .into_iter()
            .map(|n| n.expect("every name index is a name"))
            .collect();
        let order = Canonical::of(&w, &groups, &programs, &names);
        let mut rest = String::new();
        for (n, &old) in order.names.iter().enumerate() {
            let name = names[old as usize];
            writeln!(rest, "pub const N{n}: &str = {name:?};").expect("a string takes a write");
        }
        let by_index = programs;
        let programs: Vec<&SdscOp> = order
            .programs
            .iter()
            .map(|&old| by_index[old as usize])
            .collect();
        // ⭐ THE PROGRAMS, IN [`TAPE_SHARDS`] FILES OF ARRAYS OF [`PROGRAMS_PER_CHUNK`]: each shard
        // crate compiles one at once with the others (see `ktir_superdsc::tape`). Rendered first:
        // the parts they share land in this crate's items, which every shard names. Each array is
        // spelled at once with the others, its parts provisionally; the parts are then named in
        // the arrays' order, as one writer spelling them in order names them.
        let chunks: Vec<&[u32]> = order.programs.chunks(PROGRAMS_PER_CHUNK).collect();
        let chunks_per_shard = chunks.len().div_ceil(TAPE_SHARDS).max(1);
        let interner = Interner::default();
        let spelled: Vec<Chunk> = chunks
            .par_iter()
            .enumerate()
            .map(|(c, chunk)| {
                Chunk::spell(
                    &by_index,
                    &w.program_dscs,
                    &interner,
                    c % chunks_per_shard,
                    chunk,
                )
            })
            .collect();
        let mut part_names = Names::of(interner);
        for chunk in &spelled {
            part_names.name(&mut out, &chunk.calls);
        }
        // Each descriptor's `static`, by its index, as the programs named it.
        let mut dsc_at: Vec<Option<String>> = vec![None; w.dscs.len()];
        for chunk in &spelled {
            for (d, at) in &chunk.dscs {
                dsc_at[*d as usize].get_or_insert_with(|| {
                    let mut named = String::new();
                    part_names.spell(at, &mut named);
                    named
                });
            }
        }
        let texts: Vec<String> = spelled
            .par_iter()
            .map(|chunk| {
                let mut text = String::with_capacity(chunk.text.len());
                part_names.spell(&chunk.text, &mut text);
                text
            })
            .collect();
        writeln!(
            rest,
            "/// How many of [`PROGRAMS_PER_CHUNK`]-program arrays each shard holds.\n\
             pub const CHUNKS_PER_SHARD: usize = {chunks_per_shard};"
        )
        .expect("a string takes a write");
        // ⭐ EACH DESCRIPTOR'S DIMS, AS TYPES: every dim a descriptor iterates that the producer
        // declared, spelled over its model's facts and its rung's, beside the law that its type's
        // number is the number the device compile reads — rustc proves each symbolic dim equals
        // its number. The laws are most of what rustc spends on the tape, and no item of the tape
        // names them: they are proven in the shards, at once.
        let table = dim_table().0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut rungs: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<String, String>,
        > = std::collections::BTreeMap::new();
        // Each distinct descriptor `static` the programs name, at its first program; their dims
        // spelled at once, then written in that order.
        let mut typed = std::collections::HashSet::new();
        let firsts: Vec<(&SdscOp, usize, String)> = order
            .programs
            .iter()
            .zip(&programs)
            .filter_map(|(&old, &op)| {
                let d = w.program_dscs[old as usize] as usize;
                let at = dsc_at[d]
                    .as_deref()
                    .expect("every program's descriptor is spelled with its program");
                let at = at.trim_start_matches('&');
                typed.insert(at).then(|| (op, d, at.to_string()))
            })
            .collect();
        let (written, table_rows) = (&*w, &*table);
        let spelled_dims: Vec<DscDims> = firsts
            .par_iter()
            .map(|(op, d, _)| {
                let dsc: &Dsc = &op.dscs_.dsc;
                let held = &written.dsc_dims[*d];
                let mut dims = DscDims::default();
                let iterated = dsc.space.dims().as_slice();
                for ((at, number), declared) in dsc.declared().zip(held) {
                    // Of the dims programs equal to this one declared here, the one whose type
                    // spells first: a choice by the dims themselves.
                    let named = declared
                        .iter()
                        .filter_map(|&size| {
                            let (dim, Some(model), bounds) = table_rows.resolve(size) else {
                                return None;
                            };
                            let speller = written
                                .spellers
                                .get(model)
                                .expect("a model that declares dims states its facts");
                            Some((speller(&dim, size.get(), &bounds), model))
                        })
                        .min_by(|(a, _), (b, _)| a.ty.cmp(&b.ty));
                    let (name, ty) = match (at, named) {
                        (_, Some((spelled, model))) => {
                            if let Some(r) = spelled.rung {
                                dims.rungs.push((model, r));
                            }
                            (declared_name(at, iterated), spelled.ty)
                        }
                        // A literal iteration dim is its own number: nothing to prove.
                        (Declared::Dim(_), None) => continue,
                        // A literal block stride is still the block's, not the start law's: its
                        // number as a type, against which the law's step is proven.
                        (Declared::Blocks(_), None) => (
                            declared_name(at, iterated),
                            scratchy_tensors::typed::unsigned_path(u64::from(number.get())),
                        ),
                    };
                    dims.declared.push((at, name, ty));
                }
                dims
            })
            .collect();
        // rustc solves each distinct type once per crate, and the solving is the laws' cost: each
        // distinct type is dealt to a shard in turn, in the order the descriptors first declare
        // it, and every law of a dim of that type is proven there.
        let mut dims_of: [String; TAPE_SHARDS] = Default::default();
        let mut shard_of: HashMap<&str, usize> = HashMap::new();
        for ((_, _, at), dims) in firsts.iter().zip(&spelled_dims) {
            let mut items: [String; TAPE_SHARDS] = Default::default();
            let mut laws: [String; TAPE_SHARDS] = Default::default();
            let mut reads_dims = [false; TAPE_SHARDS];
            for (declared, name, ty) in &dims.declared {
                let next = shard_of.len() % TAPE_SHARDS;
                let shard = *shard_of.entry(ty.as_str()).or_insert(next);
                writeln!(items[shard], "pub type {name} = {ty};").expect("a string takes a write");
                match declared {
                    Declared::Dim(i) => {
                        reads_dims[shard] = true;
                        write!(
                            laws[shard],
                            "assert!(<{name} as ::scratchy_tensors::typed::DimN>::N == d[{i}].size.get());"
                        )
                    }
                    // ⭐ A BLOCK'S STRIDE IS ITS NODE'S START LAW'S STEP: a law that steps the
                    // blocks' dim by anything but the block (an axis read as another) fails the build.
                    // A law no core's slice moves along the dim starts every core at one block.
                    Declared::Blocks(node) => write!(
                        laws[shard],
                        "assert!(match crate::{at}.scheduleTree_.block_step({node}) {{ \
                         Some(s) => s == <{name} as ::scratchy_tensors::typed::DimN>::N as u64, \
                         None => true }});"
                    ),
                }
                .expect("a string takes a write");
            }
            // ⭐ EACH DIM'S TYPE IS ITS DESCRIPTOR'S NUMBER: one law per descriptor and shard,
            // which reads the descriptor's dims once.
            for (((file, items), laws), reads_dims) in
                dims_of.iter_mut().zip(items).zip(laws).zip(reads_dims)
            {
                if !laws.is_empty() {
                    let d = if reads_dims {
                        format!("let d = crate::{at}.space.dims().as_slice(); ")
                    } else {
                        String::new()
                    };
                    writeln!(
                        file,
                        "/// `{at}`'s dims.\npub mod {} {{\n{items}\
                         const _: () = {{ {d}{laws} }};\n}}",
                        at.to_lowercase()
                    )
                    .expect("a string takes a write");
                }
            }
        }
        for dims in spelled_dims {
            for (model, r) in dims.rungs {
                rungs
                    .entry(model.to_string())
                    .or_default()
                    .insert(r.name, r.items);
            }
        }
        drop(table);
        // ⭐ THE BUILD'S FACTS, AS TYPES: each model's dim markers, so the compile names a model's
        // dims as the types the glue's `__dims` spells, not as numbers it is handed, and each
        // workload rung's bounds its descriptors name, as the rung's own markers.
        rest.push_str("/// Each model's facts, as types.\npub mod facts {\n");
        for (model, items) in &w.facts {
            write!(rest, "pub mod {model} {{ pub mod __dims {{ {items} }}")
                .expect("a string takes a write");
            if let Some(rs) = rungs.get(model.as_str()) {
                rest.push_str(" /// Each workload rung's bounds.\npub mod rungs {");
                for (name, items) in rs {
                    write!(rest, " pub mod {name} {{ {items} }}").expect("a string takes a write");
                }
                rest.push_str(" }");
            }
            rest.push_str(" }\n");
        }
        rest.push_str("}\n");
        // ⭐ EACH PROGRAM'S DESCRIPTOR: the device compile reads it, beside the program, in its
        // shard.
        let per_program: Vec<u32> = order
            .programs
            .iter()
            .map(|&old| order.dsc[w.program_dscs[old as usize] as usize])
            .collect();
        // ⭐ EACH GROUP'S TRIPS, ITS OWN `static` IN ITS SHARD, each naming its program by its index:
        // `GROUPS_PER_SHARD` groups to a shard but the last, in order.
        let groups_per_shard = groups.len().div_ceil(TAPE_SHARDS).max(1);
        let group_texts: Vec<String> = order
            .groups
            .par_iter()
            .enumerate()
            .map(|(g, &old)| {
                let trips = groups[old as usize];
                let mut text = format!("static G{g}: [(&str, ProgramIx); {}] = [", trips.len());
                for (i, (n, p)) in trips.iter().enumerate() {
                    if i > 0 {
                        text.push_str(", ");
                    }
                    let (n, p) = (order.name[*n as usize], order.program[*p as usize]);
                    write!(text, "(N{n}, ProgramIx({p}))").expect("a string takes a write");
                }
                text.push_str("];\n");
                text
            })
            .collect();
        writeln!(
            rest,
            "/// How many launch groups each shard holds.\n\
             pub const GROUPS_PER_SHARD: usize = {groups_per_shard};"
        )
        .expect("a string takes a write");
        let shards: [String; TAPE_SHARDS] = std::array::from_fn(|shard| {
            let mine = texts
                .iter()
                .skip(shard * chunks_per_shard)
                .take(chunks_per_shard);
            let count = mine.len();
            let first = (shard * chunks_per_shard * PROGRAMS_PER_CHUNK).min(per_program.len());
            let last = ((shard + 1) * chunks_per_shard * PROGRAMS_PER_CHUNK).min(per_program.len());
            let dims = &dims_of[shard];
            let first_group = (shard * groups_per_shard).min(group_texts.len());
            let last_group = ((shard + 1) * groups_per_shard).min(group_texts.len());
            let mine_groups = &group_texts[first_group..last_group];
            // The shard names what its programs, groups and laws share, in the tape crate, when it
            // has any.
            let shared = if count > 0 || !mine_groups.is_empty() || !dims.is_empty() {
                "use scratchy_target_spyre_tape::*;\n"
            } else {
                ""
            };
            let mut file = String::with_capacity(
                shared.len()
                    + mine.clone().map(String::len).sum::<usize>()
                    + mine_groups.iter().map(String::len).sum::<usize>()
                    + dims.len(),
            );
            file.push_str(shared);
            mine.for_each(|text| file.push_str(text));
            mine_groups.iter().for_each(|text| file.push_str(text));
            file.push_str(
                "/// This shard's programs, each with its descriptor, and its launch groups.\n\
                 pub static SHARD: TapeShard = TapeShard {\nchunks: &[",
            );
            for c in 0..count {
                write!(file, "&P{c}, ").expect("a string takes a write");
            }
            file.push_str("],\ndscs: &[");
            for d in &per_program[first..last] {
                write!(file, "DscIx({d}), ").expect("a string takes a write");
            }
            file.push_str("],\ngroups: &[");
            for g in first_group..last_group {
                write!(file, "TapeGroup {{ trips: &G{g} }}, ").expect("a string takes a write");
            }
            file.push_str("],\n};\n");
            file.push_str(
                "/// This shard's descriptors' declared dims, as types over their model's facts.\n\
                 pub mod dims {\n",
            );
            file.push_str(dims);
            file.push_str("}\n");
            file
        });
        writeln!(
            rest,
            "/// What the emitted code needs of the compiled groups, in the order the glue names it.\n\
             pub static HOLES: [Hole; {}] = [",
            w.holes.len()
        )
        .expect("a string takes a write");
        for h in &w.holes {
            let h = match *h {
                Hole::JobBinPtr { group } => {
                    let group = order.group[group as usize];
                    format!("Hole::JobBinPtr {{ group: {group} }}")
                }
                Hole::Image { group, table } => {
                    let group = order.group[group as usize];
                    format!("Hole::Image {{ group: {group}, table: {table} }}")
                }
                Hole::Images { table } => format!("Hole::Images {{ table: {table} }}"),
            };
            writeln!(rest, "    {h},").expect("a string takes a write");
        }
        rest.push_str("];\n");
        eprintln!(
            "[spyre] the op tape: {} launch group(s) of {} distinct program(s) under {} op name(s), \
             {} hole(s) in the glue",
            groups.len(),
            programs.len(),
            names.len(),
            w.holes.len()
        );
        TapeFiles {
            tape: out.finish(&rest),
            shards,
        }
    }
}

/// One descriptor's declared extents, spelled: each as where its number is read
/// ([`Dsc::declared`]), its name and its type, and the workload rungs the types name, by their
/// model.
#[derive(Default)]
struct DscDims<'m> {
    declared: Vec<(Declared, String, String)>,
    rungs: Vec<(&'m str, RungFacts)>,
}

/// A declared extent's type name in its descriptor's module: an iteration dim by its dim, a node's
/// block stride by its node.
fn declared_name(at: Declared, iterated: &[ktir_superdsc::superdsc_opspec::ItDim]) -> String {
    match at {
        Declared::Dim(i) => format!("{:?}", iterated[i].dim),
        Declared::Blocks(node) => format!("Blocks{node}"),
    }
}

/// One array of a shard's programs, spelled provisionally ([`ktir_superdsc::tape::Interner`]):
/// its text, every shared part it called for in order, and each descriptor's `static` it named, by
/// the descriptor's index.
struct Chunk {
    text: String,
    calls: Vec<u32>,
    dscs: Vec<(u32, String)>,
}

impl Chunk {
    /// Array `c` of its shard: the programs `chunk`, each by its index in `programs` and its
    /// descriptor's in `dscs`, each descriptor spelled once.
    fn spell(
        programs: &[&SdscOp],
        dscs: &[u32],
        interner: &ktir_superdsc::tape::Interner,
        c: usize,
        chunk: &[u32],
    ) -> Self {
        use ktir_superdsc::tape::{TapeWriter, Tokens};
        let mut w = TapeWriter::provisional(interner);
        let mut spelled: HashMap<u32, String> = HashMap::new();
        let mut text = format!("static P{c}: [SdscOp; {}] = [", chunk.len());
        for (i, &p) in chunk.iter().enumerate() {
            if i > 0 {
                text.push_str(", ");
            }
            let op = programs[p as usize];
            op.tokens_with(&mut w, &mut text, |w, text| {
                let at = spelled.entry(dscs[p as usize]).or_insert_with(|| {
                    let mut at = String::new();
                    op.dscs_.dsc.tokens(w, &mut at);
                    at
                });
                text.push_str(at);
            });
        }
        text.push_str("];\n");
        Chunk {
            text,
            calls: w.calls(),
            dscs: spelled.into_iter().collect(),
        }
    }
}

/// ⭐ THE TAPE'S ORDER, A FUNCTION OF WHAT IT HOLDS — the emit's threads write groups, programs,
/// names and descriptors onto the tape in the order they meet them, which is the order of a race.
/// The tape is written in an order of its own: the groups in the order the glue's holes name them
/// (the emission's own order), any group no hole names after them by its trips' names and programs'
/// text; the programs, names and descriptors in the order those groups first name them. Each
/// `Vec` maps a new index to the old (`groups`, `programs`, `names`) or an old index to the new
/// (`group`, `program`, `name`, `dsc`).
struct Canonical {
    groups: Vec<u32>,
    programs: Vec<u32>,
    names: Vec<u32>,
    group: Vec<u32>,
    program: Vec<u32>,
    name: Vec<u32>,
    dsc: Vec<u32>,
}

impl Canonical {
    fn of(w: &Written, groups: &[&Vec<(u32, u32)>], programs: &[&SdscOp], names: &[&str]) -> Self {
        use ktir_superdsc::tape::{TapeWriter, Tokens};
        /// `old` appended to `order` the first time it is met, its new index in `new`.
        fn meet(old: u32, order: &mut Vec<u32>, new: &mut [u32]) {
            if new[old as usize] == u32::MAX {
                new[old as usize] = order.len() as u32;
                order.push(old);
            }
        }
        let mut c = Canonical {
            groups: Vec::with_capacity(groups.len()),
            programs: Vec::with_capacity(programs.len()),
            names: Vec::with_capacity(names.len()),
            group: vec![u32::MAX; groups.len()],
            program: vec![u32::MAX; programs.len()],
            name: vec![u32::MAX; names.len()],
            dsc: vec![u32::MAX; w.dscs.len()],
        };
        for h in &w.holes {
            if let Hole::JobBinPtr { group } | Hole::Image { group, .. } = *h {
                meet(group, &mut c.groups, &mut c.group);
            }
        }
        // A program's text in a writer of its own, so its spelling is its own whatever was met
        // before it.
        let mut unnamed: Vec<(Vec<(&str, String)>, u32)> = Vec::new();
        for (g, trips) in groups.iter().enumerate() {
            if c.group[g] == u32::MAX {
                let key = trips
                    .iter()
                    .map(|&(n, p)| {
                        let mut text = String::new();
                        programs[p as usize].tokens(&mut TapeWriter::default(), &mut text);
                        (names[n as usize], text)
                    })
                    .collect();
                unnamed.push((key, g as u32));
            }
        }
        unnamed.sort();
        for (_, g) in unnamed {
            meet(g, &mut c.groups, &mut c.group);
        }
        for &g in &c.groups.clone() {
            for &(n, p) in groups[g as usize] {
                meet(n, &mut c.names, &mut c.name);
                meet(p, &mut c.programs, &mut c.program);
            }
        }
        let mut dscs = Vec::with_capacity(w.dscs.len());
        for &p in &c.programs {
            meet(w.program_dscs[p as usize], &mut dscs, &mut c.dsc);
        }
        c
    }
}

/// ⭐ WHETHER THERE IS A TAPE IS THE BUILD'S FEATURE, NOT THE HOST'S ENVIRONMENT. A `spyre-hw` build
/// compiles device images, so its front writes every launch group onto the tape; a `spyre-lower`
/// build lowers every rung and compiles none, so it has none — `None`, by `cfg` (a plan-only check
/// never pays compile time: MEASURED, a lowering check of a fresh kernel family once spent 582 s
/// compiling 723 groups nobody would load).
#[cfg(feature = "spyre-hw")]
pub fn tape() -> Option<&'static Tape> {
    static T: std::sync::OnceLock<Tape> = std::sync::OnceLock::new();
    Some(T.get_or_init(Tape::default))
}

/// See the `spyre-hw` [`tape`]: a build without a card compiles no device image.
#[cfg(not(feature = "spyre-hw"))]
pub fn tape() -> Option<&'static Tape> {
    None
}

/// ⛔ THE BAKE BUDGET — the counts a superdsc bake REFUSES past, so a minutes-scale bake stays
/// minutes-scale by structure instead of by nobody having regressed it yet.
///
/// The granite-2b fp8 bake regressed 600 s → 1437 s with no single defect: the emission ladder
/// grew to 33 emit closures (223 bundles, 1004 launch groups, 484 MB staged, 292,410,880 device
/// bytes — probe 2026-10-14, the run the emitter fan-out fixes) and every closure ran on ONE host
/// thread while the 32-wide dxp queue idled underneath. The fan-out fixes the threading; these
/// ceilings are the other half — a bake whose counts blow past the envelope the fan-out was sized
/// against is a BUILD ERROR naming its measured counts, not a bake that silently takes half an
/// hour. That envelope is the POST-rewrite one: the prefill continuation-arm rewrite
/// (`perf/spyre-prefill-512-main`) bakes a WIDER ladder (384/512 rungs plus a 512-row
/// prefix-capable bundle — 2b fp16: 231 bundles, 2052 launch groups, 277 MB device code, 645 s
/// serial on nickm2), so every density below names the leg it was measured on. Three keys, each
/// enforced at the grain where it is decided:
///
/// - PER GROUP (descriptors): `DxGroupCeiling::MAX_DESCRIPTORS` — the leaf crate's one const,
///   re-exported beside the emission it bounds (in `lower_subtile_tape_to_superdsc`) and enforced
///   in that crate's `ktir_groups_via_superdsc`, where the rendered groups exist.
///   A group is the unit dxp compiles, and its cost is SUPERLINEAR in size (8,300 descriptors ≈
///   2.5 h; 4,183 ≈ 57 min ⇒ exponent ≈ 1.4), so one oversized group sets the whole bake's span.
/// - PER BUNDLE (descriptors, trips): `MAX_BUNDLE_DESCRIPTORS` / `MAX_BUNDLE_TRIPS`, enforced in
///   the same function, where `sdsc_ops` is complete. A bundle is the unit the emitter fans out,
///   so the widest bundle is the wave's critical path; TRIPS (Σ `EmittedOp::time`), not
///   descriptors, are what mint/render/dxp-input cost, and a handful of descriptors with a large
///   `time` is indistinguishable from many descriptors unless both are bounded.
/// - PER MODEL AND WORLD (launch groups): `MAX_GROUPS_PER_LAYER` over each world's COMPUTE
///   groups, its collectives' consume groups held exactly to the world's law
///   (`CollectiveKind::consume_groups`) — [`BakeBudget::world_verdict`], at the emit's drain. The dxp
///   floor is total compile cost ÷ the compile's width (one compiler per CPU), so group COUNT is the multiplication lever
///   — a ladder that doubles its rungs doubles the floor, which no parallelism recovers. Scaled
///   per layer because the models in scope span the measured 25 groups/layer (granite-2b, 40
///   layers, 1004 groups) to 73 (gemma-4-12b, 48 layers, 3490 groups): a flat ceiling tight
///   enough to hold the 2b refuses the 12b.
///
/// No wall clock anywhere in the build: time is evidence in the PR body, counts are the law.
/// Moving any of these is a MEASURED decision that names the bake it was measured on, never a
/// silent one — every refusal prints the measured value beside its ceiling, so the move is a
/// one-line edit against a number the build itself reported.
pub struct BakeBudget;

impl BakeBudget {
    /// 16,384 lowered descriptors in ONE bundle. MEASURED envelope: the 2b fp8 bake's widest
    /// bundle is ~2,000 trip-files (fp `c29fb27f2e6c8c85`, 22.7 MB staged, 5 groups — probe
    /// 2026-10-14), while the dense gemma-4-12b runs ~54 bundles whose group dirs total 202,189
    /// descriptor files (2026-10-05) and whose widest bundle carries the 8,300-descriptor mq=32
    /// class-0 fold — which the window-chunk split re-partitions into ≤2,123-descriptor GROUPS
    /// without shrinking the bundle's own total. The prefill continuation-arm rewrite only
    /// shrinks this axis (the 2b's prefix-capable top body dropped to 11 groups), so the
    /// post-rewrite envelope is inside the pre-rewrite one. ⚠️ PROVISIONAL: the full
    /// gemma-4-26b MoE has never been card-baked at merged main, and MoE route/expert/gather
    /// was 72.5% of even tiny26's 29,887 descriptors — its first bake either fits with room or
    /// refuses printing this bundle's measured count, which is the calibration.
    pub const MAX_BUNDLE_DESCRIPTORS: usize = 16_384;

    /// 65,536 trips in ONE bundle (`Σ EmittedOp::time`). Same envelope as
    /// [`Self::MAX_BUNDLE_DESCRIPTORS`] with the time-tiling headroom on top: the 2b's widest
    /// bundle carries ~2,066 trips and the 12b's fold bundle ≥ 8,300. Trips are what the mint,
    /// the ONE shared render, and the dxp-input files each cost — a bundle past this ceiling is
    /// the wave's critical path blowing up, not a slow compile to wait out. Same provisional
    /// status and the same calibration rule as the descriptor ceiling.
    pub const MAX_BUNDLE_TRIPS: u64 = 65_536;

    /// 256 COMPUTE launch groups per MODEL layer, per world, checked once per `#[forward]`
    /// expansion at the drain ([`Self::world_verdict`]). A collective's consume groups are not
    /// counted here: their count is the world's law ([`CollectiveKind::consume_groups`]), held
    /// exact, so a wider world widens them and nothing else.
    /// MEASURED densities: granite-2b 25.1 groups/layer at the probe's fp8 bake (1004 groups /
    /// 40 layers), 51.3 POST-rewrite on the fp16 leg (2052 / 40 — the 384/512 ladder plus the
    /// prefix-capable rung, `perf/spyre-prefill-512-main`), dense gemma-4-12b fp8 72.7
    /// (3490 / 48). The ceiling holds ~5× the post-rewrite 2b's density and ~3.5× the 12b's —
    /// headroom for the rope whole-chunk rewrite to move the 2b again, not room for a ladder
    /// rung to double. The fine chunk ladder is scoped to the ONE family that walks it (a solo
    /// prompt chunk), not every family: an all-families fine ladder refused here at 23,305
    /// groups / 582.6 per layer (measured 2026-11-29) — the refusal that scoped it back — and
    /// the one-family ladder's own bundle count is the bake gate's to measure.
    /// ⚠️ PROVISIONAL: the full gemma-4-26b (30 layers × 128 experts) is
    /// unmeasured; tiny26's MoE routing alone was 46–70% of every bundle, so its density lands
    /// somewhere above the dense models' and its first bake calibrates this the same way — by
    /// refusing with the measured count if it must.
    pub const MAX_GROUPS_PER_LAYER: usize = 256;

    /// ⭐ THE PER-WORLD BUDGET VERDICT — one world's launch groups, as [`WorldGroups`] counted
    /// them, over `layers` model layers. `Err` carries the refusal verbatim.
    ///
    /// - COMPUTE groups: at most [`Self::MAX_GROUPS_PER_LAYER`] per layer — the dxp-compile
    ///   lever the budget guards, the same in every world.
    /// - COLLECTIVE groups, per kind: EXACTLY the kind's law over the collectives the world
    ///   carries ([`CollectiveKind::consume_groups`], the law the lowering emits by). A world of
    ///   `W` ranks lowers an all-reduce to `W · log2(W)` consume groups, a gather to `W`, and a
    ///   reduce-scatter to `W`, so tp-8's collectives are 3× tp-4's per all-reduce by law, not
    ///   by growth — and any group past (or short of) the law is a lowering that split or
    ///   dropped a consume.
    pub fn world_verdict<T: Tp>(
        model: &str,
        layers: usize,
        groups: &WorldGroups<T>,
    ) -> Result<(), String> {
        let per_layer = Self::MAX_GROUPS_PER_LAYER;
        let ceiling = layers * per_layer;
        let compute = groups.compute;
        if compute > ceiling {
            return Err(format!(
                "{model}: {compute} compute launch group(s) in the {}-rank world across \
                 {layers} layer(s) is PAST THE BAKE BUDGET of {per_layer} groups per layer \
                 ({ceiling} total). Group count is the dxp floor's multiplication lever — a \
                 ladder this wide is a bake that grew, not one a wider queue absorbs. Moving the \
                 budget is a measured decision that names the bake; this refusal is the \
                 measurement.",
                T::RANKS,
            ));
        }
        for kind in [
            CollectiveKind::AllReduce,
            CollectiveKind::AllGather,
            CollectiveKind::ReduceScatter,
        ] {
            let CollectiveGroups {
                collectives,
                groups: found,
            } = groups.of(kind);
            let law = kind.consume_groups::<T>() as usize;
            let declared = collectives * law;
            if found != declared {
                return Err(format!(
                    "{model}: the {}-rank world's {collectives} {kind:?} collective(s) lowered \
                     to {found} consume group(s), where the world's law is {law} per \
                     collective ({declared} total). A consume is one launch group per (rank, \
                     exchange) — a count off the law is a consume split across groups or \
                     dropped, not a wider world.",
                    T::RANKS,
                ));
            }
        }
        Ok(())
    }

    /// The per-BUNDLE budget verdict — `Err` carries the refusal verbatim, for
    /// `ktir_groups_via_superdsc` to return as the bundle's `Err` (fatal at a primary body,
    /// the documented rung-skip on a ladder rung). `trips` is `Σ EmittedOp::time` over the
    /// bundle's minted ops; `descriptors` is their count.
    ///
    /// ⛔ `>`, NOT `>=`: the granite-8b fp8 baseline's own largest group sits AT the group
    /// ceiling below and its accepted bake must keep passing — a boundary bundle is lawful,
    /// a past-boundary one is the blow-up. Same law here.
    pub fn bundle_verdict(fp: &str, descriptors: usize, trips: u64) -> Result<(), String> {
        if descriptors > Self::MAX_BUNDLE_DESCRIPTORS || trips > Self::MAX_BUNDLE_TRIPS {
            return Err(format!(
                "{fp}: {descriptors} lowered descriptor(s) over {trips} trip(s) is PAST THE BAKE \
                 BUDGET of {} descriptors / {} trips per bundle. A bundle is the unit the \
                 emitter runs concurrently, so this is the bake's critical path blowing up — \
                 not a slow compile to wait out. Moving the budget is a measured decision that \
                 names the bake; this refusal is the measurement.",
                Self::MAX_BUNDLE_DESCRIPTORS,
                Self::MAX_BUNDLE_TRIPS,
            ));
        }
        Ok(())
    }

    /// The per-GROUP verdict — the bake-side oversized-dxp-group guard the leaf crate's
    /// `DxGroupCeiling` doc promises for `ktir_groups_via_superdsc`. `descriptors` is the
    /// group's rendered trip count (one `sdsc_{li}.json` per trip). `Err` carries the refusal
    /// verbatim.
    ///
    /// ⛔ `>`, NOT `>=` — 4204 IS the granite-8b baseline's largest measured group: the accepted
    /// bake must keep passing at exactly the ceiling.
    pub fn group_verdict(fp: &str, group: u32, descriptors: usize) -> Result<(), String> {
        if descriptors > DxGroupCeiling::MAX_DESCRIPTORS {
            return Err(format!(
                "{fp}: launch group {group} carries {descriptors} descriptor(s), PAST THE \
                 DXP-GROUP CEILING of {}. Group cost is superlinear in size — this is the \
                 multi-hour compile that looks like a hang — and the gathered-fold window \
                 split should have kept every fold under the ceiling, so a group this large \
                 is a non-fold kind the split cannot touch or a split that stopped short. \
                 Moving the ceiling is a measured decision that names the bake; this refusal \
                 is the measurement.",
                DxGroupCeiling::MAX_DESCRIPTORS,
            ));
        }
        Ok(())
    }
}

/// One collective kind's share of a world's launch groups: how many collectives the groups carry
/// (each opens with exactly one consume, [`TpConsume::opens`]) and how many consume groups.
///
/// [`TpConsume::opens`]: ktir_superdsc::collective::TpConsume::opens
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollectiveGroups {
    pub collectives: usize,
    pub groups: usize,
}

/// ⭐ ONE WORLD'S BAKED LAUNCH GROUPS, BY KIND — the world in the type, so the budget reads its
/// collectives' law off `T` and two worlds' counts cannot be summed into one.
/// [`BakeBudget::world_verdict`] holds it to the budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldGroups<T: Tp> {
    /// Every group that is no collective's consume.
    pub compute: usize,
    all_reduce: CollectiveGroups,
    all_gather: CollectiveGroups,
    reduce_scatter: CollectiveGroups,
    world: std::marker::PhantomData<T>,
}

impl<T: Tp> Default for WorldGroups<T> {
    fn default() -> Self {
        Self {
            compute: 0,
            all_reduce: CollectiveGroups::default(),
            all_gather: CollectiveGroups::default(),
            reduce_scatter: CollectiveGroups::default(),
            world: std::marker::PhantomData,
        }
    }
}

impl<T: Tp> WorldGroups<T> {
    /// Count one launch group: a collective's consume iff it carries one.
    pub fn count(&mut self, group: &crate::bundle_code::LaunchGroup<'_, T>) {
        match group.kv.tp {
            None => self.compute += 1,
            Some(consume) => {
                let kind = self.of_mut(consume.exchange.kind());
                kind.groups += 1;
                kind.collectives += usize::from(consume.opens());
            }
        }
    }

    /// `kind`'s collectives and consume groups.
    pub fn of(&self, kind: CollectiveKind) -> CollectiveGroups {
        match kind {
            CollectiveKind::AllReduce => self.all_reduce,
            CollectiveKind::AllGather => self.all_gather,
            CollectiveKind::ReduceScatter => self.reduce_scatter,
        }
    }

    fn of_mut(&mut self, kind: CollectiveKind) -> &mut CollectiveGroups {
        match kind {
            CollectiveKind::AllReduce => &mut self.all_reduce,
            CollectiveKind::AllGather => &mut self.all_gather,
            CollectiveKind::ReduceScatter => &mut self.reduce_scatter,
        }
    }

    /// Every consume group, of every kind.
    pub fn collective(&self) -> usize {
        self.all_reduce.groups + self.all_gather.groups + self.reduce_scatter.groups
    }

    /// Every launch group.
    pub fn total(&self) -> usize {
        self.compute + self.collective()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dim one model declares from two graphs is one row of the table; the same dim of another
    /// model, or at another number (another rung's `num_tokens`), is a row of its own; a literal
    /// stays a literal.
    #[test]
    fn a_declared_dim_is_numbered_once_per_model_dim_and_number() {
        use ktir_superdsc::extent::{DimOf, Extent};
        let table = DimTable::default();
        let of = |e: scratchy_subtile::extent::Extent| {
            Extent::named(e.len(), e.dim().row().expect("a bound is a row"))
        };
        let (mut g1, mut g2) = (
            scratchy_subtile::extent::Dims::default(),
            scratchy_subtile::extent::Dims::default(),
        );
        let _ = g2.extent(Dim::Bound("intermediate_size".into()), 8192);
        let h1 = of(g1.extent(Dim::Bound("hidden_size".into()), 2048));
        let h2 = of(g2.extent(Dim::Bound("hidden_size".into()), 2048));
        let t1 = of(g1.extent(Dim::Bound("num_tokens".into()), 1));
        let mut g3 = scratchy_subtile::extent::Dims::default();
        let t4 = of(g3.extent(Dim::Bound("num_tokens".into()), 4));
        let id = |e: Extent| match e.dim() {
            DimOf::Named(id) => id,
            DimOf::Lit | DimOf::Derived(_) => panic!("a declared bound is named"),
        };
        let a = ModelName("a");
        let first = id(table.declare(a, &g1, h1));
        assert_eq!(first, id(table.declare(a, &g2, h2)));
        assert_ne!(first, id(table.declare(ModelName("b"), &g1, h1)));
        assert_ne!(id(table.declare(a, &g1, t1)), id(table.declare(a, &g3, t4)));
        assert!(matches!(
            table.declare(a, &g1, Extent::lit(64)).dim(),
            DimOf::Lit
        ));
    }

    /// ⛔ THE GROUP BOUNDARY IS `>`, NOT `>=` — 4204 IS the granite-8b fp8 baseline's own largest
    /// measured group, the very bake `DxGroupCeiling::MAX_DESCRIPTORS` was calibrated on, so a
    /// group AT the ceiling is an accepted bake and refusing it would break the constant's own
    /// pedigree. One past it refuses, naming the bundle, the group, and both counts — the
    /// refusal IS the calibration measurement for whoever moves the constant next.
    #[test]
    fn a_group_at_the_ceiling_passes_and_one_past_it_refuses_naming_both() {
        let at = DxGroupCeiling::MAX_DESCRIPTORS;
        assert!(
            BakeBudget::group_verdict("4f460f8b68a6c85a", 1, at).is_ok(),
            "the granite-8b baseline's own largest group is lawful at exactly the ceiling"
        );
        let err = BakeBudget::group_verdict("4f460f8b68a6c85a", 1, at + 1).unwrap_err();
        assert!(
            err.contains("4f460f8b68a6c85a"),
            "must name the bundle: {err}"
        );
        assert!(err.contains("launch group 1"), "must name the group: {err}");
        assert!(
            err.contains(&format!("carries {} descriptor(s)", at + 1)),
            "must name the measured count: {err}"
        );
        assert!(
            err.contains(&format!("of {at}")),
            "must name the ceiling: {err}"
        );
    }

    /// Same law on the per-BUNDLE axes: a bundle at BOTH ceilings is lawful (the measured
    /// envelope — the 2b's widest at ~2,066 trips, the 12b's fold bundle at ≥ 8,300 — sits well
    /// inside), one past EITHER axis refuses naming the bundle, the measured counts, and the
    /// ceilings it blew past.
    #[test]
    fn a_bundle_at_the_budget_passes_and_one_past_either_axis_refuses() {
        assert!(
            BakeBudget::bundle_verdict(
                "c29fb27f2e6c8c85",
                BakeBudget::MAX_BUNDLE_DESCRIPTORS,
                BakeBudget::MAX_BUNDLE_TRIPS,
            )
            .is_ok()
        );

        let err = BakeBudget::bundle_verdict(
            "c29fb27f2e6c8c85",
            BakeBudget::MAX_BUNDLE_DESCRIPTORS + 1,
            2_066,
        )
        .unwrap_err();
        assert!(
            err.contains("c29fb27f2e6c8c85"),
            "must name the bundle: {err}"
        );
        assert!(
            err.contains(&format!(
                "{} lowered descriptor(s) over 2066 trip(s)",
                BakeBudget::MAX_BUNDLE_DESCRIPTORS + 1
            )),
            "must name the measured counts: {err}"
        );
        assert!(
            err.contains(&format!(
                "of {} descriptors / {} trips per bundle",
                BakeBudget::MAX_BUNDLE_DESCRIPTORS,
                BakeBudget::MAX_BUNDLE_TRIPS
            )),
            "must name the ceilings: {err}"
        );

        let err =
            BakeBudget::bundle_verdict("c29fb27f2e6c8c85", 12, BakeBudget::MAX_BUNDLE_TRIPS + 1)
                .unwrap_err();
        assert!(
            err.contains(&format!(
                "over {} trip(s)",
                BakeBudget::MAX_BUNDLE_TRIPS + 1
            )),
            "the trips axis refuses on its own: {err}"
        );
    }
}
