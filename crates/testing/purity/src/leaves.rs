//! The metric's tree: 14 components, each a set of leaves. A leaf is one meter in one unit.
//!
//! Every clause the purity skill tags (`[P3.e]` in `.claude/skills/scratchy-purity-audit/SKILL.md`)
//! is named by at least one leaf here, or listed in [`BLIND`] with why nothing meters it yet. The
//! blind clauses of a component are that component's blind-spot leaf, pinned like any other, so
//! the count of unmetered clauses can only fall.

/// The score's components: the skill's twelve rules, and host allocs and copies.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Component {
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    P8,
    P9,
    P10,
    P11,
    P12,
    Allocs,
    Copies,
}

impl Component {
    /// All 14, in report order.
    pub const ALL: [Component; 14] = [
        Component::P1,
        Component::P2,
        Component::P3,
        Component::P4,
        Component::P5,
        Component::P6,
        Component::P7,
        Component::P8,
        Component::P9,
        Component::P10,
        Component::P11,
        Component::P12,
        Component::Allocs,
        Component::Copies,
    ];

    /// The component's name, as the skill and the report write it.
    pub const fn name(self) -> &'static str {
        match self {
            Component::P1 => "P1 everything is a constant",
            Component::P2 => "P2 constants reach kernels as kernel constants",
            Component::P3 => "P3 an invariant is stated once",
            Component::P4 => "P4 no runtime refusals",
            Component::P5 => "P5 newtypes, no raw scalars",
            Component::P6 => "P6 const generics, never demoted",
            Component::P7 => "P7 a derived ladder, no per-model hacks",
            Component::P8 => "P8 target surface is opcode lowering only",
            Component::P9 => "P9 the device is a type",
            Component::P10 => "P10 one source of truth",
            Component::P11 => "P11 lock and comment hygiene",
            Component::P12 => "P12 proper tests",
            Component::Allocs => "Allocs allocations per step",
            Component::Copies => "Copies copies per step",
        }
    }

    /// The name's first word, which a clause's tag starts with: `P3`, `Allocs`.
    pub fn tag(self) -> &'static str {
        let name = self.name();
        name.split(' ').next().unwrap_or(name)
    }

    /// The short name a blind-spot leaf's file carries.
    pub const fn slug(self) -> &'static str {
        match self {
            Component::P1 => "p1",
            Component::P2 => "p2",
            Component::P3 => "p3",
            Component::P4 => "p4",
            Component::P5 => "p5",
            Component::P6 => "p6",
            Component::P7 => "p7",
            Component::P8 => "p8",
            Component::P9 => "p9",
            Component::P10 => "p10",
            Component::P11 => "p11",
            Component::P12 => "p12",
            Component::Allocs => "allocs",
            Component::Copies => "copies",
        }
    }
}

/// Which code a leaf reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scope {
    /// Library code only: not under `tests`/`benches`/`examples`, not `#[test]`/`#[cfg(test)]`.
    Library,
    /// Every file, tests included.
    All,
}

/// One meter.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Leaf {
    P1ValidateCalls,
    P2KernelScalarArgs,
    P2KernelNumericConstants,
    P3MirrorComments,
    P3RestatingExpects,
    P3Unreachable,
    P3DebugAsserts,
    P4RefusalVariants,
    P4BailAnyhow,
    P4StringErrors,
    P4KernelShapeErrors,
    P5RawScalarApi,
    P5PubNewtype,
    P5FloatBits,
    P5StrTables,
    P5BoolParams,
    P6LawAsserts,
    P6ValueDoors,
    P7ModelNameLiterals,
    P7Overrides,
    P8TargetMaterial,
    P8EnvNames,
    P9RuntimeDeviceProfile,
    P9ClassicMtl3,
    P10DuplicateFns,
    P11Allows,
    P11LintsTableAllows,
    P11EscapeHatch,
    P11HistoryComments,
    P11TmpPaths,
    P11IgnoredTests,
    P12CompileFailWithoutCode,
    CopiesTapeMoves,
    /// A component's unmetered clauses.
    Blind(Component),
}

/// What reads a file for a leaf's meter: the files a reader reads are the files the leaf is
/// scored over.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Reader {
    /// Every Rust file (`rust::scan`).
    Rust,
    /// The Rust files of the #1094 crates ([`crate::ratchet::reads`]).
    Ratchet,
    /// The Rust files of the neutral zones outside every target's crate ([`crate::neutral::reads`]).
    NeutralSource,
    /// The root workspace's package manifests, as `cargo metadata` lists them.
    Workspace,
    /// Every kernel source.
    Kernel,
    /// Every `Cargo.toml`.
    Manifest,
    /// Every model config's `*.overrides.json`.
    Overrides,
}

/// How a leaf is measured.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Meter {
    /// This crate counts the sites, in the files its readers read.
    Counted(Scope, &'static [Reader]),
    /// A target's test counts the sites and pins them in this golden (from the repository root),
    /// one `<model>  <commands> <kernel>:<moves> …` line per baked model; the leaf reads the golden,
    /// which is its pin. Each model's tapes are one unit, scored by the share of its commands that
    /// compute.
    Golden(&'static str),
    /// The component's blind clauses, from [`BLIND`].
    Blind,
}

impl Leaf {
    /// Every leaf, blind-spot leaves last.
    pub const ALL: [Leaf; 47] = [
        Leaf::P1ValidateCalls,
        Leaf::P2KernelScalarArgs,
        Leaf::P2KernelNumericConstants,
        Leaf::P3MirrorComments,
        Leaf::P3RestatingExpects,
        Leaf::P3Unreachable,
        Leaf::P3DebugAsserts,
        Leaf::P4RefusalVariants,
        Leaf::P4BailAnyhow,
        Leaf::P4StringErrors,
        Leaf::P4KernelShapeErrors,
        Leaf::P5RawScalarApi,
        Leaf::P5PubNewtype,
        Leaf::P5FloatBits,
        Leaf::P5StrTables,
        Leaf::P5BoolParams,
        Leaf::P6LawAsserts,
        Leaf::P6ValueDoors,
        Leaf::P7ModelNameLiterals,
        Leaf::P7Overrides,
        Leaf::P8TargetMaterial,
        Leaf::P8EnvNames,
        Leaf::P9RuntimeDeviceProfile,
        Leaf::P9ClassicMtl3,
        Leaf::P10DuplicateFns,
        Leaf::P11Allows,
        Leaf::P11LintsTableAllows,
        Leaf::P11EscapeHatch,
        Leaf::P11HistoryComments,
        Leaf::P11TmpPaths,
        Leaf::P11IgnoredTests,
        Leaf::P12CompileFailWithoutCode,
        Leaf::CopiesTapeMoves,
        Leaf::Blind(Component::P1),
        Leaf::Blind(Component::P2),
        Leaf::Blind(Component::P3),
        Leaf::Blind(Component::P4),
        Leaf::Blind(Component::P5),
        Leaf::Blind(Component::P6),
        Leaf::Blind(Component::P7),
        Leaf::Blind(Component::P8),
        Leaf::Blind(Component::P9),
        Leaf::Blind(Component::P10),
        Leaf::Blind(Component::P11),
        Leaf::Blind(Component::P12),
        Leaf::Blind(Component::Allocs),
        Leaf::Blind(Component::Copies),
    ];

    /// The leaf's facts: its component, the skill clauses it meters, its pin file's stem, how it is
    /// measured, and what one site is.
    pub const fn spec(self) -> Spec {
        use Component as C;
        use Reader as R;
        use Scope::{All, Library};
        let (component, letters, stem, meter, site): (C, &[char], &str, Meter, &str) = match self {
            Leaf::P1ValidateCalls => (
                C::P1,
                &['d'],
                "p1-validate-calls",
                Meter::Counted(Library, &[R::Rust]),
                "a `.validate()` call",
            ),
            Leaf::P2KernelScalarArgs => (
                C::P2,
                &['a'],
                "p2-kernel-scalar-args",
                Meter::Counted(All, &[R::Kernel]),
                "a kernel's `constant T&` scalar argument, read at run time",
            ),
            Leaf::P2KernelNumericConstants => (
                C::P2,
                &['e'],
                "p2-kernel-numeric-constants",
                Meter::Counted(All, &[R::Kernel]),
                "a number written into a kernel source (`#define` or `constexpr`)",
            ),
            Leaf::P3MirrorComments => (
                C::P3,
                &['b'],
                "p3-mirror-comments",
                Meter::Counted(Library, &[R::Rust]),
                "a comment saying the code restates a rule checked elsewhere",
            ),
            Leaf::P3RestatingExpects => (
                C::P3,
                &['e'],
                "p3-restating-expects",
                Meter::Counted(Library, &[R::Rust]),
                "an `.expect(\"…\")` whose message says the fact was already established",
            ),
            Leaf::P3Unreachable => (
                C::P3,
                &['e'],
                "p3-unreachable",
                Meter::Counted(Library, &[R::Rust]),
                "an `unreachable!`",
            ),
            Leaf::P3DebugAsserts => (
                C::P3,
                &['e'],
                "p3-debug-asserts",
                Meter::Counted(Library, &[R::Rust]),
                "a `debug_assert*!`",
            ),
            Leaf::P4RefusalVariants => (
                C::P4,
                &['e'],
                "p4-refusal-variants",
                Meter::Counted(Library, &[R::Rust]),
                "a variant of an `*Error`/`*Refusal` enum carrying no other error",
            ),
            Leaf::P4BailAnyhow => (
                C::P4,
                &['a'],
                "p4-bail-anyhow",
                Meter::Counted(Library, &[R::Rust]),
                "a `bail!`, `anyhow!`, `todo!`, `unimplemented!`, or a `panic!` calling something unsupported",
            ),
            Leaf::P4StringErrors => (
                C::P4,
                &['f'],
                "p4-string-errors",
                Meter::Counted(Library, &[R::Rust]),
                "a fn returning `Result<_, String>` or `Result<_, &str>`",
            ),
            Leaf::P4KernelShapeErrors => (
                C::P4,
                &['a'],
                "p4-kernel-shape-errors",
                Meter::Counted(All, &[R::Kernel]),
                "an `ERR_SHAPE` in a kernel source",
            ),
            Leaf::P5RawScalarApi => (
                C::P5,
                &['a'],
                "p5-raw-scalar-api",
                Meter::Counted(Library, &[R::Rust]),
                "a raw integer or float crossing a `pub` fn or a `pub` field",
            ),
            Leaf::P5PubNewtype => (
                C::P5,
                &['b'],
                "p5-pub-newtype",
                Meter::Counted(Library, &[R::Rust]),
                "a one-field tuple struct whose field is visible outside it",
            ),
            Leaf::P5FloatBits => (
                C::P5,
                &['c'],
                "p5-float-bits",
                Meter::Counted(Library, &[R::Rust]),
                "a `*_bits: u32|u64` field",
            ),
            Leaf::P5StrTables => (
                C::P5,
                &['e'],
                "p5-str-tables",
                Meter::Counted(Library, &[R::Rust]),
                "a `const`/`static` table of `&str`",
            ),
            Leaf::P5BoolParams => (
                C::P5,
                &['f'],
                "p5-bool-params",
                Meter::Counted(Library, &[R::Rust]),
                "a `bool` parameter",
            ),
            Leaf::P6LawAsserts => (
                C::P6,
                &['c'],
                "p6-law-asserts",
                Meter::Counted(Library, &[R::Ratchet]),
                "an assert or panic in a `fn new` body (#1094)",
            ),
            Leaf::P6ValueDoors => (
                C::P6,
                &['c'],
                "p6-value-doors",
                Meter::Counted(Library, &[R::Ratchet]),
                "a value constructor beside a typed one, or a value→const match arm (#1094)",
            ),
            Leaf::P7ModelNameLiterals => (
                C::P7,
                &['a'],
                "p7-model-name-literals",
                Meter::Counted(Library, &[R::Rust]),
                "an arch, model-type or stem name compared, matched or searched for",
            ),
            Leaf::P7Overrides => (
                C::P7,
                &['b'],
                "p7-overrides",
                Meter::Counted(All, &[R::Overrides]),
                "a hand entry in a model's `*.overrides.json`",
            ),
            Leaf::P8TargetMaterial => (
                C::P8,
                &['d'],
                "p8-target-material",
                Meter::Counted(All, &[R::NeutralSource, R::Workspace]),
                "target material outside the target homes: a target `cfg` or name in neutral source, a neutral crate's target feature or dependency, a target's crate outside its home",
            ),
            Leaf::P8EnvNames => (
                C::P8,
                &['f'],
                "p8-env-names",
                Meter::Counted(Library, &[R::Rust]),
                "a `SCRATCHY_*` name in library code",
            ),
            Leaf::P9RuntimeDeviceProfile => (
                C::P9,
                &['a'],
                "p9-runtime-device-profile",
                Meter::Counted(Library, &[R::Rust]),
                "a field of `MetalTargetProfile` or a variant of `GenClass` (the skill's named P9 debt)",
            ),
            Leaf::P9ClassicMtl3 => (
                C::P9,
                &['c'],
                "p9-classic-mtl3",
                Meter::Counted(All, &[R::Rust]),
                "a classic Metal 3 call: `.commandBuffer()`, `computeCommandEncoderWithDispatchType` or `memoryBarrierWithScope`",
            ),
            Leaf::P10DuplicateFns => (
                C::P10,
                &['a'],
                "p10-duplicate-fns",
                Meter::Counted(Library, &[R::Rust]),
                "a fn body that is token-for-token another's (`DUPLICATE_MIN_TOKENS` or more)",
            ),
            Leaf::P11Allows => (
                C::P11,
                &['a'],
                "p11-allows",
                Meter::Counted(All, &[R::Rust]),
                "an `#[allow]`, `#[expect]` or `cfg_attr(…, allow(…))`",
            ),
            Leaf::P11LintsTableAllows => (
                C::P11,
                &['a'],
                "p11-lints-table-allows",
                Meter::Counted(All, &[R::Manifest]),
                "a `[lints]` entry at `allow`",
            ),
            Leaf::P11EscapeHatch => (
                C::P11,
                &['b'],
                "p11-escape-hatch",
                Meter::Counted(Library, &[R::Rust]),
                "a fn named `from_untyped`, `conflated_with_*` or `*_unchecked`",
            ),
            Leaf::P11HistoryComments => (
                C::P11,
                &['d'],
                "p11-history-comments",
                Meter::Counted(All, &[R::Rust, R::Kernel, R::Manifest]),
                "a comment narrating history",
            ),
            Leaf::P11TmpPaths => (
                C::P11,
                &['d'],
                "p11-tmp-paths",
                Meter::Counted(All, &[R::Rust, R::Kernel, R::Manifest]),
                "a `/tmp/` path in a comment",
            ),
            Leaf::P11IgnoredTests => (
                C::P11,
                &['c'],
                "p11-ignored-tests",
                Meter::Counted(All, &[R::Rust]),
                "an `#[ignore]`d test",
            ),
            Leaf::CopiesTapeMoves => (
                C::Copies,
                &['a'],
                "copies-tape-moves",
                Meter::Golden("backends/metal/crates/models/tape_moves.txt"),
                "a command of a baked tape whose kernel only moves values (`KernelWork::Moves`)",
            ),
            Leaf::P12CompileFailWithoutCode => (
                C::P12,
                &['b'],
                "p12-compile-fail-without-code",
                Meter::Counted(All, &[R::Rust]),
                "a `compile_fail` doctest naming no error code",
            ),
            Leaf::Blind(c) => (
                c,
                &[],
                c.slug(),
                Meter::Blind,
                "a clause nothing meters yet",
            ),
        };
        Spec {
            component,
            letters,
            stem,
            meter,
            site,
        }
    }

    /// The pin file's name: `debt/<stem>.txt`, a blind-spot leaf's under `debt/blind-<slug>.txt`.
    /// Whether `debt/` pins the leaf: a [`Meter::Golden`] leaf's golden is its pin.
    pub fn pinned_here(self) -> bool {
        !matches!(self.spec().meter, Meter::Golden(_))
    }

    pub fn file_name(self) -> String {
        match self {
            Leaf::Blind(c) => format!("blind-{}.txt", c.slug()),
            _ => format!("{}.txt", self.spec().stem),
        }
    }
}

/// A leaf's facts, from [`Leaf::spec`].
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub component: Component,
    /// The letters of the component's clauses the leaf meters.
    pub letters: &'static [char],
    pub stem: &'static str,
    pub meter: Meter,
    pub site: &'static str,
}

impl Spec {
    /// The clauses the leaf meters, each of its own component.
    pub fn clauses(self) -> impl Iterator<Item = Clause> {
        let component = self.component;
        self.letters.iter().map(move |l| Clause::new(component, *l))
    }
}

/// One clause: its component and its letter. The skill tags its own `[P3.e]`; Allocs and Copies,
/// which no rule of the skill covers, letter theirs in [`BLIND`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Clause {
    pub component: Component,
    pub letter: char,
}

impl Clause {
    pub const fn new(component: Component, letter: char) -> Self {
        Self { component, letter }
    }
}

impl std::fmt::Display for Clause {
    /// The tag, `P3.e` or `Allocs.a`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}", self.component.tag(), self.letter)
    }
}

/// A clause nothing meters yet, and why.
#[derive(Clone, Copy, Debug)]
pub struct Blind {
    pub clause: Clause,
    pub why: &'static str,
}

/// The clauses nothing meters yet. A clause leaves this table when a leaf meters it.
pub const BLIND: &[Blind] = &[
    Blind {
        clause: Clause::new(Component::P1, 'a'),
        why: "a rung fact re-derived from live data is a dataflow fact; needs the tape types (a `TapeFact` marker)",
    },
    Blind {
        clause: Clause::new(Component::P1, 'b'),
        why: "load-time measuring and runtime analysis need the call graph",
    },
    Blind {
        clause: Clause::new(Component::P1, 'c'),
        why: "a kernel chosen in the player needs the tape types",
    },
    Blind {
        clause: Clause::new(Component::P1, 'e'),
        why: "a size recomputed at play time needs the tape types",
    },
    Blind {
        clause: Clause::new(Component::P2, 'b'),
        why: "hand-picked instantiations need the instantiation sets beside the shapes",
    },
    Blind {
        clause: Clause::new(Component::P2, 'c'),
        why: "a constant table indexed at run time needs the index's provenance",
    },
    Blind {
        clause: Clause::new(Component::P2, 'd'),
        why: "a grid read of a known value needs the binding's provenance",
    },
    Blind {
        clause: Clause::new(Component::P3, 'a'),
        why: "the same predicate in two layers needs predicate matching across files",
    },
    Blind {
        clause: Clause::new(Component::P3, 'c'),
        why: "a re-validation needs to know what was validated",
    },
    Blind {
        clause: Clause::new(Component::P3, 'd'),
        why: "an `if` re-establishing an invariant needs the invariant",
    },
    Blind {
        clause: Clause::new(Component::P3, 'f'),
        why: "paired `Option`s need to know which must agree",
    },
    Blind {
        clause: Clause::new(Component::P3, 'g'),
        why: "a variant-dependent field meaning is read from docs",
    },
    Blind {
        clause: Clause::new(Component::P3, 'h'),
        why: "\"None on every other step\" is read from docs",
    },
    Blind {
        clause: Clause::new(Component::P4, 'b'),
        why: "a 4xx for a missing capability needs the serving routes' types",
    },
    Blind {
        clause: Clause::new(Component::P4, 'c'),
        why: "a device gate is a refusal variant not yet told apart from the rest",
    },
    Blind {
        clause: Clause::new(Component::P4, 'd'),
        why: "an artifact cross-check needs to know the artifacts were built together",
    },
    Blind {
        clause: Clause::new(Component::P5, 'd'),
        why: "a sentinel value needs the value's meaning",
    },
    Blind {
        clause: Clause::new(Component::P6, 'a'),
        why: "a fact knowable at compile time needs its provenance",
    },
    Blind {
        clause: Clause::new(Component::P6, 'b'),
        why: "the deletion test needs a compile per parameter",
    },
    Blind {
        clause: Clause::new(Component::P6, 'd'),
        why: "the two-sided lockdown needs the tape's extents",
    },
    Blind {
        clause: Clause::new(Component::P6, 'e'),
        why: "a demotion needs the base's typed facts beside the head's",
    },
    Blind {
        clause: Clause::new(Component::P6, 'f'),
        why: "a law's message naming its numbers is read from the law",
    },
    Blind {
        clause: Clause::new(Component::P6, 'g'),
        why: "a per-model design's cost is a build measurement",
    },
    Blind {
        clause: Clause::new(Component::P7, 'c'),
        why: "coverage fit to the checkpoints in hand needs the shape space",
    },
    Blind {
        clause: Clause::new(Component::P7, 'd'),
        why: "a rule chosen by name where the shape decides needs both",
    },
    Blind {
        clause: Clause::new(Component::P7, 'e'),
        why: "an edited `config.json` needs the upstream checkpoint's",
    },
    Blind {
        clause: Clause::new(Component::P7, 'f'),
        why: "a fitted cost model needs the optimizer's inputs",
    },
    Blind {
        clause: Clause::new(Component::P7, 'g'),
        why: "a model named in a justification is read from prose",
    },
    Blind {
        clause: Clause::new(Component::P8, 'a'),
        why: "an ABI fact as logic, not a table, needs the target's lowering",
    },
    Blind {
        clause: Clause::new(Component::P8, 'b'),
        why: "a target-private pass needs the pass's types",
    },
    Blind {
        clause: Clause::new(Component::P8, 'c'),
        why: "instruction selection in a lowering needs the lowering's types",
    },
    Blind {
        clause: Clause::new(Component::P8, 'e'),
        why: "neutral code in a target-named crate needs what makes code neutral",
    },
    Blind {
        clause: Clause::new(Component::P9, 'b'),
        why: "a hard-coded device number needs to know the number is the device's",
    },
    Blind {
        clause: Clause::new(Component::P10, 'b'),
        why: "a copy tested against a copy needs both copies",
    },
    Blind {
        clause: Clause::new(Component::P10, 'c'),
        why: "an invented schema needs the loader's naming",
    },
    Blind {
        clause: Clause::new(Component::P12, 'a'),
        why: "a test standing in for a type needs the type",
    },
    Blind {
        clause: Clause::new(Component::P12, 'c'),
        why: "an out-of-tree gate pipeline is told apart from a tool by what it gates",
    },
    Blind {
        clause: Clause::new(Component::P12, 'd'),
        why: "a test restating a helper or pinning a fake's strings is read from the test",
    },
    Blind {
        clause: Clause::new(Component::P12, 'e'),
        why: "a golden that is a dump needs the golden's format",
    },
    Blind {
        clause: Clause::new(Component::P12, 'f'),
        why: "an \"X changes the answer\" test's not-X half is read from the test",
    },
    Blind {
        clause: Clause::new(Component::Allocs, 'a'),
        why: "allocations each emitted tape implies per step: step 2 counts them at expansion",
    },
    Blind {
        clause: Clause::new(Component::Allocs, 'b'),
        why: "host allocations per steady decode step: step 3 counts them in process",
    },
    Blind {
        clause: Clause::new(Component::Copies, 'b'),
        why: "host `memcpy`/`memmove` calls and bytes per steady decode step: step 3",
    },
    Blind {
        clause: Clause::new(Component::Copies, 'c'),
        why: "copies the compiler inlines never reach a call counter",
    },
    Blind {
        clause: Clause::new(Component::Copies, 'd'),
        why: "weight bytes the loader rewrites rather than maps, per model and device generation: step 2",
    },
];

/// The skill whose clauses the metric covers, from the repository root.
pub(crate) const SKILL: &str = ".claude/skills/scratchy-purity-audit/SKILL.md";

/// Every `[P<n>.<x>]` tag in the skill's text, as the clause it names. A tag naming a rule no
/// component is fails loudly.
pub(crate) fn clause_tags(text: &str) -> Vec<Clause> {
    let mut out = Vec::new();
    for (at, _) in text.match_indices("[P") {
        let rest = &text[at + 1..];
        let digits = rest[1..].chars().take_while(char::is_ascii_digit).count();
        let (rule, after) = rest.split_at(1 + digits);
        let mut tail = after.chars();
        let (Some('.'), Some(letter), Some(']')) = (tail.next(), tail.next(), tail.next()) else {
            continue;
        };
        if digits == 0 || !letter.is_ascii_lowercase() {
            continue;
        }
        let Some(component) = Component::ALL.into_iter().find(|c| c.tag() == rule) else {
            panic!("{SKILL}: `[{rule}.{letter}]` tags a rule the metric has no component for");
        };
        out.push(Clause::new(component, letter));
    }
    out
}
