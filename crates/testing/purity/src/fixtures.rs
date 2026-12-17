//! What keeps a meter honest: each counted leaf's planted example, which its meter must find
//! exactly as often as the fixture says, and each not-site ([`crate::not_sites`]), which its
//! leaf's meter must not count. The `match` has no wildcard, so a new leaf does not build without
//! an example. A meter narrowed elsewhere than its example still finds the example: the report
//! catches that one, as fewer of the base's sites seen with no not-site to show for it.
//!
//! The fixtures are written, with the scaffolding a measurement reads (the roots, a workspace with
//! one member, a model config, a target home), into a scratch tree that [`crate::measure`] walks
//! like the repository.

use crate::leaves::{Leaf, Meter};
use crate::not_sites;
use crate::plant::{Planted, sites_at};

/// One leaf's planted example: the file, from the tree's root, and its text, and how many sites
/// the leaf's meter finds in it.
struct Fixture {
    rel: &'static str,
    text: &'static str,
    sites: usize,
}

/// A body long enough to be a routine for the duplicate meter, written twice below.
macro_rules! routine {
    () => {
        "{ let a = 1; let b = 2; let c = 3; let d = 4; let e = 5; let f = 6; let g = 7; \
         let h = 8; let i = 9; let j = 10; let k = 11; let l = 12; let m = 13; let n = 14; }"
    };
}

/// The leaf's fixture; `None` for a blind-spot leaf, which counts a list, not a tree.
fn of(leaf: Leaf) -> Option<Fixture> {
    let (rel, text, sites) = match leaf {
        Leaf::P1ValidateCalls => (
            "crates/fixture/src/p1_validate.rs",
            "fn f(t: T) { t.validate(); }\n",
            1,
        ),
        Leaf::P2KernelScalarArgs => (
            "backends/metal/kernels/p2_scalar.metal",
            "kernel void k(device float* y [[buffer(0)]], constant uint& n [[buffer(1)]]) {}\n",
            1,
        ),
        Leaf::P2KernelNumericConstants => (
            "backends/metal/kernels/p2_number.metal",
            "#define TILE 32\n",
            1,
        ),
        Leaf::P3MirrorComments => (
            "crates/fixture/src/p3_mirror.rs",
            "// This mirrors the kernel rule.\nfn f() {}\n",
            1,
        ),
        Leaf::P3RestatingExpects => (
            "crates/fixture/src/p3_expect.rs",
            "fn f(x: Option<u8>) -> u8 { x.expect(\"already checked\") }\n",
            1,
        ),
        Leaf::P3Unreachable => (
            "crates/fixture/src/p3_unreachable.rs",
            "fn f() { unreachable!() }\n",
            1,
        ),
        Leaf::P3DebugAsserts => (
            "crates/fixture/src/p3_debug_assert.rs",
            "fn f(x: u8) { debug_assert!(x > 0); }\n",
            1,
        ),
        Leaf::P4RefusalVariants => (
            "crates/fixture/src/p4_variant.rs",
            "enum FixtureError { Refused, Io(std::io::Error) }\n",
            1,
        ),
        Leaf::P4BailAnyhow => (
            "crates/fixture/src/p4_bail.rs",
            "fn f() -> anyhow::Result<()> { anyhow::bail!(\"no\") }\n\
             fn g() { todo!() }\n\
             fn h() { unimplemented!() }\n\
             fn i() { panic!(\"fp8 is not supported\") }\n\
             fn j(i: usize) { panic!(\"row {i} past the arena\") }\n",
            4,
        ),
        Leaf::P4StringErrors => (
            "crates/fixture/src/p4_string.rs",
            "fn f() -> Result<(), String> { Ok(()) }\n",
            1,
        ),
        Leaf::P4KernelShapeErrors => (
            "backends/metal/kernels/p4_shape.metal",
            "int f() { return ERR_SHAPE; }\n",
            1,
        ),
        Leaf::P5RawScalarApi => (
            "crates/fixture/src/p5_raw.rs",
            "pub fn f(rows: u32) {}\n",
            1,
        ),
        Leaf::P5PubNewtype => (
            "crates/fixture/src/p5_newtype.rs",
            "pub struct Rows(pub u32);\n",
            1,
        ),
        Leaf::P5FloatBits => (
            "crates/fixture/src/p5_bits.rs",
            "struct Eps { eps_bits: u32 }\n",
            1,
        ),
        Leaf::P5StrTables => (
            "crates/fixture/src/p5_table.rs",
            "const DIMS: &[&str] = &[\"m\", \"n\"];\nfn f() {\n    static KINDS: [&str; 1] = [\"k\"];\n}\n",
            2,
        ),
        Leaf::P5BoolParams => ("crates/fixture/src/p5_bool.rs", "fn f(fp8: bool) {}\n", 1),
        Leaf::P6LawAsserts => (
            "crates/compiler/fixture/src/p6_law.rs",
            "struct Tile;\nimpl Tile { fn new(n: u32) -> Self { assert!(n % 32 == 0); Tile } }\n",
            1,
        ),
        Leaf::P6ValueDoors => (
            "crates/compiler/fixture/src/p6_door.rs",
            "struct Tile;\nimpl Tile {\n    fn of<const N: u32>() -> Self { Tile }\n    fn new(n: u32) -> Self { Tile }\n}\n",
            1,
        ),
        Leaf::P7ModelNameLiterals => (
            "crates/fixture/src/p7_name.rs",
            "fn f(t: &str) -> bool { t == \"fixturemodel\" }\n",
            1,
        ),
        Leaf::P7Overrides => (
            "crates/models/arch/configs/fixturearch/p7.overrides.json",
            "{\"head_dim\": 64}\n",
            1,
        ),
        Leaf::P8TargetMaterial => (
            "crates/core/fixture/src/p8_cfg.rs",
            "#[cfg(feature = \"metal\")]\nfn f() {}\nuse scratchy_target_cuda::Graph;\n\
             struct CudaGraphPool;\n// CudaGraph, in prose\nconst DENIED: &str = \"CudaGraph\";\n",
            3,
        ),
        Leaf::P8EnvNames => (
            "crates/fixture/src/p8_env.rs",
            "fn f() -> bool { std::env::var(\"SCRATCHY_FIXTURE\").is_ok() }\n",
            1,
        ),
        Leaf::P9RuntimeDeviceProfile => (
            "crates/fixture/src/p9_profile.rs",
            "struct MetalTargetProfile { bandwidth: f64 }\n",
            1,
        ),
        Leaf::P9ClassicMtl3 => (
            "crates/fixture/src/p9_mtl3.rs",
            "fn f(q: &Queue) { let b = q.commandBuffer(); }\n",
            1,
        ),
        Leaf::P10DuplicateFns => (
            "crates/fixture/src/p10_duplicate.rs",
            concat!("fn f() ", routine!(), "\nfn g() ", routine!(), "\n"),
            2,
        ),
        Leaf::P11Allows => (
            "crates/fixture/src/p11_allow.rs",
            "#[allow(dead_code)]\nfn f() {}\n",
            1,
        ),
        Leaf::P11LintsTableAllows => (
            "crates/lints/Cargo.toml",
            "[lints.rust]\nunused = \"allow\"\n",
            1,
        ),
        Leaf::P11EscapeHatch => (
            "crates/fixture/src/p11_hatch.rs",
            "fn from_untyped(n: Rows) -> Tile { Tile }\n",
            1,
        ),
        Leaf::P11HistoryComments => (
            "crates/fixture/src/p11_history.rs",
            "// The check was moved here from the loader.\nfn f() {}\n\
             // These checks are gone.\nfn g() {}\n\
             // Removed: the second loader.\nfn h() {}\n\
             // One pass (previously two).\nfn i() {}\n\
             // This table previously said 3.\nfn j() {}\n\
             // was: `old_call()`\nfn k() {}\n",
            6,
        ),
        Leaf::P11TmpPaths => (
            "crates/fixture/src/p11_tmp.rs",
            "// The plan is in /tmp/plan.md.\nfn f() {}\n",
            1,
        ),
        Leaf::P11IgnoredTests => (
            "crates/fixture/src/p11_ignore.rs",
            "#[test]\n#[ignore]\nfn t() {}\n",
            1,
        ),
        Leaf::P12CompileFailWithoutCode => (
            "crates/fixture/src/p12_compile_fail.rs",
            "/// ```compile_fail\n/// let x: u8 = 256;\n/// ```\nfn f() {}\n",
            1,
        ),
        Leaf::CopiesTapeMoves => {
            let Meter::Golden(golden) = leaf.spec().meter else {
                panic!("{}: a golden leaf with no golden", leaf.file_name())
            };
            (golden, "family::model  40 Embed:2 ConcatRows:1\n", 3)
        }
        Leaf::Blind(_) => return None,
    };
    Some(Fixture { rel, text, sites })
}

#[test]
fn every_meter_finds_its_planted_site() {
    let fixtures: Vec<(Leaf, Fixture)> = Leaf::ALL
        .into_iter()
        .filter_map(|leaf| of(leaf).map(|f| (leaf, f)))
        .collect();
    let measurement =
        Planted::of("fixtures", fixtures.iter().map(|(_, f)| (f.rel, f.text))).measure();
    let measured = &measurement.sites;
    let wrong: Vec<String> = fixtures
        .iter()
        .filter_map(|(leaf, f)| {
            let found = sites_at(measured, *leaf, f.rel);
            (found != f.sites).then(|| {
                format!(
                    "{}: {found} sites in its fixture {}, which plants {}",
                    leaf.file_name(),
                    f.rel,
                    f.sites
                )
            })
        })
        .collect();
    assert!(
        wrong.is_empty(),
        "meters that miss their planted sites:\n{}",
        wrong.join("\n")
    );
    // A leaf's score is over the files its readers read, so every file holding one of its sites
    // is one of them: a leaf whose readers miss its fixture's file names the wrong readers.
    let unread: Vec<String> = fixtures
        .iter()
        .filter_map(|(leaf, f)| {
            let Meter::Counted(_, readers) = leaf.spec().meter else {
                return None;
            };
            let read = readers.iter().any(|r| {
                measurement
                    .read
                    .get(r)
                    .is_some_and(|files| files.contains_key(f.rel))
            });
            (!read).then(|| {
                format!(
                    "{}: its readers {readers:?} do not read {}",
                    leaf.file_name(),
                    f.rel
                )
            })
        })
        .collect();
    assert!(unread.is_empty(), "{}", unread.join("\n"));
}

#[test]
fn every_meter_passes_over_its_not_sites() {
    let planted = not_sites::all(&crate::repo());
    assert!(
        !planted.is_empty(),
        "{}: no not-sites to plant",
        not_sites::DIR
    );
    let counted: Vec<String> = planted
        .iter()
        .filter(|n| n.counted() > 0)
        .map(|n| {
            format!(
                "{}: its meter counts the not-site {}",
                n.leaf.file_name(),
                n.name
            )
        })
        .collect();
    assert!(counted.is_empty(), "{}", counted.join("\n"));
}
