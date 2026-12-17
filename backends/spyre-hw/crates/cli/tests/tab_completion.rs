// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! End-to-end tab-completion tests: the script `spyre completions bash`
//! generates, executed by bash the way bash executes it on TAB
//! (`COMP_WORDS`/`COMP_CWORD` into the completion function, `COMPREPLY` out),
//! calling back into the REAL binary (`CARGO_BIN_EXE_spyre`) — the same path a
//! user's shell takes. Nothing is mocked: script generation, the script's
//! routing of a model argument to `model names --source compiled`, the
//! helper's walk of its sources, and prefix filtering are all exercised.
//!
//! Regression guard for #1739: #1456 moved the build-time HF query
//! (`model/hf-completions`) behind `fetch`, every default build baked an EMPTY
//! registry, and `spyre chat -m <TAB>` offered nothing. These tests run under
//! the CLI's DEFAULT features — the fetch-free build — so a regression of
//! either the wiring (the feature off) or the machinery (the script stops
//! routing model args to the helper) fails here.
//!
//! The `compiled` source's non-emptiness needs the registry this build baked,
//! which needs the build-time query to have reached huggingface.co (or its
//! target-dir cache) — true on every networked build machine, and the
//! air-gapped opt-out (`--no-default-features --features chat,model/<stem>`)
//! is not the build these tests guard. The `cached` source is fully
//! deterministic: a throwaway `HF_HOME` (never the user's real cache) holds a
//! fake repo, and `spyre model rm <TAB>` must complete exactly it.

use std::collections::BTreeSet;
use std::process::Command;

/// The binary this test build compiled.
fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_spyre")
}

/// `<bin> <args>`, stdout as lines.
fn bin_lines(args: &[&str]) -> Vec<String> {
    let out = Command::new(bin())
        .args(args)
        .output()
        .expect("run the binary");
    assert!(
        out.status.success(),
        "`{} {}` failed: {}",
        "spyre",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

/// What bash's `COMPREPLY` holds after completing `COMP_WORDS` through the
/// generated script — exactly the candidates a user's TAB would see.
///
/// `COMP_WORDS[0]` is the binary's full path: the script runs
/// `${COMP_WORDS[0]} model names ...` to fetch candidates, and a full path is
/// executable in that position, so the real binary serves the completion.
fn bash_completes(script: &str, words: &[&str]) -> Vec<String> {
    let comp_words = words
        .iter()
        .map(|w| format!("{w:?}"))
        .collect::<Vec<_>>()
        .join(" ");
    let driver = format!(
        "{script}\n\
         COMP_WORDS=( {comp_words} )\n\
         COMP_CWORD={cword}\n\
         _spyre_complete\n\
         printf '%s\\n' \"${{COMPREPLY[@]}}\"\n",
        cword = words.len() - 1,
    );
    let out = Command::new("bash")
        .arg("-c")
        .arg(&driver)
        .output()
        .expect("run bash");
    assert!(
        out.status.success(),
        "bash rejected the completion driver:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .filter(|l| !l.is_empty())
        .collect()
}

/// The bash completion script this binary generates.
fn bash_script() -> String {
    let out = Command::new(bin())
        .args(["completions", "bash"])
        .output()
        .expect("run `spyre completions bash`");
    assert!(
        out.status.success(),
        "`spyre completions bash` failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

/// `spyre chat -m <TAB>` offers exactly the model ids this fetch-free build
/// compiled in support for: the generated script routes the model argument to
/// `model names --source compiled` through the real binary, and the registry
/// the build baked is non-empty.
#[test]
fn chat_model_tab_completes_the_baked_registry() {
    let script = bash_script();

    // What TAB sees, through script + binary.
    let via_shell = bash_completes(&script, &[bin(), "chat", "-m", ""]);
    // What the helper the script calls returns, invoked directly.
    let via_helper = bin_lines(&["model", "names", "--source", "compiled", "--", ""]);

    assert!(
        !via_helper.is_empty(),
        "this fetch-free build baked an EMPTY completion registry: the build-time HF query \
         (`model/hf-completions`) did not resolve anything — either it dropped out of this \
         crate's `default` features (see #1739) or the build ran with neither network nor a \
         warm target-dir registry cache"
    );
    assert_eq!(
        via_shell.iter().collect::<BTreeSet<_>>(),
        via_helper.iter().collect::<BTreeSet<_>>(),
        "TAB through the generated script must offer exactly what `model names --source \
         compiled` returns — the script's routing of a model argument broke"
    );
    // Real HF ids, `org/repo` shaped, scoped to this build's model features.
    for id in &via_shell {
        assert!(
            id.contains('/') && !id.contains(char::is_whitespace),
            "candidate `{id}` is not an HF org/repo id"
        );
    }
}

/// TAB with a prefix narrows to the prefix — `compgen`'s contract, checked
/// through the whole pipeline.
#[test]
fn chat_model_tab_filters_by_prefix() {
    let script = bash_script();
    let all = bash_completes(&script, &[bin(), "chat", "-m", ""]);
    let Some(first) = all.first() else {
        panic!("no candidates to prefix-filter (see the registry test above)");
    };
    // The org prefix (`everything before the first `/`): non-empty, and the
    // first candidate itself must survive its own narrowing.
    let prefix = &first[..first.find('/').expect("id is org/repo shaped")];
    let narrowed = bash_completes(&script, &[bin(), "chat", "-m", prefix]);
    assert!(
        narrowed.iter().all(|id| id.starts_with(prefix)),
        "candidates narrowed by `{prefix}` must all start with it: {narrowed:?}"
    );
    assert!(
        narrowed.contains(first),
        "narrowing by `{prefix}` dropped the candidate it came from (`{first}`)"
    );
}

/// `spyre model rm <TAB>` completes the local HF cache — fully offline, so this
/// leg is deterministic: a throwaway `HF_HOME` (a tempdir, never the user's
/// real cache) holds one fake repo, and TAB through the generated script must
/// offer exactly it. Proves the script → binary → cache pipeline end to end
/// with no network anywhere.
#[test]
fn model_rm_tab_completes_the_local_cache() {
    let dir = tempfile::tempdir().expect("tempdir");
    let snapshot = dir
        .path()
        .join("hub/models--acme--tiny-model/snapshots/deadbeef");
    std::fs::create_dir_all(&snapshot).expect("fake snapshot dir");
    std::fs::write(snapshot.join("config.json"), "{}").expect("fake config.json");
    // `latest_snapshot` resolves `refs/main` when present, as a real cache does.
    std::fs::create_dir_all(dir.path().join("hub/models--acme--tiny-model/refs"))
        .expect("fake refs dir");
    std::fs::write(
        dir.path().join("hub/models--acme--tiny-model/refs/main"),
        "deadbeef",
    )
    .expect("fake ref");

    // The helper, with the fake cache — through the same `HF_HOME` the script
    // leg uses, so both sides see the same world.
    let helper = Command::new(bin())
        .args(["model", "names", "--source", "cached", "--", ""])
        .env("HF_HOME", dir.path())
        .output()
        .expect("run `spyre model names`");
    assert!(
        helper.status.success(),
        "`spyre model names --source cached` failed"
    );
    assert_eq!(
        String::from_utf8_lossy(&helper.stdout).trim(),
        "acme/tiny-model",
        "the helper must walk the fake HF_HOME cache"
    );

    // TAB through the generated script, in the same world.
    let script = bash_script();
    let driver = format!(
        "{script}\n\
         COMP_WORDS=( {:?} model rm \"\" )\n\
         COMP_CWORD=3\n\
         _spyre_complete\n\
         printf '%s\\n' \"${{COMPREPLY[@]}}\"\n",
        bin()
    );
    let out = Command::new("bash")
        .arg("-c")
        .arg(&driver)
        .env("HF_HOME", dir.path())
        .output()
        .expect("run bash");
    assert!(
        out.status.success(),
        "bash rejected the completion driver:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "acme/tiny-model",
        "TAB on `spyre model rm` must offer the fake cached repo"
    );
}
