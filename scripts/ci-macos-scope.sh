#!/usr/bin/env bash
# ⭐ THE CRATES NO macOS CI JOB COMPILES, AND THE TWO CHECKS THAT READ THE LIST.
#
#   ci-macos-scope.sh changed <base> <head>
#       Prints `macos=false` when every file the diff touches belongs to one of these crates, so a
#       PR that changes only them skips both macOS jobs; `macos=true` otherwise. A file belongs to
#       the deepest crate directory holding it, and a file in no crate (Cargo.lock, .github/, docs)
#       needs the macOS jobs. So does the spyre workspace's own Cargo.toml and Cargo.lock: the KTIR
#       crates the tests job runs inherit their dependencies from them.
#   ci-macos-scope.sh lock
#       Run last in each macOS job. Fails if the job compiled one of these crates: a new dependency
#       edge into one turns the macOS jobs red, instead of letting a PR that changes only that crate
#       skip the jobs that build it. CI's rust-cache drops every workspace crate's build output
#       before saving, so a workspace crate's `.fingerprint` entry is one this job compiled. The
#       crates are the spyre workspaces' (backends/spyre, backends/spyre-hw) and the CUDA one's
#       (backends/cuda); the check reads every workspace's build output, since the macOS tests job
#       builds the KTIR crates in the spyre one. The card workspace (backends/spyre-hw) resolves
#       against the senlib-rs stub every job that runs this synthesizes first
#       (backends/spyre/scripts/ci-senlib-stub.sh), so its metadata reads here like any other workspace's — and no
#       macOS job compiles its crates, which is what the list states.
set -euo pipefail

# One crate directory per line: the Spyre target and its triton re-host crates, and every CUDA
# crate. Not ktir-core, ktir-emulator, ktir-optimizer or ktir-superdsc: the tests job runs the first
# two, and both depend on the third.
MACOS_UNBUILT='backends/spyre/crates/spyre
backends/spyre-hw/crates/card
backends/spyre-hw/crates/builder
backends/spyre/crates/bundle
backends/spyre/crates/compiler
backends/spyre/crates/triton/splice
backends/spyre/crates/triton/triton-frontend
backends/spyre/crates/triton/triton-ktir
backends/spyre/crates/triton/triton-ktir-superdsc
backends/spyre/crates/triton/triton-numeric
backends/cuda/crates/cuda
backends/cuda/crates/compiler
backends/cuda/crates/worker
backends/cuda/crates/models
backends/cuda/crates/cli'

changed() {
    # Every crate directory, deepest first, so the first one holding a file is its owner:
    # ktir-core's files are ktir-core's, though they sit under backends/spyre too.
    local crates
    crates=$(git ls-files '*/Cargo.toml' | sed 's|/Cargo.toml$||' \
        | awk -F/ '{ print NF "\t" $0 }' | sort -rn | cut -f2-)
    local files
    files=$(git diff --name-only --no-renames "$1" "$2")
    if [ -z "$files" ]; then
        echo "no changed files" >&2
        echo macos=true
        return
    fi
    local file owner dir
    while IFS= read -r file; do
        owner=""
        case "$file" in
            backends/spyre/Cargo.toml | backends/spyre/Cargo.lock)
                echo "the macOS jobs build the spyre workspace's KTIR crates: $file" >&2
                echo macos=true
                return
                ;;
            # The Triton kernels sit beside the spyre crates, in no crate; only listed crates
            # (the spyre target and the triton ones) read them.
            backends/spyre/kernels/*) continue ;;
            # The card workspace's own manifest and lock: no macOS job builds that workspace.
            backends/spyre-hw/Cargo.toml | backends/spyre-hw/Cargo.lock) continue ;;
            # The CUDA workspace's manifest and lock, its kernels (in no crate; only the listed
            # CUDA crates read them) and its H100 scripts: no macOS job builds or reads them.
            backends/cuda/Cargo.toml | backends/cuda/Cargo.lock) continue ;;
            backends/cuda/kernels/* | backends/cuda/scripts/*) continue ;;
            # The card host's gate and bench scripts: no macOS job runs or reads them. Not
            # backends/spyre/scripts: every macOS job runs the senlib-rs stub it holds.
            backends/spyre-hw/scripts/*) continue ;;
        esac
        while IFS= read -r dir; do
            case "$file" in "$dir"/*) owner=$dir; break ;; esac
        done <<<"$crates"
        if [ -z "$owner" ] || ! grep -qxF "$owner" <<<"$MACOS_UNBUILT"; then
            echo "the macOS jobs build ${owner:-what is outside every crate}: $file" >&2
            echo macos=true
            return
        fi
    done <<<"$files"
    echo "every changed file is in a crate no macOS job compiles" >&2
    echo macos=false
}

lock() {
    # The listed directories' package names, from cargo's own manifest paths in the spyre and
    # CUDA workspaces; the build output checked is every workspace's. The card workspace's
    # metadata reads against the senlib-rs stub the calling job synthesized
    # (backends/spyre/scripts/ci-senlib-stub.sh) — resolution is all `--no-deps` metadata needs.
    local metadata metal spyre spyre_hw cuda packages names dir name
    metadata=$(cargo metadata --no-deps --format-version 1)
    metal=$(cargo metadata --no-deps --format-version 1 --manifest-path backends/metal/Cargo.toml)
    spyre=$(cargo metadata --no-deps --format-version 1 --manifest-path backends/spyre/Cargo.toml)
    spyre_hw=$(cargo metadata --no-deps --format-version 1 --manifest-path backends/spyre-hw/Cargo.toml)
    cuda=$(cargo metadata --no-deps --format-version 1 --manifest-path backends/cuda/Cargo.toml)
    packages=$(jq -r --arg root "$PWD/" \
        '.packages[] | "\(.manifest_path | ltrimstr($root) | rtrimstr("/Cargo.toml"))\t\(.name)"' \
        <<<"$spyre$spyre_hw$cuda")
    names=""
    while IFS= read -r dir; do
        name=$(awk -F'\t' -v dir="$dir" '$1 == dir { print $2 }' <<<"$packages")
        if [ -z "$name" ]; then
            echo "scripts/ci-macos-scope.sh lists $dir, which holds no spyre, spyre-hw or cuda workspace crate" >&2
            exit 1
        fi
        names="$names${names:+|}$name"
    done <<<"$MACOS_UNBUILT"
    local compiled
    local dirs=()
    for dir in "$(jq -r .target_directory <<<"$metadata")" "$(jq -r .target_directory <<<"$metal")" \
        "$(jq -r .target_directory <<<"$spyre")" \
        "$(jq -r .target_directory <<<"$spyre_hw")" "$(jq -r .target_directory <<<"$cuda")"; do
        [ -d "$dir" ] && dirs+=("$dir")
    done
    compiled=$(find "${dirs[@]}" -mindepth 3 -maxdepth 3 -type d \
        -path '*/.fingerprint/*' \
        | grep -E "/\.fingerprint/($names)-[0-9a-f]{16}\$" || true)
    if [ -n "$compiled" ]; then
        echo "this job compiled a crate scripts/ci-macos-scope.sh lists as one no macOS job compiles:" >&2
        echo "$compiled" >&2
        echo "a PR changing only that crate would skip this job: drop it from the list, or the edge that pulls it in" >&2
        exit 1
    fi
    echo "compiled none of: ${names//|/, }"
}

case "${1:-}" in
    changed) changed "$2" "$3" ;;
    lock) lock ;;
    *) echo "usage: $0 changed <base> <head> | lock" >&2; exit 2 ;;
esac
