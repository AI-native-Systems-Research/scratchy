#!/usr/bin/env bash
# The card build on a fresh clone, one command: ./build.sh <scope>, from this
# directory, on a card host — e.g.
#
#   ./build.sh model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel,tp/8
#
# The scope is REQUIRED, never defaulted: the same law the crates hold (no
# default model/quant/tp; zero models is a build-time panic). It is passed
# straight to `cargo card`, the alias this workspace's .cargo/config.toml
# defines — the card build's invariants (the oco route, spyre-hw, the chip,
# release), stated once, with the scope appended.
#
# The script first puts the one thing a fresh clone lacks in place — the
# senlib-rs checkout INSIDE the tree (IBM-internal, gitignored, never
# committed), without which every cargo command here dies on
# `failed to read .../senlib-rs/crates/flex-rs/Cargo.toml`. The checkout is a
# worktree of ~/git/senlib-rs when that clone is at hand — detached at
# origin/main after a fetch, never whatever the clone happens to have checked
# out, and the commit it landed on is printed so a mismatch is visible — a
# fresh clone of the URL docs/BUILD.md names otherwise. A checkout already in
# the tree is left alone; to move it to the senlib-rs branch a scratchy PR
# names, `git -C ../../senlib-rs` it yourself. senlib-rs-red
# (export-controlled, BESIDE the tree, card hosts only) is not this script's
# to supply: `cargo card` fails loudly without it.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "usage: ./build.sh <model,quant,tp features>" >&2
    echo "  e.g. ./build.sh model/granite-3.1-8b-instruct,quant/fp8-dynamic-per-channel,tp/8" >&2
    echo "  the scope is required — never defaulted (the crates' own law: zero models panics)" >&2
}
if [ $# -ne 1 ]; then
    usage
    exit 1
fi
scope=$1

# On the dev pods the toolchain sits in ~/.cargo/bin, off the default PATH.
command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"

# The card-host env, stated once for this script and the card gate
# (scripts/spyre-card-env.sh): the Spyre library path prepended to whatever
# the shell holds (a conda/CUDA/MKL path must never mask the deeptools loader
# path — the bake opens the dxp store by loader identity, and a bake without
# it opens it under a different identity and wipes it) and the deeptools
# share path.
. ../../scripts/spyre-card-env.sh

senlib="$(cd ../.. && pwd)/senlib-rs"
if [ -d "$senlib" ]; then
    # The CI stub (scripts/ci-senlib-stub.sh's synthesized bytes) resolves but
    # compiles nothing, and a build against it dies in cargo's bare
    # unresolved-import errors — the exact cryptic failure this script exists
    # to prevent. Refuse it by name; the realness test is the stub script's
    # own: git metadata (a clone, a worktree's .git file, an rsynced worktree)
    # or a flex-rs with source.
    if [ ! -e "$senlib/.git" ] && [ ! -s "$senlib/crates/flex-rs/src/lib.rs" ]; then
        echo "refusing: $senlib is the CI stub (scripts/ci-senlib-stub.sh's bytes), not a checkout." >&2
        echo "it is synthesized and safe to delete; this script installs the real one in its place:" >&2
        echo "  rm -rf $senlib" >&2
        exit 1
    fi
elif [ -d "$HOME/git/senlib-rs/.git" ]; then
    git -C "$HOME/git/senlib-rs" fetch origin
    git -C "$HOME/git/senlib-rs" worktree add --detach "$senlib" origin/main
else
    git clone git@github.ibm.com:cloud-computer/senlib-rs.git "$senlib"
fi
# The commit the tree got, when the checkout can name one. An rsynced pod
# checkout carries a .git file whose gitdir pointer is dead off its syncing
# machine — no commit to read, and that is reported, not papered over: a pod
# tree's provenance is the tree it was rsynced from.
if git -C "$senlib" rev-parse --verify HEAD >/dev/null 2>&1; then
    echo "senlib-rs: $(git -C "$senlib" log -1 --oneline)"
else
    echo "senlib-rs: present, no readable git metadata (an rsynced checkout)"
fi

exec cargo card --features "$scope"
