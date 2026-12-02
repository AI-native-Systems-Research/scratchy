#!/usr/bin/env bash
# The card build on a fresh clone, one command: ./build.sh, from this
# directory, on a card host. It puts the one thing a fresh clone lacks in
# place — the senlib-rs checkout INSIDE the tree (IBM-internal, gitignored,
# never committed), without which every cargo command here dies on
# `failed to read .../senlib-rs/crates/flex-rs/Cargo.toml` — and then runs
# the build itself, `cargo card` (the alias this workspace's
# .cargo/config.toml defines; the command lives there, stated once).
#
# The checkout is a worktree of ~/git/senlib-rs when that clone is at hand —
# detached at origin/main after a fetch, never whatever the clone happens to
# have checked out, and the commit it landed on is printed so a mismatch is
# visible — a fresh clone of the URL docs/BUILD.md names otherwise. A checkout
# already in the tree is left alone; to move it to the senlib-rs branch a
# scratchy PR names, `git -C ../../senlib-rs` it yourself. senlib-rs-red
# (export-controlled, BESIDE the tree, card hosts only) is not this script's
# to supply: `cargo card` fails loudly without it.
set -euo pipefail
cd "$(dirname "$0")"

# On the dev pods the toolchain sits in ~/.cargo/bin, off the default PATH.
command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"

# The card-host env, stated once for every card-side script: the Spyre library
# path prepended to whatever the shell holds (a conda/CUDA/MKL path must never
# mask the deeptools loader path — the bake opens the dxp store by loader
# identity, and a bake without it opens it under a different identity and
# wipes it) and the deeptools share path.
. ../../scripts/spyre-card-env.sh

senlib="$(cd ../.. && pwd)/senlib-rs"
if [ ! -d "$senlib" ]; then
    if [ -d "$HOME/git/senlib-rs/.git" ]; then
        git -C "$HOME/git/senlib-rs" fetch origin
        git -C "$HOME/git/senlib-rs" worktree add --detach "$senlib" origin/main
    else
        git clone git@github.ibm.com:cloud-computer/senlib-rs.git "$senlib"
    fi
fi
echo "senlib-rs: $(git -C "$senlib" log -1 --oneline)"

exec cargo card
