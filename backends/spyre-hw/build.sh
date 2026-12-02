#!/usr/bin/env bash
# The card build on a fresh clone, one command: ./build.sh, from this
# directory, on a card host. It puts the one thing a fresh clone lacks in
# place — the senlib-rs checkout INSIDE the tree (IBM-internal, gitignored,
# never committed), without which every cargo command here dies on
# `failed to read .../senlib-rs/crates/flex-rs/Cargo.toml` — and then runs
# the build itself, `cargo card` (the alias this workspace's
# .cargo/config.toml defines; the command lives there, stated once).
#
# The checkout is a worktree of ~/git/senlib-rs when that clone is at hand
# (detached, so several trees can share one clone), a fresh clone otherwise.
# A checkout already in the tree is left alone; to move it to the branch a
# scratchy PR needs, `git -C ../../senlib-rs` it yourself. senlib-rs-red
# (export-controlled, BESIDE the tree, card hosts only) is not this script's
# to supply: `cargo card` fails loudly without it.
set -euo pipefail
cd "$(dirname "$0")"

# On the dev pods the toolchain sits in ~/.cargo/bin, off the default PATH.
command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"

# The bake this build re-runs opens the dxp store by loader identity: without
# the deeptools library path it opens it under a different identity and WIPES
# it. A login shell on the pods exports these; a fresh one does not, so state
# them here — but never over a host that already states its own.
if [ -z "${LD_LIBRARY_PATH:-}" ] && [ -d /opt/ibm/spyre/deeptools ]; then
    export LD_LIBRARY_PATH="/opt/ibm/spyre/senlib/lib:/opt/ibm/spyre/runtime/lib:/opt/ibm/spyre/deeptools/lib:/opt/ibm/spyre/spyre-comms/lib"
    export DEEPTOOLS_PATH="/opt/ibm/spyre/deeptools/share"
fi

senlib="$(cd ../.. && pwd)/senlib-rs"
if [ ! -d "$senlib" ]; then
    if [ -d "$HOME/git/senlib-rs/.git" ]; then
        git -C "$HOME/git/senlib-rs" worktree add --detach "$senlib"
    else
        git clone git@github.ibm.com:cloud-computer/senlib-rs.git "$senlib"
    fi
fi

exec cargo card
