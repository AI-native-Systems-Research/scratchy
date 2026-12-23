#!/usr/bin/env bash
# Installs cargo-dylint and dylint-link from their published release binaries, each checked
# against the SHA-256 pinned below, into ~/.cargo/bin. CI's purity jobs call it; building both
# from source took 160-200 s a run. DYLINT_VERSION is the one pin: scripts/purity.sh reads it here.
#
#     scripts/install-dylint.sh
set -euo pipefail

DYLINT_VERSION=6.4.0
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target=aarch64-apple-darwin
        sha_cargo_dylint=a85d12f7c9b3ff943cbb76012a0510711fce0a3847332cee5885c957139cb46d
        sha_dylint_link=b9a767942f58137c291a6181750d18e7a74db0784a46d093882dfa077c9478f3 ;;
    Linux-x86_64) target=x86_64-unknown-linux-gnu
        sha_cargo_dylint=11a75eb2b0f57a7240a08deb95898cf7b54d5d57e0a08f8328e4ce6b6263ef4f
        sha_dylint_link=06cf85d33132e54daef748a6b9a98939a8f8e4119cafd27c675e56c7c7a86a38 ;;
    *) echo "install-dylint.sh: no pinned binary for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

bin="${CARGO_HOME:-$HOME/.cargo}/bin"
work=$(mktemp -d)
trap 'rm -rf "${work}"' EXIT
mkdir -p "${bin}"
for tool in cargo-dylint dylint-link; do
    name="${tool}-${target}-v${DYLINT_VERSION}"
    curl -fsSL -o "${work}/${name}.tar.gz" \
        "https://github.com/trailofbits/dylint/releases/download/v${DYLINT_VERSION}/${name}.tar.gz"
    sha_var="sha_${tool//-/_}"
    echo "${!sha_var}  ${work}/${name}.tar.gz" | shasum -a 256 -c - >/dev/null
    tar xzf "${work}/${name}.tar.gz" -C "${work}"
    install -m 0755 "${work}/${name}/${tool}" "${bin}/${tool}"
done
cargo dylint --version
