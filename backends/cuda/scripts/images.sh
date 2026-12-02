#!/bin/bash
# usage: images.sh
# The image sizes the CUDA page shows, read from the registry: each model's scratchy image
# (models.sh's scratchy_image, at SHA) and vLLM's (VLLM_IMAGE), as the sum of the linux/amd64
# manifest's layers, which is what a node pulls. Writes $WORKDIR/logs/images-<sha8>.json, the form
# the site's `cuda-import --images` reads: per model stem `scratchy_compressed_mb` and
# `vllm_compressed_mb` (MB = 1,000,000 bytes), plus `_source` (how, which the page prints) and
# `_images` (each image's digest and exact bytes), which the importer skips.
#
# Environment (README.md): SHA (the full commit), SCRATCHY_IMAGE_REPO, VLLM_IMAGE (default
# vllm/vllm-openai:v0.31.0), WORKDIR (default: the current directory). Needs docker buildx and jq;
# it only reads manifests, so public images need no login.
set -euo pipefail
SD=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=models.sh
. "$SD/models.sh"
[[ ${SHA:-} =~ ^[0-9a-f]{40}$ ]] || { echo "NOT RUN: SHA must be the full commit"; exit 2; }
[ -n "${SCRATCHY_IMAGE_REPO:-}" ] || { echo "NOT RUN: set SCRATCHY_IMAGE_REPO"; exit 2; }
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.31.0}
WORKDIR=${WORKDIR:-$PWD}

# `<ref without tag>@<digest> <bytes>` of REF's linux/amd64 manifest. An index lists one manifest
# per platform (and attestations, which have none); a plain manifest is the image itself.
amd64() {
  local ref=$1 raw d
  raw=$(docker buildx imagetools inspect --raw "$ref")
  if jq -e '.manifests' <<<"$raw" >/dev/null; then
    d=$(jq -r 'first(.manifests[] | select(.platform.os == "linux" and .platform.architecture == "amd64") | .digest)' <<<"$raw")
    ref="${ref%:*}@$d"
    raw=$(docker buildx imagetools inspect --raw "$ref")
  else
    ref="${ref%:*}@$(docker buildx imagetools inspect --format '{{.Manifest.Digest}}' "$ref")"
  fi
  local bytes
  bytes=$(jq -e '[.layers[].size] | add' <<<"$raw") || { echo "no layers in $ref" >&2; return 1; }
  [ "$bytes" -gt 0 ] || { echo "$ref: $bytes bytes" >&2; return 1; }
  echo "$ref $bytes"
}

v=$(amd64 "$VLLM_IMAGE"); vref=${v% *}; vbytes=${v##* }
out=$(jq -n --arg date "$(date -u +%F)" --arg repo "$SCRATCHY_IMAGE_REPO" --arg sha8 "${SHA:0:8}" --arg vllm "$VLLM_IMAGE" \
  '{_source: "\($date), by backends/cuda/scripts/images.sh: the linux/amd64 manifest'"'"'s layer sizes summed (docker buildx imagetools inspect --raw), what a node pulls. scratchy: \($repo):\($sha8)-<model>; vLLM: \($vllm). MB = 1,000,000 bytes.", _images: {}}')
for tag in $MODELS; do
  model_pins "$tag"
  s=$(amd64 "$(scratchy_image)"); sref=${s% *}; sbytes=${s##* }
  out=$(jq --arg stem "$STEM" --arg sref "$sref" --argjson sb "$sbytes" --arg vref "$vref" --argjson vb "$vbytes" '
    ._images[$stem] = {scratchy: $sref, scratchy_bytes: $sb, vllm: $vref, vllm_bytes: $vb}
    | .[$stem] = {scratchy_compressed_mb: ($sb / 1e5 | round / 10), vllm_compressed_mb: ($vb / 1e5 | round / 10)}' <<<"$out")
done
mkdir -p "$WORKDIR/logs"
f=$WORKDIR/logs/images-${SHA:0:8}.json
printf '%s\n' "$out" > "$f"
jq -r 'to_entries[] | select(.key | startswith("_") | not) | "\(.key): scratchy \(.value.scratchy_compressed_mb) MB, vLLM \(.value.vllm_compressed_mb) MB"' "$f"
echo "IMAGES_DONE $f"
