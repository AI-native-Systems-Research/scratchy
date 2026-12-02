#!/bin/bash
# The end-to-end A/B of every FP8 model, one pod each, one after another (drive.sh; README.md):
#   NAMESPACE=… REPO_URL=… SHA_A=… SHA_B=… ./chain.sh
SD=$(cd "$(dirname "$0")" && pwd)
# Every model and its pin file: models.sh, as e2e.sh and start.sh read them.
# shellcheck source=models.sh
. "$SD/models.sh"
for tag in $MODELS; do
  model_pins $tag
  MODEL=$tag "$SD/drive.sh" "${POD_PREFIX:-scratchy-cuda-e2e}-$tag" "$SD/e2e.sh" "$SD/pins/$PIN.txt" 2>&1 | tail -3
done
