# What the H100 benchmark serves, stated once: each FP8 model's pinned checkpoint and how it is
# fetched and checked, both engines' server flags, the bench client's flags, vLLM's version,
# scratchy's Cargo features and runtime image, the France request and the matrix's shape. Sourced
# by e2e.sh, nsys.sh and matrix.sh in the pod (as /work/models.sh, which drive.sh copies in), and by
# start.sh, chain.sh, images.sh and vllm-ref.sh on the driver (and by drive.sh, in a subshell, for
# matrix_args).
# shellcheck shell=bash

# Exports REPO and REV (the checkpoint and its pinned revision), STEM (scratchy's model feature) and
# PIN (pins/<PIN>.txt: its safetensors' sha256s) for MODEL $1 = 27b | 35b | gemma; 1 for any other.
model_pins() {
  case "$1" in
    27b)   export REPO=axteam/Qwen3.8-27B-FP8-dynamic; export REV=6349d56f935f2ecc3e3627606b6a77f5b5a47a40; export STEM=qwen3.8-27b-text-only; export PIN=qwen3.8-27b ;;
    35b)   export REPO=RedHatAI/Qwen3.6-35B-A3B-FP8-dynamic; export REV=6496d54f9127add4e6a62b7c5e3c5579ddb04ac7; export STEM=qwen3.6-35b-a3b; export PIN=qwen3.6-35b-a3b ;;
    gemma) export REPO=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic; export REV=ed35d7abe5d940da41b4ff06eb482feb0be8cb44; export STEM=gemma-4-26b-a4b-it; export PIN=gemma-4-26b-a4b-it ;;
    *) return 1 ;;
  esac
}

# The pin file $1's safetensors sha256s, in fetch's form.
pin_want() { grep -v '^[[:space:]]*$' "$1" | sort | tr '\n' ' '; }

# The pinned checkpoint REPO@REV, downloaded into $CK by the `hf` tool $1 (its log at $2), and its
# safetensors checked against WANT (pin_want's). start.sh ships it into its pods with declare -f.
fetch() {
  timeout 3000 "$1" download "$REPO" --revision "$REV" --local-dir "$CK" > "$2" 2>&1 || return 1
  got=$(sha256sum "$CK"/*.safetensors | cut -d' ' -f1 | sort | tr '\n' ' ')
  [ "$got" = "$WANT" ] || { echo "sha mismatch" >> "$2"; return 1; }
}

# Every model, in chain.sh's order.
export MODELS="27b 35b gemma"

# Both engines' server flags, for a sequence limit of $1: bf16 activations, an fp8 KV cache.
sflags() { echo "--port 8000 --max-num-seqs $1 --dtype bfloat16 --kv-cache-dtype fp8"; }
# Both engines' server: one sequence at a time.
SFLAGS=$(sflags 1); export SFLAGS
# The context, in tokens: a request's prompt plus output tokens, at most.
export CONTEXT=8192
# vLLM's own flags on top, for a context limit of $1 tokens: its prefix cache off (scratchy has none).
vflags() { echo "--max-model-len $1 --no-enable-prefix-caching"; }
# e2e.sh's and start.sh's vLLM: limited to scratchy's context.
VFLAGS=$(vflags $CONTEXT); export VFLAGS
# vLLM's batching server, for the concurrency cells only: up to 64 sequences. Not vLLM
# 0.31's default of 1024: a hybrid model's Mamba-style state can't hold 1024 sequences
# (Qwen3.8-27B: "exceeds available Mamba cache blocks (827)"). 64 covers the concurrency-16 cell.
VBATCH_SFLAGS=$(sflags 64); export VBATCH_SFLAGS
# The matrix's shape: its rows (concurrency), every request's output tokens, and its columns
# (prompt tokens), the longest of which fills the context with its output (7,936 + 256 = 8,192).
export MATRIX_CONC="1 4 16 64 256" MATRIX_OUT=256 QUEUED_ROWS_MAX=16
export MATRIX_IN="128 1024 $((CONTEXT - MATRIX_OUT))"
# The matrix's servers (matrix.sh), both engines: up to MATRIX_SEQS sequences, the matrix's top row.
# scratchy's worker caps it to what its build serves, and /server_info reports the cap.
export MATRIX_SEQS=${MATRIX_CONC##* }
MATRIX_SFLAGS=$(sflags "$MATRIX_SEQS"); export MATRIX_SFLAGS
# vLLM's tokenizer in the matrix: the checkpoint's own tokenizer.json, as scratchy's server and its
# bench client use, for every model. The class a checkpoint's tokenizer_config.json names can
# rebuild it with a split pattern of its own (transformers' Qwen2Tokenizer splits words at combining
# marks: ~5% more tokens a random prompt, #1660). VLLM_TOKENIZER is a copy of the checkpoint's files
# but its weights, whose tokenizer_config.json names TOKENIZER_CLASS, which loads tokenizer.json as
# written. vllm_tokenizer makes it from $CK, once per pod, after the download.
export TOKENIZER_CLASS=TokenizersBackend VLLM_TOKENIZER=/ck/vllm-tokenizer
vllm_tokenizer() {
  mkdir -p "$VLLM_TOKENIZER" && find "$CK" -maxdepth 1 -type f ! -name '*.safetensors*' -exec cp -t "$VLLM_TOKENIZER" {} + &&
    [ -f "$VLLM_TOKENIZER/tokenizer.json" ] && [ -f "$VLLM_TOKENIZER/tokenizer_config.json" ] &&
    jq --arg c "$TOKENIZER_CLASS" '.tokenizer_class = $c' "$CK/tokenizer_config.json" > "$VLLM_TOKENIZER/tokenizer_config.json"
}
# The matrix's vLLM: e2e.sh's context and prefix cache, and that tokenizer.
MATRIX_VFLAGS="$VFLAGS --tokenizer $VLLM_TOKENIZER"; export MATRIX_VFLAGS
# The matrix's vLLM server, every flag: what matrix.sh starts it with, and what matrix_key records.
export MATRIX_VLLM_FLAGS="$MATRIX_SFLAGS $MATRIX_VFLAGS"
# The matrix's repetitions, each a fresh server per engine (a smoke runs the first alone).
export MATRIX_REPS="1 2"
# Whether a server of sequence limit $2 runs matrix row $1 (concurrency): every row up to its limit,
# and a queued row (above it) only up to QUEUED_ROWS_MAX, past which it only measures the queue,
# for hours.
row_runs() { [ "$1" -le "$2" ] || [ "$1" -le "$QUEUED_ROWS_MAX" ]; }
# A matrix cell's warm-up requests, then its measured requests at concurrency $1: max(4 x C, 40).
export MATRIX_WARMUPS=2
cell_requests() { echo $(( 4 * $1 > 40 ? 4 * $1 : 40 )); }
# Whether matrix.sh's arguments $@ are valid, and why not on stdout: an optional `smoke` first
# (which names at least one cell and runs without BASE), then cells C:IN, each in the matrix's
# shape, so no off-matrix file is ever written. drive.sh checks them before it creates the pod.
matrix_args() {
  local cell
  if [ "$1" = smoke ]; then
    shift
    [ $# -gt 0 ] || { echo "smoke names at least one cell C:IN"; return 1; }
    [ -z "$BASE" ] || { echo "smoke serves SHA alone: unset BASE"; return 1; }
  fi
  for cell in "$@"; do
    [[ " $MATRIX_CONC " == *" ${cell%%:*} "* && " $MATRIX_IN " == *" ${cell#*:} "* && $cell == *:* ]] ||
      { echo "cell $cell is not C:IN with C in ($MATRIX_CONC) and IN in ($MATRIX_IN)"; return 1; }
  done
}
# The bench client's flags against either server: random prompts of $1 tokens, $2 output tokens each
# (--ignore-eos), $3 requests in flight, all sent at once, greedy, seed 0, the tokenizer the
# checkpoint at $CK. Every caller adds its own --num-prompts (and --save-result).
bench_args() { echo "bench serve --base-url http://127.0.0.1:8000 --tokenizer $CK --dataset-name random --ignore-eos --max-concurrency $3 --request-rate inf --seed 0 --temperature 0 --input-len $1 --output-len $2"; }

# vLLM's version, the packages pip installs for it (e2e.sh, start.sh s3), and its image at that version.
export VLLM_VERSION=${VLLM_VERSION:-0.31.0}
# vLLM 0.31.0's torch pins CUDA 13.0 (cuda-toolkit 13.0.3), but nothing pins the nvcc wheel FlashInfer
# compiles its sampling kernels with: pip took 13.5.79, whose headers refuse 13.0's ("CUDA compiler
# and CUDA toolkit headers are incompatible") and the server never came up. Move these with VLLM_VERSION.
export VLLM_PIP=${VLLM_PIP:-"vllm==$VLLM_VERSION nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88"}
export VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v$VLLM_VERSION}

# The quant preset every model is built at: the CUDA build compiles FP8 only.
export QUANT=fp8-dynamic-per-channel
# scratchy's Cargo features for STEM, the binary e2e.sh builds (and the image ships) and s3 builds.
scratchy_features() { echo "nvcc,serve,bench,model/$STEM,quant/$QUANT"; }
# The features tape_dump (backends/cuda/crates/models/tests/tape_dump.rs) takes for STEM.
tape_features() { echo "scratchy-models/$STEM,scratchy-quantizations/$QUANT"; }

# The France request every server answers (e2e.sh's cell, start.sh's first answer): one user turn,
# greedy, at most 32 tokens; $1 the model id. printf, not jq: start.sh ships it into images without jq.
france_body() { printf '{"model":"%s","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32}' "$1"; }

# What a matrix run (or smoke) records for vllm-ref.sh's match key, as /logs/key.json: the checkpoint at
# its revision, $2 the digest of its tokenizer files, $1 the GPU (nvidia-smi's name, memory, MIG mode,
# clock and driver), what pip installs for vLLM, the flags the matrix's vLLM serves at and the
# tokenizer class its tokenizer directory names (which a smoke records too, though it serves none),
# and the client's flags with bench_args's IN, OUT and C unfilled.
# An empty value (a probe that failed) is null: unrecorded. Its fields are the key's required ones.
matrix_key() {
  jq -n --arg checkpoint "$REPO@$REV" --arg tokenizer "$2" --arg gpu "$1" --arg vllm_pip "$VLLM_PIP" \
    --arg vllm_flags "$MATRIX_VLLM_FLAGS" --arg vllm_tokenizer_class "$TOKENIZER_CLASS" --arg client_args "$(bench_args IN OUT C)" \
    '$ARGS.named | map_values(if . == "" then null else . end)'
}

# scratchy's runtime image for STEM (Dockerfile): the one pushed for the commit being measured, SHA,
# to the repository SCRATCHY_IMAGE_REPO (e.g. quay.io/<you>/scratchy-cuda). Both come from the run,
# so every scratchy start run and image size is of the commit it names.
scratchy_image() { echo "$SCRATCHY_IMAGE_REPO:${SHA:0:8}-$STEM"; }
