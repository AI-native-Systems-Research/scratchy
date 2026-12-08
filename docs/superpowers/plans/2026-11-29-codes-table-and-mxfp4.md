# Weight storage formats as one table; MXFP4 experts as its second row

Goal: the gpt-oss metal-bench runs `mlx-community/gpt-oss-20b-OptiQ-4bit` (MXFP4 routed experts,
per-layer 4/8-bit affine attention), and `scratchery/gpt-oss-20b-4bit` is deleted. Adding a weight
format to scratchy becomes one table row plus its dequant shader, not an 11-file hand edit.

## What the checkpoint is

- Section default `{"mode": "mxfp4", "bits": 4, "group_size": 32}`; every listed module is
  MLX-affine (`q/k/o_proj` 8 or 4 bits by layer, `v_proj`, router, embedding 8, `lm_head` 4).
- Routed experts are unlisted, so they are at the section default (mlx-lm's own rule; scratchy's
  `affine_moe_expert_bits` already gives an unlisted bank the section default):
  `experts.{gate,up,down}_proj.weight [32, out, in/8] U32` (E2M1 codes, two per byte),
  `.scales [32, out, in/32] U8` (E8M0 exponents), no `.biases`; plus gpt-oss's linear `.bias`.

## The table

`scratchy_tensors::codes!` declares each MLX storage format once: its config spelling
(`mode` + bits + group), its tensor roles (codes, scale dtype, biases or none) and its packing.
It generates the typed `Codes` value every layer reads — the compiler's expert storage
(`ExpertQuant`), the loader's tensor roles, metal's kernel monomorphization — so a format is one
row, never a match arm per crate. Rows: MLX-affine (bits 2/3/4/8, groups 32/64/128) and MXFP4
(E2M1 codes, E8M0 scale, group 32, no biases).

## Phases (each verified before the next)

1. **Compile.** Parse `mode: "mxfp4"` as a section default. Expert storage is `Codes`
   (`ExpertQuant` holds it). The stem `gpt-oss-20b-optiq-4bit` (the checkpoint's config,
   verbatim) expands; header fixtures check its declarations.
2. **Load.** `GptOssMoELayer` loads MXFP4 banks (codes + U8 scales, no biases).
3. **Decode kernels.** The gather-matvec family (`affine_gather_qmv{,_gated,_combine}`) takes a
   codes policy: affine (scale·q + bias) or MXFP4 (MLX `fp_quantized.h`: E2M1 LUT, E8M0 scale
   read in-kernel). Golden test against MLX `mx.gather_qmm(..., mode="mxfp4")`.
4. **Prefill kernels.** `affine_gather_qmm_t` (and its NAX twin) through the same policy at the
   block loader. Golden test as above.
5. **End to end.** `scr chat` greedy parity against mlx-lm on the checkpoint, base M5 and M5 Max;
   switch `backends/metal/scripts/bench_metal_matrix.sh` and the O2 logits tests; then delete
   `scratchery/gpt-oss-20b-4bit` (after the switch merges).

Follow-ups, their own PRs: `#[metal_kernel]` (KernelId + pipelines + op_abi from one attribute)
and `#[op]` (OpKind + SubOp + shape row + weight kind from one declaration), each proven by an
OUT_DIR diff against main and by the file count of adding an op.
