# Wan2.1 text-to-video: the DiT and its classifier-free-guided flow-matching loops (Euler, and the
# published UniPC), in the target language. The structure is Wan's (`wan/modules/model.py`), checked against diffusers'
# `WanTransformer3DModel` and `WanPipeline` by `test_wan2_1_parity.py`.
#
# This is the end state of #1754: a world model is this file plus its config facts
# (`wan2-1.json`). No op is named here that a target implements for Wan; every helper is plain
# Python over the prelude's primitives. A weight is addressed exactly as the checkpoint's module
# tree names it (`blocks[l].attn1.to_q`), so the file needs no name map.
#
# What the compiler will stage, by binding time (#1754 mechanism E), with no annotation from the
# author:
#   Const    SIGMAS, UNIPC_SIGMAS, UNIPC_TIMESTEPS, UNIPC_CORRECT, UNIPC_PREDICT, ANGLES (and their
#            cos/sin), the patchify/unpatchify layouts
#   Load     the time embedding and its six modulation rows for each step: weights x constants
#   Request  the text projection and each layer's cross-attention K/V
#   Step     everything that reads the latents
from prelude import *

PATCH = (patch_t, patch_h, patch_w)
GRID = (latent_frames // patch_t, latent_height // patch_h, latent_width // patch_w)
SIGMAS = flow_sigmas(sample_steps, sample_shift, num_train_timesteps)
UNIPC_SIGMAS = unipc_flow_sigmas(sample_steps, sample_shift, num_train_timesteps)
UNIPC_TIMESTEPS = unipc_timesteps(UNIPC_SIGMAS, num_train_timesteps)
UNIPC_CORRECT, UNIPC_PREDICT = unipc_coefficients(UNIPC_SIGMAS, sample_steps, solver_order)
ANGLES = rope_grid(head_dim, GRID[0], GRID[1], GRID[2])


def modulate(x, shift, scale):
    return layer_norm(x, eps) * (1 + scale) + shift


def self_attn(x, a):
    q = rope(rmsnorm(linear(x, a.to_q), a.norm_q, eps), ANGLES, num_heads)
    k = rope(rmsnorm(linear(x, a.to_k), a.norm_k, eps), ANGLES, num_heads)
    v = linear(x, a.to_v)
    return linear(attention(q, k, v, num_heads, mask=bidirectional), a.to_out[0])


def cross_attn(x, text, a):
    q = rmsnorm(linear(x, a.to_q), a.norm_q, eps)
    k = rmsnorm(linear(text, a.to_k), a.norm_k, eps)
    v = linear(text, a.to_v)
    return linear(attention(q, k, v, num_heads, mask=bidirectional), a.to_out[0])


def feed_forward(x, f):
    return linear(gelu_tanh(linear(x, f.net[0].proj)), f.net[2])


@forward
def dit(
    x: Tensor[in_channels, latent_frames, latent_height, latent_width],
    t: Const,
    text: Tensor[text_len, text_dim],
) -> Tensor[out_channels, latent_frames, latent_height, latent_width]:
    c = condition_embedder
    temb = linear(silu(linear(sinusoidal(t, freq_dim), c.time_embedder.linear_1)), c.time_embedder.linear_2)
    mods = reshape(linear(silu(temb), c.time_proj), [6, -1])
    text = linear(gelu_tanh(linear(text, c.text_embedder.linear_1)), c.text_embedder.linear_2)

    h = linear(patchify(x, PATCH), patch_embedding)
    for l in range(num_layers):
        b = blocks[l]
        shift, scale, gate, c_shift, c_scale, c_gate = b.scale_shift_table + mods
        h = h + self_attn(modulate(h, shift, scale), b.attn1) * gate
        h = h + cross_attn(layer_norm(h, eps) * b.norm2 + b.norm2.bias, text, b.attn2)
        h = h + feed_forward(modulate(h, c_shift, c_scale), b.ffn) * c_gate

    shift, scale = scale_shift_table + temb
    return unpatchify(linear(modulate(h, shift, scale), proj_out), PATCH, GRID)


@pipeline
def text_to_video(
    prompt: Tensor[text_len, text_dim],
    negative: Tensor[text_len, text_dim],
    noise: Tensor[in_channels, latent_frames, latent_height, latent_width],
) -> Tensor[out_channels, latent_frames, latent_height, latent_width]:
    x = noise
    for step in range(sample_steps):
        t = SIGMAS[step] * num_train_timesteps
        cond = dit(x, t, prompt)
        uncond = dit(x, t, negative)  # same tape, same constants: one play over two sequences
        x = x + (SIGMAS[step + 1] - SIGMAS[step]) * (uncond + guidance_scale * (cond - uncond))
    return x


@pipeline
def text_to_video_unipc(
    prompt: Tensor[text_len, text_dim],
    negative: Tensor[text_len, text_dim],
    noise: Tensor[in_channels, latent_frames, latent_height, latent_width],
) -> Tensor[out_channels, latent_frames, latent_height, latent_width]:
    """The published sampler: UniPC's predictor-corrector over the same guided DiT. The DiT sees
    the predicted sample `x`; its data prediction joins the history, corrects the previous step's
    sample, and the predictor steps from the corrected one. Only the last `solver_order + 1` data
    predictions are ever read again."""
    x = noise
    corrected = noise
    data = []
    for step in range(sample_steps):
        t = UNIPC_TIMESTEPS[step]
        cond = dit(x, t, prompt)
        uncond = dit(x, t, negative)
        data = data + [x - UNIPC_SIGMAS[step] * (uncond + guidance_scale * (cond - uncond))]
        corrected = multistep(UNIPC_CORRECT[step], corrected, data)
        x = multistep(UNIPC_PREDICT[step], corrected, data)
    return x
