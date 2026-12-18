# The Wan2.1 VAE's decoder, in the target language: latents [z_dim, F, H, W] to a video
# [3, 1 + 4 (F - 1), 8 H, 8 W]. The structure is diffusers' `AutoencoderKLWan.decode`
# (`WanDecoder3d` after `post_quant_conv`, then the clamp), checked by `test_wan_vae_parity.py`.
#
# Activations are channels-last rows, `[F, H, W, C]`: a channel norm is a last-axis reduction, a
# 1x1 convolution is a gemm, and a 3x3x3 one is the prelude's `causal_conv3d` (a constant im2col
# gather and a gemm). The reference decodes one latent frame at a time through a feature cache;
# its numbers are the whole clip's (every causal convolution reads the two frames before it, zeros
# before the first, either way; an upsampler's time convolution skips frame 0 either way), so
# this file decodes the clip in one call.
#
# This is the Wan2.1 decoder (`is_residual` false, no `patch_size`); Wan2.2's residual up blocks
# are not written here. The latents' un-normalisation is WanPipeline's, not the VAE's: its
# statistics are the VAE config's, so it is `latents_to_video` below.
#
# Binding times (#1754 E): Const — every im2col index, the frame masks, the latent statistics;
# Step — everything that reads the latents.
from prelude import *

DIM = decoder_base_dim or base_dim
DIMS = [DIM * m for m in [dim_mult[-1]] + dim_mult[::-1]]
TEMPORAL_UP = temporal_downsample[::-1]
FRAMES = 1 + 2 ** sum(TEMPORAL_UP) * (latent_frames - 1)
SCALE = 2 ** (len(dim_mult) - 1)
CUBE = (3, 3, 3)
NORMALIZE_EPS = 1e-12  # `F.normalize`'s floor under a row's L2 norm
LATENT_MEAN = vector(latents_mean)
LATENT_STD = vector(latents_std)


def rms(x, n):
    """`WanRMS_norm`: the channel row over its L2 norm (floored at NORMALIZE_EPS), times sqrt(C)
    and gamma. x * sqrt(C) / max(|x|, eps) is x * rsqrt(max(mean(x^2), eps^2 / C))."""
    c = shape(x)[-1]
    return x * rsqrt(maximum(mean(x * x), NORMALIZE_EPS * NORMALIZE_EPS / c)) * reshape(n.gamma, [-1])


def residual(x, r, shortcut):
    h = linear(x, r.conv_shortcut) if shortcut else x
    x = causal_conv3d(silu(rms(x, r.norm1)), r.conv1, CUBE)
    return causal_conv3d(silu(rms(x, r.norm2)), r.conv2, CUBE) + h


def frame_attention(x, a):
    """One head over each frame's pixels, its q/k/v the thirds of one 1x1 projection."""
    f, h, w, c = shape(x)
    q, k, v = permute(reshape(linear(rms(x, a.norm), a.to_qkv), [f * h * w, 3, c]), [1, 0, 2])
    o = linear(attention(q, k, v, 1, mask=frame_local(h * w)), a.proj)
    return x + reshape(o, [f, h, w, c])


def time_upsample(x, t):
    """Frame 0 stays one frame; every later frame becomes two: a causal (3, 1, 1) convolution over
    frames 1.. makes 2C channels, the first C the earlier of the two."""
    f, h, w, c = shape(x)
    later = causal_conv3d(gather(x, arange(1, f)), t, (3, 1, 1))
    later = reshape(permute(reshape(later, [f - 1, h, w, 2, c]), [0, 3, 1, 2, 4]), [2 * (f - 1), h, w, c])
    return concat_first([gather(x, arange(0, 1)), later])


def space_upsample(x, conv):
    """Nearest 2x (each pixel to a 2x2 block), then a per-frame 3x3 convolution."""
    f, h, w, c = shape(x)
    x = reshape(expand(reshape(x, [f, h, 1, w, 1, c]), [f, h, 2, w, 2, c]), [f, 2 * h, 2 * w, c])
    return causal_conv3d(x, conv, (1, 3, 3))


@forward
def decode(
    z: Tensor[z_dim, latent_frames, latent_height, latent_width],
) -> Tensor[out_channels, FRAMES, SCALE * latent_height, SCALE * latent_width]:
    d = decoder
    x = linear(permute(z, [1, 2, 3, 0]), post_quant_conv)
    x = causal_conv3d(x, d.conv_in, CUBE)
    m = d.mid_block
    x = residual(x, m.resnets[0], False)
    x = residual(frame_attention(x, m.attentions[0]), m.resnets[1], False)

    for i in range(len(dim_mult)):
        up = d.up_blocks[i]
        in_dim = DIMS[i] if i == 0 else DIMS[i] // 2
        for j in range(num_res_blocks + 1):
            x = residual(x, up.resnets[j], j == 0 and in_dim != DIMS[i + 1])
        if i != len(dim_mult) - 1:
            u = up.upsamplers[0]
            if TEMPORAL_UP[i]:
                x = time_upsample(x, u.time_conv)
            x = space_upsample(x, u.resample[1])

    x = causal_conv3d(silu(rms(x, d.norm_out)), d.conv_out, CUBE)
    return permute(clamp(x, -1.0, 1.0), [3, 0, 1, 2])


@pipeline
def latents_to_video(
    latents: Tensor[z_dim, latent_frames, latent_height, latent_width],
) -> Tensor[out_channels, FRAMES, SCALE * latent_height, SCALE * latent_width]:
    """WanPipeline's last step: the DiT's latents back to the VAE's scale by its config's
    per-channel statistics, then decoded."""
    return decode(latents * reshape(LATENT_STD, [-1, 1, 1, 1]) + reshape(LATENT_MEAN, [-1, 1, 1, 1]))
