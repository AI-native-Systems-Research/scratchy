# The prelude: scratchy's standard library, written in the DSL itself.
#
# Every function here is a helper over the primitives (`gemm`, `attention`, the last-axis
# reductions, unary math, layout). Nothing here is an op: the compiler inlines a helper where it
# is called, and the fused region it forms comes back through the shared fold tables. The oracle
# (`oracle.py`) runs this same text under torch, so it is the reference and the spec at once.
#
# A helper whose inputs are all constants (`flow_sigmas`, `rope_grid`, `sinusoidal` of a constant
# step) is evaluated at expansion: no device ever runs its `sin`, `cos` or `linspace`.


def linear(x, w):
    return gemm(x, w) + w.bias


def sigmoid(x):
    return 1 / (1 + exp(-x))


def silu(x):
    return x * sigmoid(x)


def gelu_tanh(x):
    return 0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def layer_norm(x, eps):
    c = x - mean(x)
    return c * rsqrt(mean(c * c) + eps)


def rmsnorm(x, w, eps):
    return x * rsqrt(mean(x * x) + eps) * w


# ── time ──


def sinusoidal(t, dim, max_period=10000.0):
    """The DDPM timestep embedding, cosines first (diffusers `Timesteps(flip_sin_to_cos=True,
    downscale_freq_shift=0)`)."""
    half = dim // 2
    angle = t * exp(-log(max_period) * arange(half) / half)
    return concat([cos(angle), sin(angle)])


def shift_sigma(s, shift):
    return shift * s / (1 + (shift - 1) * s)


def flow_sigmas(steps, shift, train_steps):
    """A flow-matching schedule, `steps` sigmas from 1 down plus a terminal 0 (diffusers
    `FlowMatchEulerDiscreteScheduler.set_timesteps`: the training schedule's last sigma is
    already shifted, and the inference sigmas are shifted again)."""
    last = shift_sigma(1 / train_steps, shift)
    return concat([shift_sigma(linspace(1.0, last, steps), shift), zeros(1)])


# ── space ──


def rope_angles(dim, positions, theta):
    """[len(positions), dim / 2]: each position times each of the band's frequencies."""
    return outer(positions, theta ** (-arange(0, dim, 2) / dim))


def rope_grid(head_dim, frames, height, width, theta=10000.0):
    """3-D rope: a head splits into (t, h, w) bands, each with its own frequencies over its own
    axis of the token grid. [frames * height * width, head_dim / 2], in the grid's row order."""
    hw = 2 * (head_dim // 6)
    t = rope_angles(head_dim - 2 * hw, arange(frames), theta)
    h = rope_angles(hw, arange(height), theta)
    w = rope_angles(hw, arange(width), theta)
    t = expand(reshape(t, [frames, 1, 1, -1]), [frames, height, width, -1])
    h = expand(reshape(h, [1, height, 1, -1]), [frames, height, width, -1])
    w = expand(reshape(w, [1, 1, width, -1]), [frames, height, width, -1])
    return reshape(concat([t, h, w]), [frames * height * width, -1])


def rope(x, angles, heads):
    """Rotate each (even, odd) pair of every head by its row's angle: a complex multiply."""
    x = reshape(x, [rows(x), heads, -1])
    c = reshape(cos(angles), [rows(angles), 1, -1])
    s = reshape(sin(angles), [rows(angles), 1, -1])
    a, b = pairs(x)
    return reshape(interleave(a * c - b * s, a * s + b * c), [rows(x), -1])


def patchify(x, patch):
    """[C, F, H, W] -> one row per patch, [F/pt * H/ph * W/pw, C * pt * ph * pw]: a Conv3d whose
    kernel is its stride is this layout plus a gemm."""
    c, f, h, w = shape(x)
    pt, ph, pw = patch
    x = reshape(x, [c, f // pt, pt, h // ph, ph, w // pw, pw])
    x = permute(x, [1, 3, 5, 0, 2, 4, 6])
    return reshape(x, [(f // pt) * (h // ph) * (w // pw), c * pt * ph * pw])


def unpatchify(x, patch, grid):
    """The inverse layout: rows of [pt * ph * pw * C] (channels last) back to [C, F, H, W]."""
    pt, ph, pw = patch
    f, h, w = grid
    x = reshape(x, [f, h, w, pt, ph, pw, -1])
    x = permute(x, [6, 0, 3, 1, 4, 2, 5])
    return reshape(x, [-1, f * pt, h * ph, w * pw])


# ── umT5 text encoder ──


def relative_bucket(rel, num_buckets, max_distance):
    """T5's bidirectional relative-position bucket of a key `rel` rows after its query: half the
    buckets for each direction; in each, offsets below a quarter of the buckets get one apiece,
    the rest share log-spaced buckets up to `max_distance`, beyond which all share the last."""
    half = num_buckets // 2
    exact = half // 2
    side = half if rel > 0 else 0
    n = abs(rel)
    if n < exact:
        return side + n
    return side + min(exact + int(log(n / exact) / log(max_distance / exact) * (half - exact)), half - 1)


def relative_buckets(length, num_buckets, max_distance):
    """The bucket of every (query, key) pair of `length` rows, row-major: [length * length]."""
    return [relative_bucket(k - q, num_buckets, max_distance) for q in range(length) for k in range(length)]
