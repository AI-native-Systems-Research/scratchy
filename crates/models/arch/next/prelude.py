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


# ── UniPC sampler ──
#
# UniPC's B(h) multistep predictor-corrector (Zhao et al. 2023), as diffusers'
# `UniPCMultistepScheduler` runs a flow-matching model: `use_flow_sigmas`, `predict_x0`,
# `prediction_type="flow_prediction"`, `solver_type="bh2"`, `lower_order_final`,
# `final_sigmas_type="zero"`. Every update is a linear combination of one sample and the history of
# data predictions, and every coefficient depends on the sigma schedule alone: all of this block
# runs at expansion, and a step's device work is the one pointwise region `multistep` forms.


def unipc_flow_sigmas(steps, shift, train_steps):
    """`steps` shifted points of linspace(1, 1/train_steps, steps + 1), then a terminal 0. The first
    shifts to 1 for every shift; it is lowered by 1e-6 so its log-SNR is finite."""
    d = (1 - 1 / train_steps) / steps
    s = shift_sigma(linspace(1.0, 1 - (steps - 1) * d, steps), shift)
    return concat([s - concat([zeros(1) + 1e-6, zeros(steps - 1)]), zeros(1)])


def unipc_timesteps(sigmas, train_steps):
    """The timestep the model sees at each sigma: the whole part of sigma * train_steps."""
    return (sigmas * train_steps) // 1


def log_snr(sigma):
    """A flow sigma's log signal-to-noise ratio (its alpha is 1 - sigma)."""
    return log(1 - sigma) - log(sigma)


def solve(a, b):
    """x with a x = b, by elimination without pivoting: UniPC's systems are Vandermonde in distinct
    nodes, so every leading minor is nonzero."""
    n = len(b)
    a = [list(row) for row in a]
    b = list(b)
    for k in range(n):
        for i in range(k + 1, n):
            f = a[i][k] / a[k][k]
            a[i] = [a[i][j] - f * a[k][j] for j in range(n)]
            b[i] = b[i] - f * b[k]
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        r = b[k]
        for j in range(k + 1, n):
            r = r - a[k][j] * x[j]
        x[k] = r / a[k][k]
    return x


def unipc_update(sigmas, s, order, corrector):
    """One B(h) update of the given order from sigmas[s] to sigmas[s + 1], as `(a, c)`:
    new = a * x + c[0] * m[-1] + c[1] * m[-2] + ..., over the data predictions m, newest first.
    The predictor's newest is m[s]; the corrector runs once m[s + 1] is known, and reads it first."""
    lam = log_snr(sigmas[s])
    h = log_snr(sigmas[s + 1]) - lam
    hh = -h
    rks = [(log_snr(sigmas[s - k]) - lam) / h for k in range(1, order)] + [1.0]
    h_phi_1 = exp(hh) - 1
    b_h = h_phi_1  # bh2
    b = []
    h_phi_k = h_phi_1 / hh - 1
    factorial = 1
    for i in range(1, order + 1):
        b = b + [h_phi_k * factorial / b_h]
        factorial = factorial * (i + 1)
        h_phi_k = h_phi_k / hh - 1 / factorial
    r = [[rk**i for rk in rks] for i in range(order)]
    if corrector:
        rho = [0.5] if order == 1 else solve(r, b)
    else:
        rho = [0.5] if order == 2 else solve([row[:-1] for row in r[:-1]], b[:-1])
    alpha = 1 - sigmas[s + 1]
    w = alpha * b_h
    older = [-w * rho[k] / rks[k] for k in range(order - 1)]
    newest = -alpha * h_phi_1 - sum(older)
    if corrector:
        return sigmas[s + 1] / sigmas[s], [-w * rho[-1], newest + w * rho[-1]] + older
    return sigmas[s + 1] / sigmas[s], [newest] + older


def unipc_coefficients(sigmas, steps, solver_order):
    """Each step's corrector and predictor updates. A step's order warms up from 1 and, with
    `lower_order_final`, never exceeds the steps left; a corrector runs at the previous step's
    order, and step 0's is the identity."""
    orders = [min(solver_order, steps - i, i + 1) for i in range(steps)]
    correct = [(1.0, [])] + [unipc_update(sigmas, i - 1, orders[i - 1], True) for i in range(1, steps)]
    predict = [unipc_update(sigmas, i, orders[i], False) for i in range(steps)]
    return correct, predict


def multistep(update, x, history):
    """a * x + c[0] * history[-1] + c[1] * history[-2] + ...: one linear multistep update."""
    a, c = update
    out = a * x
    for j in range(len(c)):
        out = out + c[j] * history[-1 - j]
    return out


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


# ── wan-vae lane: video convolutions, layout, clamps ──
#
# A convolution is layout plus a gemm: zero padding (a last-axis `concat` over a row-major view),
# a constant im2col `gather` of every tap's row, and one `gemm` against the stored
# `[out, C, kt, kh, kw]` weight. The index is a constant, so it is built at expansion.


def prod(xs):
    p = 1
    for v in xs:
        p = p * v
    return p


def vector(values):
    """A constant vector from a list of numbers (a config list such as a latent mean)."""
    return concat([zeros(1) + v for v in values])


def minimum(a, b):
    return -maximum(-a, -b)


def clamp(x, lo, hi):
    return minimum(maximum(x, lo), hi)


def pad(x, axis, before, after):
    """Zeros before and after `axis`. The axes in front of it are rows and the rest of each row is
    one row-major run, so the padding is a last-axis `concat`."""
    s = shape(x)
    n, run = prod(s[:axis]), prod(s[axis + 1 :])
    lo = reshape(zeros(n * before * run), [n, before * run])
    hi = reshape(zeros(n * after * run), [n, after * run])
    x = concat([lo, reshape(x, [n, s[axis] * run]), hi])
    return reshape(x, [*s[:axis], s[axis] + before + after, *s[axis + 1 :]])


def concat_first(parts):
    """Concatenation along the first axis: the parts' row-major runs end to end."""
    return reshape(concat([reshape(p, [-1]) for p in parts]), [-1, *shape(parts[0])[1:]])


def axis_index(n, axis, rank):
    """`arange(n)` laid along `axis` of a rank-`rank` tensor, every other axis of extent 1."""
    return reshape(arange(n), [n if a == axis else 1 for a in range(rank)])


def window_rows(grid, kernel):
    """[f, h, w, kt * kh * kw]: for each output position of a `grid` and each tap of a `kernel`,
    the tap's row in the grid padded by `kernel - 1` (row-major, taps in (t, h, w) order)."""
    f, h, w = grid
    kt, kh, kw = kernel
    hp, wp = h + kh - 1, w + kw - 1
    out = axis_index(f, 0, 3) * (hp * wp) + axis_index(h, 1, 3) * wp + axis_index(w, 2, 3)
    tap = axis_index(kt, 0, 3) * (hp * wp) + axis_index(kh, 1, 3) * wp + axis_index(kw, 2, 3)
    return reshape(out, [f, h, w, 1]) + reshape(tap, [1, 1, 1, -1])


def causal_conv3d(x, w, kernel):
    """A stride-1 3-D convolution over channels-last `[F, H, W, C]`, causal in time (kt - 1 zero
    frames before the first) and same-size in space (zeros on both sides). A per-frame 2-D
    convolution is the kernel `(1, kh, kw)`."""
    f, h, wd, c = shape(x)
    kt, kh, kw = kernel
    x = pad(pad(pad(x, 0, kt - 1, 0), 1, kh // 2, kh // 2), 2, kw // 2, kw // 2)
    cols = gather(reshape(x, [-1, c]), window_rows((f, h, wd), kernel))
    # [f, h, w, taps, C] -> columns in the weight's (C, kt, kh, kw) order
    return linear(reshape(permute(cols, [0, 1, 2, 4, 3]), [f, h, wd, -1]), w)


def frame_local(block):
    """A mask over rows grouped `block` at a time (a frame's pixels): a row sees its own group."""
    return Mask(0, 1, block)
