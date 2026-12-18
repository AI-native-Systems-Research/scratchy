# The oracle for the target language: torch implementations of its PRIMITIVES, and nothing else.
#
# Every helper (`linear`, `layer_norm`, `rope`, `flow_sigmas`, ...) runs from `prelude.py`'s own
# text, and every model from its own file, so the files are the reference and the spec at once.
# What a primitive means here is what the compiler must make it mean on a device.
#
# The oracle computes in float64: it is the exact math, and a comparison against a float32
# reference is then bounded by the reference's rounding alone.
#
# Binding:
#   - a bound name (a config fact) comes from the model's `<stem>.json`: each `from` path is read
#     from the source config it names, and `workload` values are constants;
#   - a weight is addressed by the checkpoint's own module path (`blocks[l].attn1.to_q`), so a
#     state dict binds with no name map. A tensor stored with leading size-1 axes
#     (a `[1, 6, dim]` parameter) is bound without them.
import json
import math
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

DTYPE = torch.float64
HERE = Path(__file__).resolve().parent


# ── weights ──


class Weight:
    """A path into the checkpoint's module tree. Attribute and index access extend the path; any
    use as a tensor resolves it (the path itself, else its `.weight`)."""

    def __init__(self, sd, path):
        self._sd, self._path = sd, path

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Weight(self._sd, f"{self._path}.{name}")

    def __getitem__(self, i):
        return Weight(self._sd, f"{self._path}.{i}")

    def tensor(self):
        for key in (self._path, f"{self._path}.weight"):
            if key in self._sd:
                t = self._sd[key]
                while t.dim() > 1 and t.shape[0] == 1:
                    t = t[0]
                return t
        raise KeyError(f"no checkpoint tensor at `{self._path}`")

    def matrix(self):
        """A gemm operand in the DSL's [K, N] orientation: the stored [out, in...] flattened to
        [out, K] and transposed (a Conv3d whose kernel is its stride is a Linear over its patch)."""
        w = self._sd[f"{self._path}.weight"] if f"{self._path}.weight" in self._sd else self._sd[self._path]
        return w.reshape(w.shape[0], -1).T

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return func(*_resolve(args), **_resolve(kwargs or {}))

    def __iter__(self):
        return iter(self.tensor())

    def __add__(self, o):
        return self.tensor() + _r(o)

    def __radd__(self, o):
        return _r(o) + self.tensor()

    def __sub__(self, o):
        return self.tensor() - _r(o)

    def __rsub__(self, o):
        return _r(o) - self.tensor()

    def __mul__(self, o):
        return self.tensor() * _r(o)

    def __rmul__(self, o):
        return _r(o) * self.tensor()

    def __truediv__(self, o):
        return self.tensor() / _r(o)

    def __neg__(self):
        return -self.tensor()


def _r(x):
    return x.tensor() if isinstance(x, Weight) else x


def _resolve(x):
    if isinstance(x, Weight):
        return x.tensor()
    if isinstance(x, (list, tuple)):
        return type(x)(_resolve(v) for v in x)
    if isinstance(x, dict):
        return {k: _resolve(v) for k, v in x.items()}
    return x


# ── primitives ──


def _math(tfn, mfn):
    return lambda x: tfn(_r(x)) if isinstance(_r(x), torch.Tensor) else mfn(x)


exp = _math(torch.exp, math.exp)
log = _math(torch.log, math.log)
tanh = _math(torch.tanh, math.tanh)
sin = _math(torch.sin, math.sin)
cos = _math(torch.cos, math.cos)
rsqrt = _math(torch.rsqrt, lambda x: 1 / math.sqrt(x))


def maximum(a, b):
    """The elementwise larger of two values, broadcast (Triton's `maximum`). A clamp has a corner,
    and every other pointwise primitive is smooth, so no helper composes it."""
    a, b = _r(a), _r(b)
    if not isinstance(a, torch.Tensor) and not isinstance(b, torch.Tensor):
        return max(a, b)
    a = a if isinstance(a, torch.Tensor) else torch.tensor(a, dtype=DTYPE)
    b = b if isinstance(b, torch.Tensor) else torch.tensor(b, dtype=DTYPE)
    return torch.maximum(a, b)


def gemm(x, w):
    return x @ (w.matrix() if isinstance(w, Weight) else w)


def gather(x, index):
    """Rows of `x` (its first axis) picked by an integer index of any shape: the result is
    `[*shape(index), *shape(x)[1:]]`. #1754 mechanism B's row move; an im2col is a constant one."""
    return _r(x)[torch.as_tensor(_r(index)).long()]


def mean(x):
    """The last-axis mean, kept as an axis of 1 so it broadcasts back over the row."""
    return x.mean(-1, keepdim=True)


def arange(*args):
    return torch.arange(*args, dtype=DTYPE)


def linspace(start, end, steps):
    return torch.linspace(start, end, steps, dtype=DTYPE)


def zeros(n):
    return torch.zeros(n, dtype=DTYPE)


def concat(parts):
    """Concatenation along the last axis."""
    return torch.cat([_r(p) for p in parts], dim=-1)


def outer(a, b):
    return torch.outer(a, b)


def reshape(x, shape):
    return _r(x).reshape(shape)


def expand(x, shape):
    return x.expand(shape)


def permute(x, axes):
    return x.permute(axes)


def rows(x):
    return x.shape[0]


def shape(x):
    return tuple(x.shape)


def pairs(x):
    """The (even, odd) lanes of the last axis."""
    return x[..., 0::2], x[..., 1::2]


def interleave(a, b):
    """The inverse of `pairs`."""
    return torch.stack([a, b], dim=-1).flatten(-2)


class Mask:
    """Key k is visible to query q iff -F <= floor(q/B) - floor(k/B) < P (#1754's mask law);
    `None` for a bound means unbounded. The law is the primitive (`attention` reads it); a
    particular mask (`causal`, the prelude's `frame_local`) is just its three constants."""

    def __init__(self, F, P, B):
        self.F, self.P, self.B = F, P, B

    def visible(self, nq, nk):
        d = torch.arange(nq)[:, None] // self.B - torch.arange(nk)[None, :] // self.B
        ok = torch.ones(nq, nk, dtype=torch.bool)
        if self.F is not None:
            ok &= d >= -self.F
        if self.P is not None:
            ok &= d < self.P
        return ok


bidirectional = Mask(None, None, 1)


def block_causal(block):
    return Mask(0, None, block)


causal = block_causal(1)


def attention(q, k, v, heads, mask, bias=None):
    """Softmax(q k^T / sqrt(head_dim) + bias) v per head, over the keys `mask` makes visible.
    q: [nq, heads * head_dim]; k, v: [nk, heads * head_dim]; `bias`, an additive score term,
    is [heads, nq, nk] or broadcasts to it (a relative-position table, a key's padding)."""
    nq, nk = q.shape[0], k.shape[0]
    q, k, v = (t.reshape(t.shape[0], heads, -1).transpose(0, 1) for t in (q, k, v))
    m = None if mask is bidirectional else mask.visible(nq, nk)
    if bias is not None:
        b = _r(bias).expand(heads, nq, nk)
        m = b if m is None else b.masked_fill(~m, -math.inf)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    return o.transpose(0, 1).reshape(nq, -1)


# ── declarations ──


class Tensor:
    """`Tensor[d0, d1, ...]`: an argument's shape, every extent a constant. The oracle checks it."""

    def __class_getitem__(cls, dims):
        return _Shape(dims if isinstance(dims, tuple) else (dims,))


class _Shape:
    def __init__(self, dims):
        self.dims = tuple(int(d) for d in dims)

    def check(self, what, t):
        if tuple(t.shape) != self.dims:
            raise ValueError(f"{what}: shape {tuple(t.shape)}, declared {self.dims}")


Const = object()


def _checked(fn):
    import inspect

    sig = inspect.signature(fn)

    def call(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        for name, value in bound.arguments.items():
            ann = sig.parameters[name].annotation
            if isinstance(ann, _Shape):
                ann.check(f"{fn.__name__}({name})", value)
                bound.arguments[name] = value.to(DTYPE)
        out = fn(*bound.args, **bound.kwargs)
        if isinstance(sig.return_annotation, _Shape):
            sig.return_annotation.check(f"{fn.__name__} -> ", out)
        return out

    call.__name__ = fn.__name__
    return call


forward = _checked
pipeline = _checked

PRIMITIVES = {
    name: value
    for name, value in dict(globals()).items()
    if name
    in {
        "exp", "log", "tanh", "sin", "cos", "rsqrt", "maximum", "gemm", "gather", "mean",
        "arange", "linspace", "zeros", "concat", "outer", "reshape", "expand", "permute", "rows",
        "shape", "pairs", "interleave", "attention", "Mask", "bidirectional", "block_causal",
        "causal", "Tensor", "Const", "forward", "pipeline",
    }
}


# ── loading ──


def _json_path(obj, dotted):
    for part in dotted.split("."):
        obj = obj[int(part)] if isinstance(obj, (list, tuple)) else obj[part]
    return obj


def bounds(stem, sources, workload=None):
    """The bound names of `<stem>.json`: each source section read from `sources[section]` (a
    config dict), then the workload constants, `workload` overriding them."""
    spec = json.loads((HERE / f"{stem}.json").read_text())
    out = {}
    for section, entries in spec.items():
        if section.startswith("_") or section == "workload":
            continue
        for e in entries:
            out[e["name"]] = _json_path(sources[section], e["from"])
    out.update(spec.get("workload", {}))
    out.update(workload or {})
    return out


def load(stem, bound, state_dict):
    """Run `prelude.py` and `<stem>.py` over the primitives, the bound names and the weights;
    return the model file's namespace."""
    sd = {k: v.detach().to(DTYPE) for k, v in state_dict.items()}
    roots = {k.split(".")[0] for k in sd}
    clash = roots & set(bound)
    if clash:
        raise ValueError(f"names both bound and weights: {sorted(clash)}")

    prelude = types.ModuleType("prelude")
    prelude.__dict__.update(PRIMITIVES)
    exec(compile((HERE / "prelude.py").read_text(), str(HERE / "prelude.py"), "exec"), prelude.__dict__)

    env = dict(PRIMITIVES)
    env.update(bound)
    env.update({r: Weight(sd, r) for r in roots})
    saved = sys.modules.get("prelude")
    sys.modules["prelude"] = prelude
    try:
        path = HERE / f"{stem}.py"
        exec(compile(path.read_text(), str(path), "exec"), env)
    finally:
        if saved is None:
            del sys.modules["prelude"]
        else:
            sys.modules["prelude"] = saved
    return types.SimpleNamespace(**env)
