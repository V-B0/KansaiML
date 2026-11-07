import math
import random as _random

from . import _core as core
from ._core import randn, zeros


# dtypes the fused kernels take: float32 directly, float16/bfloat16 computed in float32 and rounded once
_FUSED_DTYPES = (core.DType.float32, core.DType.float16, core.DType.bfloat16)
_LOWP_DTYPES = (core.DType.float16, core.DType.bfloat16)

def _linear(x, w, b=None, gelu=False, residual=None):
    """[residual +] [gelu(] x.matmul(w) [+ b] [)]: core.linear for tensors (fused on the GPU in float16/bfloat16, with the
    separate ops' bits), the separate ops for anything else (kir's tracing placeholders)."""
    if isinstance(x, core.Tensor):
        return core.linear(x, w, b, gelu, residual)
    y = x.matmul(w)
    if b is not None:
        y = y.add(b)
    if gelu:
        y = y.gelu()
    return y if residual is None else residual.add(y)


# the last few masks _is_causal_mask has looked at (kept alive, so an id isn't reused while it's listed)
_CAUSAL_MASKS = []


def _is_causal_mask(mask, tq, tk):
    """Whether an additive attention mask is a causal one for (tq, tk) scores: leading axes of size 1, 0.0 where key j
    <= query i, and at most -1e9 (or -inf) above. Such a mask zeroes every probability above the diagonal, so the
    fused kernel can skip those keys instead of adding them (core.attention's `causal`): the same result, half the
    work. Remembered per mask object: masks are constants in practice, and one changed in place after its first use
    here would be misread."""
    for m, a, b, r in _CAUSAL_MASKS:
        if m is mask and a == tq and b == tk:
            return r
    r = False
    shape = list(mask.shape)
    if shape[-2:] == [tq, tk] and all(n == 1 for n in shape[:-2]) and mask.dtype == core.DType.float32 and \
            not mask.requires_grad:
        import array
        vals = array.array("f")
        vals.frombytes(mask.tobytes())
        r = all((vals[i * tk + j] == 0.0) if j <= i else (vals[i * tk + j] <= -1e9)
                for i in range(tq) for j in range(tk))
    _CAUSAL_MASKS.append((mask, tq, tk, r))
    del _CAUSAL_MASKS[:-8]
    return r


class Module:
    # Class-level default: every instance starts in training mode
    # without needing Module.__init__ to run (no subclass here calls
    # super().__init__() -- they set their own attributes directly --
    # so this can't live as an instance attribute set in __init__).
    # train()/eval() below shadow it with a real instance attribute.
    training = True

    def parameters(self):
        return [t for _, t in self.named_parameters()]

    def named_parameters(self, prefix: str = ""):
        """Yields (name, tensor) for every trainable parameter,
        name-qualified by attribute path -- "layers.0.weight" for the
        first sub-layer of a Sequential, say. Same recursion
        parameters() already did, just keeping the path that gets there
        instead of discarding it. That path is exactly what
        kansai.serialize needs to match a saved tensor back to the
        right attribute on load -- a flat, order-dependent list (what
        parameters() alone gives you) has no name to check a checkpoint
        against, only a position, which breaks the moment two model
        definitions differ in ways that don't change parameter count
        (a reordered layer, an extra non-trainable bumper)."""
        for key, value in vars(self).items():
            if isinstance(value, core.Tensor) and value.requires_grad:
                yield (f"{prefix}{key}", value)
            elif isinstance(value, Module):
                yield from value.named_parameters(f"{prefix}{key}.")
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield from item.named_parameters(f"{prefix}{key}.{i}.")

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def to(self, dtype):
        """Converts every parameter of this module (and of every sub-module named_parameters() reaches) to
        `dtype` -- `model.to(kansai.bfloat16)` -- in place, and returns the module. Each parameter becomes a new
        leaf tensor in the new dtype; create the optimizer afterwards, since it holds the parameters it was given.
        Tensors that need no gradient (masks, BatchNorm's running statistics) are left as they are.

        With bfloat16 or float16 parameters, every op computes in float32 and rounds its result once to that
        dtype, and the graph stores activations at 2 bytes (core/src/DTypeDispatch.hpp); the loss stays float32.
        """
        def convert(owner):
            for key, value in list(vars(owner).items()):
                if isinstance(value, core.Tensor) and value.requires_grad:
                    t = value.detach().to(dtype)
                    t._set_requires_grad(True)
                    setattr(owner, key, t)
                elif isinstance(value, Module):
                    convert(value)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        if isinstance(item, Module):
                            convert(item)
        convert(self)
        return self

    def train(self, mode: bool = True):
        """Sets this module (and every sub-Module reachable the same
        way named_parameters() reaches them) to training mode, for
        BatchNorm's own use -- it behaves differently in the two modes
        (normalizing by the CURRENT batch's own statistics vs by the
        running statistics accumulated over previous training batches)
        and needs a real, explicit signal for which one applies, not an
        implicit one inferred from whether .backward() happens to get
        called afterward."""
        self.training = mode
        for value in vars(self).values():
            if isinstance(value, Module):
                value.train(mode)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, seed: int = 0):
        std = 1.0 / math.sqrt(in_features)
        self.weight = randn([in_features, out_features], std=std, requires_grad=True, seed=seed)
        self.bias = zeros([out_features], requires_grad=True)

    def forward(self, x):
        # x.matmul(weight).add(bias); with GPU compute on and float16/bfloat16 operands, one product whose epilogue adds
        # the bias with the same rounding (core.linear): the same bits, one pass over the output instead of three
        return _linear(x, self.weight, self.bias)


class PackedLinear(Module):
    """A frozen, compressed `Linear`: the weight lives as a `PackedWeight`
    (4-8 bits per weight, see `kansai.compress`) and `forward` multiplies
    by it WITHOUT expanding it back to float32 -- so a model's memory and
    its per-token memory traffic shrink by the compression ratio. The
    gradient flows to the input only (the weight is a constant), which is
    what training small adapters over a quantized base needs.

    Weight layout is (out_features, in_features), the Hugging Face
    convention, not `Linear`'s (in, out); `from_linear` does the
    conversion."""

    def __init__(self, weight, bias=None):
        self.weight = weight          # core.PackedWeight
        self.bias = bias              # frozen float32 (out_features,) or None
        self.out_features, self.in_features = weight.shape

    @classmethod
    def from_linear(cls, linear, fmt="q4nl", group=64, clip_search=True):
        w = linear.weight.detach().transpose(0, 1)          # (out, in)
        in_features = w.shape[1]
        for g in (group, 64, 32):
            if in_features % g == 0:
                break
        else:
            raise ValueError(f"in_features={in_features} is not a multiple of 32; cannot pack")
        bias = linear.bias.detach() if getattr(linear, "bias", None) is not None else None
        return cls(core.PackedWeight.quantize(w, fmt, g, clip_search), bias)

    def forward(self, x):
        y = core.packed_matmul(x, self.weight)
        return y.add(self.bias) if self.bias is not None else y


class MonarchLinear(Module):
    """A structured replacement for `Linear`: the (in x out) dense matrix is replaced by a product of two
    block-diagonal matrices with a transpose between them (a "Monarch" matrix, Dao et al. 2022). Stored
    parameters: `nblocks * (in/nblocks) * mid + mid * nblocks * (out/mid)` instead of `in * out` -- with
    `in = out = n` and `nblocks = mid = sqrt(n)`, `2 * n^1.5`, so a 4096-wide layer keeps 128k parameters
    where a dense one holds 16M. The compute shrinks the same way (two batched small matmuls).

    This is the honest, buildable cousin of "generate the weights from a tiny description": the weights
    ARE a small set of parameters, expanded by structure instead of stored; the trade is that a structured
    layer can only represent the matrices that structure allows, so its capacity is bounded by its REAL
    parameter count, not its virtual width.

        x (.., in) -> (.., nblocks, in/nblocks) -> per-block (in/nblocks -> mid) -> swap the block and
        feature axes -> per-block (nblocks -> out/mid) -> (.., out)
    """

    def __init__(self, in_features: int, out_features: int, nblocks: int, mid: int = None, seed: int = 0):
        mid = mid or nblocks
        if in_features % nblocks or out_features % mid:
            raise ValueError(f"in_features={in_features} must divide by nblocks={nblocks} and out_features={out_features} by mid={mid}")
        self.in_features, self.out_features, self.nblocks, self.mid = in_features, out_features, nblocks, mid
        b2, o = in_features // nblocks, out_features // mid
        # each stage preserves variance: std = 1/sqrt(fan_in of that stage)
        self.a = randn([nblocks, b2, mid], std=1.0 / math.sqrt(b2), requires_grad=True, seed=seed)
        self.b = randn([mid, nblocks, o], std=1.0 / math.sqrt(nblocks), requires_grad=True, seed=seed + 1)
        self.bias = zeros([out_features], requires_grad=True)

    def num_parameters(self) -> int:
        return self.a.numel() + self.b.numel() + self.bias.numel()

    def forward(self, x):
        lead = list(x.shape[:-1])
        n = 1
        for d in lead:
            n *= d
        nb, mid = self.nblocks, self.mid
        h = x.reshape([n, nb, 1, self.in_features // nb]).matmul(self.a)          # (n, nb, 1, mid)
        h = h.reshape([n, nb, mid]).transpose(1, 2).reshape([n, mid, 1, nb])     # (n, mid, 1, nb)
        y = h.matmul(self.b).reshape(lead + [self.out_features])                  # (n, mid, 1, o) -> (.., out)
        return y.add(self.bias)

    def to_dense(self):
        """The equivalent dense (in, out) matrix, for tests and inspection (not for use in training)."""
        nb, mid = self.nblocks, self.mid
        eye = core.from_flat([1.0 if i == j else 0.0 for i in range(self.in_features) for j in range(self.in_features)],
                             [self.in_features, self.in_features])
        return self.forward(eye).sub(self.bias)


class Conv2d(Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, seed: int = 0):
        self.stride = stride
        self.padding = padding
        fan_in = in_channels * kernel_size * kernel_size
        std = 1.0 / math.sqrt(fan_in)
        self.weight = randn([out_channels, in_channels, kernel_size, kernel_size],
                             std=std, requires_grad=True, seed=seed)
        self.bias = zeros([out_channels], requires_grad=True)

    def forward(self, x):
        return x.conv2d(self.weight, self.bias, self.stride, self.padding)


class Conv1d(Module):
    """1D convolution over `(N, Cin, L)` sequence data (audio,
    time-series, genomic sequences -- anywhere `Conv2d`'s image-shaped
    `(N, C, H, W)` doesn't fit), for the same reason `AvgPool2d` above
    is a pure composition rather than its own kernel: 1D convolution is
    exactly 2D convolution with the height axis fixed at 1, so this
    needs zero new kernels, zero new `GradNode` work, and zero new KIR
    nodes -- `(N, Cin, L)` reshapes to `(N, Cin, 1, L)`, the weight is
    stored pre-shaped `(Cout, Cin, 1, K)`, `Conv2d`'s own backward
    (already correct, already tested) does the rest, and the result
    reshapes back down to `(N, Cout, Lout)`.

    The one genuine wrinkle: `Tensor::conv2d` takes a single scalar
    `stride`/`padding` applied to BOTH spatial axes, but the dummy
    height axis must stay exactly 1 (padding it, or striding across it,
    would silently grow a second axis this class was never asked to
    produce) while `padding`/`stride` apply to the LENGTH axis only,
    per Conv1d's own actual semantics. Resolved by padding the length
    axis manually (zero tensors concatenated on both sides) BEFORE
    calling `conv2d` with `padding=0` on the already-padded input --
    `Conv2d`'s own padding argument is never asked to touch the height
    axis at all, side-stepping the mismatch instead of fighting it.

    That manual `cat`, unlike every other op this class uses, does NOT
    auto-coerce a freshly-built real `core.Tensor` constant against a
    `TraceValue` the way binary ops (`add`/`sub`/`mul`/`div`, via
    `TraceValue._coerce`) do -- `cat` is module-level and n-ary, no
    single `self` to hang that coercion off of, so `core.cat`/`kir.cat`
    each require ALL their arguments to already be the same kind of
    object. `forward` below branches on `isinstance(x, core.Tensor)`
    for exactly this one line, calling whichever `cat` (and explicitly
    coercing the zero-pad constant via `TraceValue._coerce`, the same
    private mechanism every other op already goes through internally)
    matches the world `x` is actually in -- eager or traced.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, seed: int = 0):
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        fan_in = in_channels * kernel_size
        std = 1.0 / math.sqrt(fan_in)
        self.weight = randn([out_channels, in_channels, 1, kernel_size],
                             std=std, requires_grad=True, seed=seed)
        self.bias = zeros([out_channels], requires_grad=True)

    def forward(self, x):
        N, Cin, L = x.shape
        x4d = x.reshape([N, Cin, 1, L])
        if self.padding > 0:
            pad_vals = core.zeros([N, Cin, 1, self.padding])
            if isinstance(x, core.Tensor):
                x4d = core.cat([pad_vals, x4d, pad_vals], 3)
            else:
                from . import kir as _kir
                pad = x4d._coerce(pad_vals)
                x4d = _kir.cat([pad, x4d, pad], 3)
        out4d = x4d.conv2d(self.weight, self.bias, self.stride, 0)
        Nout, Cout, _, Lout = out4d.shape
        return out4d.reshape([Nout, Cout, Lout])


class AvgPool2d(Module):
    """Non-overlapping average pooling only (`stride` fixed equal to
    `kernel_size`, unlike Conv2d's independent stride) -- the common
    case, and the one a pure reshape-based composition can express
    exactly. `(N, C, H, W)` -> reshape to `(N, C, H/k, k, W/k, k)` (a
    real row-major reshape, not a relayout: decomposing `H` into
    `(H/k, k)` this way lands `kh` exactly inside one pooling window,
    verified against a hand-computed 4x4 example before relying on it)
    -> `mean(dim)` over the two `k`-sized axes, one at a time (mean
    over a 2D window separates into two sequential 1D means exactly --
    not an approximation). Composed entirely from already-existing,
    already-traceable ops (`reshape`, `mean(dim)`), so -- unlike
    `MaxPool2d` below -- this needed no new kernel, `GradNode`, or KIR
    work at all: it traces, fuses, and differentiates through `kir.grad`
    for free, the same payoff `LayerNorm` already got from being a pure
    composition. Requires `H` and `W` to divide evenly by
    `kernel_size` -- true for the deliberately-scoped case this covers,
    not handled otherwise (padding to make it true is the caller's own
    job, e.g. via a `Conv2d` upstream sized to land on an exact
    multiple).
    """

    def __init__(self, kernel_size: int):
        self.kernel_size = kernel_size

    def forward(self, x):
        if len(x.shape) != 4:
            raise ValueError(f"AvgPool2d: expected a 4D (N, C, H, W) input, got shape {list(x.shape)}")
        n, c, h, w = x.shape
        k = self.kernel_size
        if h % k != 0 or w % k != 0:
            raise ValueError(f"AvgPool2d: kernel_size={k} must divide both H={h} and W={w} evenly")
        ho, wo = h // k, w // k
        return x.reshape([n, c, ho, k, wo, k]).mean(5).mean(3)


class MaxPool2d(Module):
    """Unlike AvgPool2d above, this is a real, dedicated C++ op
    (Tensor.max_pool2d), not a composition -- see its own declaration in
    core/include/kansai/Tensor.hpp for why reusing the existing (and
    deliberately non-differentiable) max(dim) here would have been a
    correctness trap, not a shortcut. Independent kernel_size/stride
    (unlike AvgPool2d, which only covers the exact-tiling
    stride==kernel_size case) -- stride defaults to kernel_size,
    matching every real MaxPool2d's own default."""

    def __init__(self, kernel_size: int, stride: int = None):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size

    def forward(self, x):
        return x.max_pool2d(self.kernel_size, self.stride)


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class GELU(Module):
    """The exact formulation (via erf), not the tanh-based approximation
    some frameworks default to -- see Tensor::gelu's own declaration in
    core/include/kansai/Tensor.hpp for why."""

    def forward(self, x):
        return x.gelu()


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01):
        self.negative_slope = negative_slope

    def forward(self, x):
        return x.leaky_relu(self.negative_slope)


class Softmax(Module):
    def __init__(self, dim: int):
        self.dim = dim

    def forward(self, x):
        return x.softmax(self.dim)


class Dropout(Module):
    """Inverted dropout: zeros each element independently with
    probability `p` during training, scaling the survivors by
    `1/(1-p)` so the expected value stays the same either way (the
    modern convention -- eval mode is then a plain identity, not a
    separate `* (1-p)` rescale). Identity in eval mode (see
    Module.train()/eval()) or when `p == 0`, matching the mathematical
    definition exactly, not approximately.

    The mask is a real Tensor with requires_grad=False, so dropout's own
    backward needs no dedicated kernel or GradNode at all: `x.mul(mask)`
    is already correctly differentiable (mul's existing backward routes
    the gradient through the same mask that zeroed the forward pass,
    exactly dropout's own true gradient), the same "composed from an
    already-differentiable op" payoff softmax/LayerNorm/AvgPool2d above
    already got.

    Mask generation goes through Python's stdlib `random` (not a kernel)
    -- fine at the sizes this project's own tests and MNIST benchmark
    run at, a real, un-optimized cost (one Python-level random draw per
    element, every forward call in training mode) at a size large enough
    for that to matter; a C++ RNG-based kernel is real, unattempted
    future work.

    KIR-traceable, with a real caveat worth stating plainly: tracing
    calls this during the ONE trace, generating ONE fixed mask that gets
    baked into the graph as a constant -- correct for a single traced
    run, but a graph cached and re-run multiple times (`kir.run_fused`/
    `kir.run_metal` on the same fused graph object, say) would reuse
    that SAME mask every call, not draw a fresh one -- silently defeating
    dropout's own point across repeated calls to one cached graph. Not a
    concern for ordinary eager use (a fresh Python-level forward() call
    each time, each with a fresh mask), which is how this project's own
    training loops actually call it.
    """

    def __init__(self, p: float = 0.5):
        assert 0.0 <= p < 1.0, f"Dropout: p must be in [0, 1), got {p}"
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        n = 1
        for d in x.shape:
            n *= d
        keep_prob = 1.0 - self.p
        mask_vals = [1.0 / keep_prob if _random.random() > self.p else 0.0 for _ in range(n)]
        mask = core.from_flat(mask_vals, list(x.shape))
        return x.mul(mask)


class LayerNorm(Module):
    """Normalizes over the LAST axis only -- (..., num_features) for
    any leading shape -- the common case every transformer's own
    LayerNorm actually uses (normalizing just the embedding dimension,
    not several axes jointly). A pure composition of existing ops
    (mean(dim), sub, mul, div, sqrt, add), all already broadcasting-
    aware, so this needed no new kernel, GradNode, KIR op, or vjp rule
    of its own -- the same "nothing but existing primitives" shape
    softmax/cross_entropy/mean(dim) itself already took."""

    def __init__(self, num_features: int, eps: float = 1e-5):
        self.num_features = num_features
        self.eps = eps
        self.weight = core.ones([num_features], requires_grad=True)
        self.bias = core.zeros([num_features], requires_grad=True)

    def forward(self, x):
        if x.dtype in _FUSED_DTYPES and self.weight.dtype in _FUSED_DTYPES:
            # One fused kernel and one backward node; same forward arithmetic as the composition below
            # (tests/test_train_kernels.py checks the bits). float16/bfloat16 run it in float32 and round once.
            return core.layer_norm(x, self.weight, self.bias, self.eps)
        return self.forward_composed(x)

    def forward_composed(self, x):
        dim = len(x.shape) - 1
        eps_t = core.from_flat([self.eps], [1])
        mean = x.mean(dim, keepdim=True)
        centered = x.sub(mean)
        var = centered.mul(centered).mean(dim, keepdim=True)  # biased (divide by N), matching every real LayerNorm
        normalized = centered.div(var.add(eps_t).sqrt())
        return normalized.mul(self.weight).add(self.bias)


class MultiHeadAttention(Module):
    """Standard scaled dot-product multi-head attention ("Attention Is
    All You Need"): `softmax(Q W_q (K W_k)^T / sqrt(d_k)) (V W_v) W_o`,
    split across `num_heads` independent heads. General cross-attention
    (`query`, `key`, `value` may be different tensors, and `key`/`value`
    may have a different sequence length than `query`) -- ordinary
    self-attention is just `mha(x, x, x)`.

    Only reachable now because two things this project just built landed
    together: batched matmul (this section's own previous entry -- Q/K/V
    here are 4D, `(batch, num_heads, seq, d_k)`, and every matmul below
    is genuinely batched over `(batch, num_heads)`, not a Python-level
    loop over 2D calls) and `softmax(dim)` (a few sections back). Every
    other piece -- splitting/merging heads via `reshape` + `transpose`,
    the `1/sqrt(d_k)` scale via the same shape-`[1]`-broadcast-constant
    idiom `Adam`/`BatchNorm1d` already use, the optional additive mask
    -- was already sitting there waiting to be composed; this class adds
    no new kernel, `GradNode`, or KIR work of its own at all, the same
    "pure composition" payoff `LayerNorm`/`softmax`/`AvgPool2d` above
    already got, now compounding across all of them at once.

    `mask`, if given, is ADDITIVE (broadcast-added to the raw scores
    before `softmax`, typically `0` where allowed and a large negative
    number -- not literal `-inf`, which would produce `NaN` the moment
    every score in a row is masked and `softmax`'s `exp(0)` values all
    still sum to a real, if tiny, number -- where forbidden, e.g. a
    causal mask for a decoder). The additive-mask convention (rather
    than a boolean mask selecting positions) is deliberate, not just
    convenient: Kansai has no `where`/comparison-op/boolean-masking
    primitive yet, so an additive mask -- expressible with `add`, which
    already exists and is already broadcasting-aware -- is what makes
    masking possible AT ALL right now, not a stylistic preference over
    an equally-easy alternative.

    Fully traceable AND differentiable via `kir.grad` now (not just
    eager `.backward()`): `kir.grad`'s matmul vjp rule used to be
    2D-only, which would have hit every batched matmul in this class
    (Q/K/V are 4D throughout), but that gap has since closed -- see
    kir.py's own `_vjp_matmul`, which now picks between the original
    2D-only path and a batched `batched_matmul_nt`/`_tn` +
    `reduce_to_shape` path using the same 2D-shape check
    `TraceValue.matmul`'s own forward pass uses. Verified directly:
    tracing a full `MultiHeadAttention.forward` call and differentiating
    it through `kir.grad` produces the identical gradient eager
    `.backward()` does.
    """

    def __init__(self, d_model: int, num_heads: int, seed: int = 0, fused="auto"):
        # fused: True -- one core.attention kernel (on the GPU it never stores the (seq_q, seq_k) scores); False -- the
        # separate ops below; "auto" -- fused for float16/bfloat16 with GPU compute on, outside fixed-order mode, so
        # no float32 or fixed-order result changes. The two agree to rounding, not bit for bit.
        self.fused = fused
        if d_model % num_heads != 0:
            raise ValueError(f"MultiHeadAttention: d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        std = 1.0 / math.sqrt(d_model)
        self.w_q = randn([d_model, d_model], std=std, requires_grad=True, seed=seed)
        self.w_k = randn([d_model, d_model], std=std, requires_grad=True, seed=seed + 1)
        self.w_v = randn([d_model, d_model], std=std, requires_grad=True, seed=seed + 2)
        self.w_o = randn([d_model, d_model], std=std, requires_grad=True, seed=seed + 3)

    def _split_heads(self, x, batch, seq):
        # (batch, seq, d_model) -> (batch, num_heads, seq, d_k). Reshape
        # first (splitting d_model into (num_heads, d_k), a real
        # row-major reshape, not a relayout) then transpose seq and
        # num_heads into place -- a genuine data permutation, so the
        # RESULT is freshly contiguous, unlike PyTorch's own transpose
        # (Kansai has no non-contiguous-view concept at all, so there's
        # no separate .contiguous() step needed before the reshape two
        # calls later merges the heads back).
        return x.reshape([batch, seq, self.num_heads, self.d_k]).transpose(1, 2)

    def _merge_heads(self, x, batch, seq):
        # The exact inverse of _split_heads.
        return x.transpose(1, 2).reshape([batch, seq, self.d_model])

    def forward(self, query, key, value, mask=None, residual=None):
        # residual, if given, is added to the output (a transformer block's skip connection), inside the output
        # projection's product where that is fused (core.linear): residual.add(output), bit for bit
        batch, seq_q, _ = query.shape
        _, seq_k, _ = key.shape

        q, k, v = query.matmul(self.w_q), key.matmul(self.w_k), value.matmul(self.w_v)
        if self.fused is True or (self.fused == "auto" and q.dtype in _LOWP_DTYPES and core.gpu_compute() and
                                  not core.fixed_order()):
            # the fused kernel reads the projections as they are, (batch, seq, heads * d_k), and writes the merged
            # layout: no head split or merge (heads=...); the same bits as on split heads
            scale = 1.0 / math.sqrt(self.d_k)
            causal = mask is not None and _is_causal_mask(mask, seq_q, seq_k)
            attended = core.attention(q, k, v, scale, None if causal else mask, causal, self.num_heads)
            return _linear(attended, self.w_o, None, False, residual)
        q = self._split_heads(q, batch, seq_q)
        k = self._split_heads(k, batch, seq_k)
        v = self._split_heads(v, batch, seq_k)

        # q @ k^T: (batch, heads, seq_q, d_k) @ (batch, heads, d_k, seq_k)
        # -> (batch, heads, seq_q, seq_k) -- a genuinely batched matmul
        # over (batch, heads) both times, not a per-head Python loop.
        scores = q.matmul(k.transpose(2, 3))
        if scores.dtype in _FUSED_DTYPES:
            # scale, mask and softmax in one kernel and one backward node, with the same forward arithmetic as
            # the three separate ops below (which also handle masks that need their own gradient)
            weights = core.fused_softmax(scores, scale=1.0 / math.sqrt(self.d_k), mask=mask)
        else:
            scores = scores.mul(core.from_flat([1.0 / math.sqrt(self.d_k)], [1]))
            if mask is not None:
                scores = scores.add(mask)
            weights = scores.softmax(3)  # over seq_k, the last axis
        attended = weights.matmul(v)  # (batch, heads, seq_q, d_k)

        merged = self._merge_heads(attended, batch, seq_q)
        return _linear(merged, self.w_o, None, False, residual)


class TransformerBlock(Module):
    """One decoder-style transformer block: pre-LN self-attention with
    a residual connection, then a position-wise feed-forward network
    (`Linear -> GELU -> Linear`) with its own residual connection --
    `x = x + attn(LN(x))`, `x = x + ffn(LN(x))`. Pre-LN (`LayerNorm`
    BEFORE each sublayer, not after) rather than the original
    "Attention Is All You Need" placement -- the choice essentially
    every transformer since GPT-2 has converged on, since it trains
    stably without the careful learning-rate warmup schedule post-LN
    needs to avoid diverging early in training; at the scale this
    project actually trains at, that's one less thing to have to get
    right just to match a stylistic choice the field itself has moved
    past.

    Only reachable now because `kir.grad`'s own batched-matmul gap
    closed (see the devlog entry of the same name) -- eager training
    through this class was always fine, but tracing a full forward
    pass and differentiating it via `kir.grad` needed that fix first,
    the same real blocker `MultiHeadAttention`'s own docstring used to
    describe.

    `d_ff` is the feed-forward network's hidden width -- conventionally
    `4 * d_model` (the ratio the original Transformer paper and GPT-2
    both use), but left as an explicit, required argument rather than
    defaulted to that multiple, since silently picking a width tied to
    `d_model` is exactly the kind of hidden default this project's own
    conventions avoid.

    Pure composition, no new kernel/`GradNode`/KIR op of its own --
    every piece (`LayerNorm`, `MultiHeadAttention`, `Linear`, `GELU`,
    `add` for both residuals) already existed; this is those five
    pieces wired together in the standard shape, the same "nothing but
    existing primitives" payoff `LayerNorm`/`softmax`/`AvgPool2d` each
    got individually.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, seed: int = 0):
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, seed=seed)
        self.ln2 = LayerNorm(d_model)
        self.fc1 = Linear(d_model, d_ff, seed=seed + 100)
        self.gelu = GELU()
        self.fc2 = Linear(d_ff, d_model, seed=seed + 101)

    def forward(self, x, mask=None):
        # The same ops as x + attn(ln1(x)), then x + fc2(gelu(fc1(ln2(x)))). The residual adds, the biases and the GELU
        # go through core.linear, which fuses them into the products' epilogues on the GPU in float16/bfloat16 with the
        # separate ops' rounding: the same bits, fewer passes over memory.
        normed = self.ln1(x)
        x = self.attn(normed, normed, normed, mask=mask, residual=x)
        if type(self.fc1) is Linear and type(self.fc2) is Linear and type(self.gelu) is GELU:
            h = _linear(self.ln2(x), self.fc1.weight, self.fc1.bias, True)
            return _linear(h, self.fc2.weight, self.fc2.bias, False, x)
        return x.add(self.fc2(self.gelu(self.fc1(self.ln2(x)))))


class MoE(Module):
    """A trainable mixture of experts, in place of a block's feed-forward network, as in DeepSeek-V3 and Kimi K2. For
    each position a linear router gives every expert a sigmoid score, the `top_k` highest score plus bias are picked,
    and their outputs are added with the picked scores normalized to sum to 1 and multiplied by `scale`. Each expert
    runs only on the positions that picked it, so the math per token follows `top_k`, not `num_experts`. A shared
    expert of `shared_width`, if given, runs on every position.

    The bias is the load balancer that replaces an auxiliary loss (DeepSeek-V3's "noaux_tc"): after each training
    forward an expert picked more than average has `gamma` taken off its bias, one picked less has it added. It affects
    only the choice, gets no gradient, and is kept in `self.bias`, not among the parameters. The picks are read back
    from the scores, so each forward waits once for queued GPU work."""

    def __init__(self, d_model: int, num_experts: int, top_k: int, width: int, shared_width: int = None,
                 scale: float = 2.5, gamma: float = 1e-3, seed: int = 0):
        import numpy as np
        self.num_experts, self.top_k, self.scale, self.gamma = num_experts, top_k, scale, gamma
        self.router = randn([d_model, num_experts], std=1.0 / math.sqrt(d_model), requires_grad=True, seed=seed)
        self.bias = np.zeros(num_experts, np.float32)
        self.load = np.zeros(num_experts, np.int64)
        self.up = [Linear(d_model, width, seed=seed + 1 + 2 * e) for e in range(num_experts)]
        self.down = [Linear(width, d_model, seed=seed + 2 + 2 * e) for e in range(num_experts)]
        self.shared = None
        if shared_width is not None:
            self.shared = [Linear(d_model, shared_width, seed=seed + 1 + 2 * num_experts), Linear(shared_width, d_model, seed=seed + 2 + 2 * num_experts)]

    def forward(self, x):
        import numpy as np
        shape = x.shape
        d, E, k = shape[-1], self.num_experts, self.top_k
        n = x.numel() // d
        h = x.reshape([n, d])
        scores = h.matmul(self.router).sigmoid()
        s = np.frombuffer(scores.detach().tobytes(), np.float32).reshape(n, E)
        picks = np.argsort(-(s + self.bias), axis=1, kind="stable")[:, :k]
        counts = np.bincount(picks.ravel(), minlength=E)
        self.load += counts
        if self.training:
            self.bias -= self.gamma * np.sign(counts - n * k / E)
        chosen = scores.reshape([n * E]).index_select(0, (np.arange(n)[:, None] * E + picks).ravel().tolist()).reshape([n, k])
        total = chosen.sum(1, True).add(core.from_flat([1e-20], [1]))
        weights = chosen.div(total).mul(core.from_flat([self.scale], [1])).reshape([n, k, 1])
        flat = picks.ravel()
        order = np.argsort(flat, kind="stable")                 # the (position, slot) pairs grouped by expert
        ends = np.cumsum(counts)
        parts = []
        for e in np.flatnonzero(counts).tolist():
            rows = (order[ends[e] - counts[e]:ends[e]] // k).tolist()
            parts.append(self.down[e](self.up[e](h.index_select(0, rows)).gelu()))
        back = np.empty(n * k, np.int64)
        back[order] = np.arange(n * k)                          # back to (position, slot) order
        y = core.cat(parts, 0).index_select(0, back.tolist()).reshape([n, k, d]).mul(weights).sum(1, False)
        if self.shared is not None:
            y = y.add(self.shared[1](self.shared[0](h).gelu()))
        return y.reshape(shape)


class BatchNorm1d(Module):
    """Normalizes each feature (column) across the batch dimension --
    (batch, num_features) input only; see BatchNorm2d below (for conv
    activations, normalizing per-CHANNEL across N, H, and W jointly)
    for the transpose+reshape detour that reuses this class's entire
    forward() unmodified once C has been moved into this shape.

    Training mode (the default -- see Module.train()/eval()) normalizes
    by the CURRENT batch's own mean/variance and folds them into
    running_mean/running_var via an exponential moving average, for
    eval mode to use later; eval mode normalizes by those running
    statistics directly, never the eval batch's own (the whole point --
    a single example at inference time has no batch statistics of its
    own to normalize by).

    running_mean/running_var are buffers, not parameters -- plain
    Tensor attributes with requires_grad=False, deliberately invisible
    to named_parameters()/parameters() (no gradient should ever reach
    them, and no optimizer should ever step them). Updated via
    Tensor.detach() (a real Tensor view -- O(1), no data copy, sharing
    the same Storage -- with requires_grad=False and no grad_node) on
    this batch's own mean/variance, which otherwise DO sit inside the
    active autograd graph (they're differentiable, needed for x's own
    gradient): detaching them before folding into the running buffers
    is what stops that graph from growing across every training step,
    without needing to round-trip through plain Python floats to do it.
    The unbiased (n/(n-1)) correction applied to the batch variance
    before folding it into running_var, but NOT to the biased variance
    actually used to normalize this batch, matches the convention every
    real BatchNorm implementation uses.

    Eager-only, deliberately, for a reason detach() doesn't change:
    updating self.running_mean/self.running_var is a Python-level
    attribute REASSIGNMENT, a side effect a traced graph has no way to
    express regardless of whether the value feeding it is detached --
    detach() itself is eager-only too (no TraceValue.detach() exists),
    so kir.trace() on a graph containing a BatchNorm1d in training mode
    fails outright with a clear AttributeError rather than silently
    tracing something wrong. A real, stated limitation, not a bug to
    fix here. LayerNorm above has no such restriction: it's a pure
    composition of already-traceable ops with no side-effecting
    bookkeeping at all, so it traces, fuses, and differentiates through
    KIR exactly like any other op.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = core.ones([num_features], requires_grad=True)
        self.bias = core.zeros([num_features], requires_grad=True)
        self.running_mean = core.zeros([num_features])
        self.running_var = core.ones([num_features])

    def forward(self, x):
        eps_t = core.from_flat([self.eps], [1])

        if self.training:
            mean = x.mean(0, keepdim=True)
            centered = x.sub(mean)
            var = centered.mul(centered).mean(0, keepdim=True)
            normalized = centered.div(var.add(eps_t).sqrt())

            n = x.shape[0]
            correction = n / (n - 1) if n > 1 else 1.0
            momentum_t = core.from_flat([self.momentum], [1])
            one_minus_momentum_t = core.from_flat([1.0 - self.momentum], [1])
            correction_t = core.from_flat([correction], [1])

            mean_detached = mean.detach().reshape([self.num_features])
            var_detached = var.detach().reshape([self.num_features])
            self.running_mean = self.running_mean.mul(one_minus_momentum_t).add(mean_detached.mul(momentum_t))
            self.running_var = self.running_var.mul(one_minus_momentum_t).add(
                var_detached.mul(correction_t).mul(momentum_t))
        else:
            centered = x.sub(self.running_mean)
            normalized = centered.div(self.running_var.add(eps_t).sqrt())

        return normalized.mul(self.weight).add(self.bias)


class BatchNorm2d(BatchNorm1d):
    """BatchNorm1d's exact same algorithm (mean/var-across-the-batch,
    running-stat bookkeeping, train/eval split -- every word of that
    class's own docstring applies here unchanged, including its
    eager-only limitation) applied to `(N, C, H, W)` conv activations,
    normalizing each CHANNEL jointly across N, H, AND W -- the
    dimension every real BatchNorm2d normalizes over, not just N.

    Subclasses BatchNorm1d rather than reimplementing it: `mean(dim)`
    only reduces ONE axis per call (no multi-axis reduction in a
    single call), so there's no way to reduce over N, H, and W at once
    directly -- but moving C to the LAST axis and flattening N, H, W
    together into one leading axis turns this into EXACTLY
    BatchNorm1d's own `(batch, num_features)` case, batch=N*H*W,
    num_features=C. `transpose(1, 2).transpose(2, 3)` performs that
    permutation (`Tensor.transpose` only swaps two axes at a time, so
    (N,C,H,W) -> (N,H,W,C) takes two calls: swap C/H first, then the
    now-relocated C with W), `reshape` (a pure, cheap reinterpretation
    of already-contiguous row-major data -- `Tensor.transpose` itself
    always returns a fresh, fully-packed tensor in its new shape's
    layout, per its own doc comment, so this reshape is always valid)
    flattens N/H/W into one axis, `BatchNorm1d.forward` (inherited,
    completely unmodified) does the actual normalization, and the same
    two operations run in reverse to restore `(N, C, H, W)`. Zero new
    kernels, zero new KIR nodes, zero duplicated running-stat logic --
    the same "compose from what already exists" approach LayerNorm/
    AvgPool2d/softmax/`Tensor::mean` itself all already took.
    """

    def forward(self, x):
        N, C, H, W = x.shape
        x_nhwc = x.transpose(1, 2).transpose(2, 3).reshape([N * H * W, C])
        normalized = super().forward(x_nhwc)
        return normalized.reshape([N, H, W, C]).transpose(2, 3).transpose(1, 2)


def _flatten_ids(nested):
    """Same walk as kansai.__init__._flatten, but for a nested list of
    token ids rather than floats -- Embedding.forward needs both the
    flat id list (to hand to index_select) and the original nesting's
    shape (to reshape the looked-up rows back into), and int() here
    (not float()) keeps an accidentally-float id like 3.0 from silently
    truncating somewhere downstream instead of erroring."""
    shape = []
    node = nested
    while isinstance(node, list):
        shape.append(len(node))
        node = node[0] if node else None

    flat = []

    def _walk(x):
        if isinstance(x, list):
            for item in x:
                _walk(item)
        else:
            flat.append(int(x))

    _walk(nested)
    return flat, shape


class Embedding(Module):
    """A lookup table: `weight` is (vocab_size, embed_dim), one row per
    token. `forward` takes `token_ids` as a plain (possibly nested)
    Python list of ints -- e.g. a single id, a (seq_len,) list, or a
    (batch, seq_len) nested list -- NOT a core.Tensor, since Kansai has
    no integer dtype and an index into a lookup table isn't a
    differentiable quantity anyway (see Tensor::index_select's own doc
    comment). The output shape is the input nesting's shape with
    embed_dim appended, e.g. (batch, seq_len) ids -> (batch, seq_len,
    embed_dim). Backward correctly ACCUMULATES weight's gradient when
    the same token id appears more than once across the batch --
    index_select_backward's scatter-add, not a plain overwrite."""

    def __init__(self, vocab_size: int, embed_dim: int, seed: int = 0):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        std = 1.0 / math.sqrt(embed_dim)
        self.weight = randn([vocab_size, embed_dim], std=std, requires_grad=True, seed=seed)

    def forward(self, token_ids):
        flat_ids, shape = _flatten_ids(token_ids)
        out = self.weight.index_select(0, flat_ids)
        return out.reshape(shape + [self.embed_dim])


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
