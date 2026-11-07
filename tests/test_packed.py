"""Packed (compressed) weights: float16 / bfloat16 / Q8 / Q4 / Q4NL
(NormalFloat) matrices that are multiplied WITHOUT being expanded.

Checked against references that do not share code with the kernels:

* Quantization error bounds derived from the formats' definitions
  (Q8 error <= half a quantization step per group; Q4 without clip
  search likewise; clip search can only LOWER total squared error since
  scale multiplier 1.0 is always among its candidates).
* Exact recovery: weights constructed as (code * scale) with a scale
  float16 can hold must round-trip bit-exactly -- if the scale search,
  the code assignment or the nibble packing were off by one anywhere,
  this fails.
* The NF4 codebook is re-derived here from the inverse normal CDF and
  compared against the table baked into the C++ kernel.
* Every matmul path (gemv for one row, the tiled dequantize + sgemm path
  for many rows -- across several tiles -- and the transposed product
  behind activation gradients) against a float64 product of the
  DEQUANTIZED matrix (pure Python for small shapes; numpy for the
  multi-tile shapes when available).
* Autograd: the gradient through a frozen packed weight equals G @ W.
* Memory-mapped sources: quantizing straight out of an mmap'd bfloat16
  file at an unaligned offset equals quantizing the same values from
  RAM; the mapping outlives its Python handle; tensors alias the file.
"""

import gc
import math
import os
import random
import struct
import sys
import tempfile
from statistics import NormalDist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from kansai import _core as core

try:
    import numpy as np
except ImportError:  # the pure-Python references below cover everything small enough
    np = None

rng = random.Random(7)
FORMATS = ["f16", "bf16", "q8", "q4", "q4nl"]


def tensor2d(rows, cols, values, dtype="float32"):
    return core.from_flat(values, [rows, cols]).to(dtype)


def gaussian_matrix(rows, cols, std=0.05):
    return [rng.gauss(0.0, std) for _ in range(rows * cols)]


def matmul_ref(x, W, S, N, K):
    """x (S x K) @ W^T (W is N x K), float64, pure Python."""
    return [[math.fsum(x[s * K + k] * W[n * K + k] for k in range(K)) for n in range(N)] for s in range(S)]


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


# ---------------------------------------------------------------------
# 1. Sizes and validation
# ---------------------------------------------------------------------

N, K = 64, 256
vals = gaussian_matrix(N, K)
W = tensor2d(N, K, vals)
expect_bpw = {("f16", 64): 16.0, ("bf16", 64): 16.0, ("q8", 32): 8.5, ("q8", 64): 8.25, ("q8", 128): 8.125,
              ("q4", 32): 4.5, ("q4", 64): 4.25, ("q4", 128): 4.125, ("q4nl", 64): 4.25, ("q4", 256): 4.0625}
for (fmt, g), bpw in expect_bpw.items():
    pw = core.PackedWeight.quantize(W, fmt, g)
    assert abs(pw.bits_per_weight - bpw) < 1e-9, (fmt, g, pw.bits_per_weight)
    assert pw.shape == [N, K] and pw.format == fmt
    assert pw.nbytes == N * K * bpw / 8
print("bits/weight: f16/bf16 16, q8 8.5/8.25/8.125, q4 4.5/4.25/4.125/4.0625 (groups 32/64/128/256): OK")

for bad, msg in [(lambda: core.PackedWeight.quantize(core.zeros([4, 100]), "q4", 64), "multiple of the group"),
                 (lambda: core.PackedWeight.quantize(core.zeros([4, 64]), "q4", 48), "group must be"),
                 (lambda: core.PackedWeight.quantize(core.zeros([64]), "q4", 64), "2-D"),
                 (lambda: core.PackedWeight.quantize(core.zeros([4, 64], dtype="int8"), "q4", 64), "float32/float16/bfloat16"),
                 (lambda: core.PackedWeight.quantize(core.zeros([4, 64]), "q3", 64), "unknown packed format")]:
    try:
        bad()
    except RuntimeError as e:
        assert msg in str(e), f"expected '{msg}' in: {e}"
    else:
        raise AssertionError(f"expected an error mentioning '{msg}'")
print("invalid shapes / groups / dtypes / formats are rejected with specific messages: OK")

# ---------------------------------------------------------------------
# 2. NormalFloat codebook re-derived from the inverse normal CDF
# ---------------------------------------------------------------------

nd = NormalDist()
lin = lambda a, b, n: [a + (b - a) * i / (n - 1) for i in range(n)]
offset = 0.9677083  # bitsandbytes' create_normal_map offset: keeps both tails at +-1 with an exact zero
pos = [nd.inv_cdf(p) for p in lin(offset, 0.5, 9)[:-1]]
neg = [-nd.inv_cdf(p) for p in lin(offset, 0.5, 8)[:-1]]
nf4 = sorted(pos + [0.0] + neg)
nf4 = [v / max(abs(x) for x in nf4) for v in nf4]
assert core.q4_codebook("q4nl") == [round(127 * v) for v in nf4], (core.q4_codebook("q4nl"), [round(127 * v) for v in nf4])
assert core.q4_codebook("q4") == list(range(-8, 8))
print("NF4 codebook in the kernel == round(127 * quantiles of N(0,1)) re-derived here; uniform codebook is -8..7: OK")

# ---------------------------------------------------------------------
# 3. Error bounds and the clip-search guarantee
# ---------------------------------------------------------------------

group = 64
for fmt in ["q8", "q4", "q4nl"]:
    pw0 = core.PackedWeight.quantize(W, fmt, group, False)
    pw1 = core.PackedWeight.quantize(W, fmt, group, True)
    d0, d1 = pw0.dequantize().tolist(), pw1.dequantize().tolist()
    sse = lambda d: math.fsum((a - b) ** 2 for a, b in zip(d, vals))
    assert sse(d1) <= sse(d0) * (1 + 1e-9), f"{fmt}: clip search must never increase total squared error"
    if fmt == "q8":
        step_bound = lambda g_amax: g_amax / 127.0 * 0.5 * 1.001 + 1e-9
    elif fmt == "q4":
        # The uniform 4-bit grid is one-sided (codes -8..7): the scale is chosen so the largest-magnitude
        # weight lands exactly on code -8, which makes the OPPOSITE sign's far end clamp to code 7 and
        # miss by up to a full step. Interior weights are within half a step.
        step_bound = lambda g_amax: g_amax / 8.0 * 1.0 * 1.001 + 1e-9
    else:
        # nonuniform: worst gap between adjacent codes (in units of amax/127), halved
        cb = core.q4_codebook("q4nl")
        step_bound = lambda g_amax: max(b - a for a, b in zip(cb, cb[1:])) / 2 * g_amax / 127.0 * 1.001 + 1e-9
    for r in range(N):
        for g in range(K // group):
            seg = vals[r * K + g * group: r * K + (g + 1) * group]
            amax = max(abs(v) for v in seg)
            err = max(abs(a - b) for a, b in zip(seg, d0[r * K + g * group: r * K + (g + 1) * group]))
            assert err <= step_bound(amax), f"{fmt}: group error {err} exceeds the quantization-step bound {step_bound(amax)}"
print("q8 / q4 / q4nl: per-group error within one quantization step (half for interior weights); clip search never worsens total error: OK")

errs = {}
for fmt in ["q8", "q4", "q4nl"]:
    d = core.PackedWeight.quantize(W, fmt, 64).dequantize().tolist()
    errs[fmt] = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(d, vals)) / len(vals))
assert errs["q8"] < errs["q4nl"] <= errs["q4"] * 1.001, errs
print(f"RMS error on Gaussian weights: q8 {errs['q8']:.5f} < q4nl {errs['q4nl']:.5f} <= q4 {errs['q4']:.5f}: OK")

# ---------------------------------------------------------------------
# 4. Exact recovery of weights that are exactly representable
# ---------------------------------------------------------------------

scale_vals = [0.0625, 0.125, 0.5, 0.03125]   # exactly representable in float16
def build_exact(fmt, rows, cols, group):
    cb = core.q4_codebook(fmt) if fmt in ("q4", "q4nl") else list(range(-127, 128))
    out = []
    for r in range(rows):
        for g in range(cols // group):
            d = rng.choice(scale_vals)
            codes = [rng.choice(cb) for _ in range(group)]
            if fmt == "q4":
                codes[rng.randrange(group)] = -8          # the extreme code the scale search anchors on
            elif fmt == "q4nl":
                codes[rng.randrange(group)] = 127 * rng.choice([-1, 1])
            else:
                codes[rng.randrange(group)] = 127 * rng.choice([-1, 1])
            scale = d / 127.0 * 127.0
            out.extend(c * d for c in codes)
    return out

for fmt in ["q8", "q4", "q4nl"]:
    for g in (32, 64, 128):
        ex = build_exact(fmt, 16, 256, g)
        got = core.PackedWeight.quantize(tensor2d(16, 256, ex), fmt, g).dequantize().tolist()
        assert got == ex, f"{fmt} group {g}: exactly-representable weights must round-trip exactly (max diff {max_abs(got, ex)})"
print("weights built as code*scale round-trip BIT-EXACTLY through q8 / q4 / q4nl at groups 32/64/128: OK")

# all-zero groups and constant rows survive
zeros = [0.0] * (4 * 128)
for fmt in FORMATS:
    assert core.PackedWeight.quantize(tensor2d(4, 128, zeros), fmt, 64).dequantize().tolist() == zeros, fmt
const = [0.25] * (4 * 128)
for fmt in ["q8", "q4", "q4nl"]:
    got = core.PackedWeight.quantize(tensor2d(4, 128, const), fmt, 64).dequantize().tolist()
    assert max_abs(got, const) < 0.25 / 8 * 0.51 + 1e-6, fmt
print("all-zero groups stay exactly zero; constant groups quantize sanely: OK")

# ---------------------------------------------------------------------
# 5. Matmul paths against a float64 product of the dequantized matrix
# ---------------------------------------------------------------------

core.set_packed_int8_activations(False)   # these checks are of the exact float32-activation kernels
# (the int8-activation fast path has its own test: test_int8_kernels.py)
N, K = 96, 256
wv = gaussian_matrix(N, K)
Wt = tensor2d(N, K, wv)
for fmt in FORMATS:
    pw = core.PackedWeight.quantize(Wt, fmt, 64)
    D = pw.dequantize().tolist()
    for S in (1, 5, 33):   # gemv path, small tiled path, larger tiled path
        xv = [rng.gauss(0, 1) for _ in range(S * K)]
        got = core.packed_matmul(core.from_flat(xv, [S, K]), pw)
        assert list(got.shape) == [S, N]
        ref = matmul_ref(xv, D, S, N, K)
        flat_ref = [v for row in ref for v in row]
        tol = 2e-4 * max(1.0, max(abs(v) for v in flat_ref))
        assert max_abs(got.tolist(), flat_ref) < tol, f"{fmt} S={S}: kernel vs float64 reference {max_abs(got.tolist(), flat_ref)}"
print("packed_matmul (S = 1, 5, 33) == float64 product with the dequantized matrix, all 5 formats: OK")

# N-D activations (batch, seq, K) keep their leading dims
x3 = core.from_flat([rng.gauss(0, 1) for _ in range(2 * 3 * K)], [2, 3, K])
pw = core.PackedWeight.quantize(Wt, "q4", 64)
y3 = core.packed_matmul(x3, pw)
assert list(y3.shape) == [2, 3, N]
y2 = core.packed_matmul(x3.reshape([6, K]), pw)
assert y3.reshape([6, N]).tolist() == y2.tolist()
print("(batch, seq, K) activations flow through with their leading dims: OK")

# float16 / bfloat16 activations are upcast
xh = core.from_flat([rng.gauss(0, 1) for _ in range(K)], [1, K]).to("bfloat16")
assert core.packed_matmul(xh, pw).tolist() == core.packed_matmul(xh.to("float32"), pw).tolist()
print("low-precision activations are upcast to float32 first: OK")

# multi-tile shapes (rows > one dequantization tile) and the transposed product, numpy-assisted
if np is not None:
    with np.errstate(all="ignore"):
        N2, K2 = 1400, 1024   # tile height at K=1024 is 512 rows -> 3 tiles
        w2 = np.random.default_rng(3).standard_normal((N2, K2)).astype(np.float32) * 0.05
        W2 = core.from_bytes(w2.tobytes(), "float32", [N2, K2])
        for fmt in ["q8", "q4nl"]:
            pw2 = core.PackedWeight.quantize(W2, fmt, 128)
            D2 = np.frombuffer(pw2.dequantize().tobytes(), np.float32).reshape(N2, K2).astype(np.float64)
            for S in (1, 7):
                x2 = np.random.default_rng(S).standard_normal((S, K2)).astype(np.float32)
                got = np.frombuffer(core.packed_matmul(core.from_bytes(x2.tobytes(), "float32", [S, K2]), pw2).tobytes(),
                                    np.float32).reshape(S, N2)
                ref = x2.astype(np.float64) @ D2.T
                assert np.abs(got - ref).max() < 3e-4 * max(1.0, np.abs(ref).max()), (fmt, S)
            # transposed product (activation gradients): G (S x N) @ W -> (S x K)
            S = 6
            G = np.random.default_rng(11).standard_normal((S, N2)).astype(np.float32)
            xx = core.from_bytes(np.zeros((S, K2), np.float32).tobytes(), "float32", [S, K2])
            xx._set_requires_grad(True)
            seed = core.from_bytes(G.tobytes(), "float32", [S, N2])
            core.packed_matmul(xx, pw2).backward(seed)
            gx = np.frombuffer(xx.grad.tobytes(), np.float32).reshape(S, K2)
            ref = G.astype(np.float64) @ D2
            assert np.abs(gx - ref).max() < 3e-4 * max(1.0, np.abs(ref).max()), fmt
    print("multi-tile packed_matmul and the transposed (gradient) product match numpy float64 (1400 x 1024, 3 tiles): OK")
else:
    print("numpy not installed: multi-tile numpy cross-check skipped")

# Autograd on a small shape, pure Python: d/dx sum(c * (x W^T)) = c @ W
c = [rng.gauss(0, 1) for _ in range(2 * N)]
xr = core.from_flat([rng.gauss(0, 1) for _ in range(2 * K)], [2, K], requires_grad=True)
pw = core.PackedWeight.quantize(Wt, "q4nl", 64)
out = core.packed_matmul(xr, pw)
out.backward(core.from_flat(c, [2, N]))
D = pw.dequantize().tolist()
ref = [[math.fsum(c[s * N + n] * D[n * K + k] for n in range(N)) for k in range(K)] for s in range(2)]
assert max_abs(xr.grad.tolist(), [v for row in ref for v in row]) < 1e-4
print("gradient through a frozen packed weight == G @ W (the weight itself gets no gradient): OK")

# ---------------------------------------------------------------------
# 6. Determinism, source dtypes, serialization round trip
# ---------------------------------------------------------------------

a = core.PackedWeight.quantize(Wt, "q4", 64)
b = core.PackedWeight.quantize(Wt, "q4", 64)
assert a.data_tensor().tobytes() == b.data_tensor().tobytes() and a.scales_tensor().tobytes() == b.scales_tensor().tobytes()
print("parallel quantization is deterministic (bit-identical across runs): OK")

for src in ["bfloat16", "float16"]:
    lowp = Wt.to(src)
    from_lowp = core.PackedWeight.quantize(lowp, "q8", 64)
    from_f32 = core.PackedWeight.quantize(lowp.to("float32"), "q8", 64)
    assert from_lowp.data_tensor().tobytes() == from_f32.data_tensor().tobytes()
    assert from_lowp.scales_tensor().tobytes() == from_f32.scales_tensor().tobytes()
print("quantizing from float16 / bfloat16 sources == quantizing their float32 expansion: OK")

for fmt in FORMATS:
    pw = core.PackedWeight.quantize(Wt, fmt, 64)
    d, s = pw.data_tensor(), pw.scales_tensor()
    assert d.dtype == core.DType.uint8
    back = core.PackedWeight.from_tensors(fmt, N, K, 64, d, s if s.numel() else None)
    assert back.dequantize().tolist() == pw.dequantize().tolist(), fmt
try:
    core.PackedWeight.from_tensors("q4", N, K, 64, core.zeros([10], dtype="uint8"), core.zeros([N * K // 64], dtype="float16"))
except RuntimeError as e:
    assert "too small" in str(e)
else:
    raise AssertionError("from_tensors accepted a truncated buffer")
print("data_tensor / scales_tensor -> from_tensors round-trips every format; truncated buffers rejected: OK")

# ---------------------------------------------------------------------
# 7. Memory-mapped files and quantizing straight out of the mapping
# ---------------------------------------------------------------------

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "blob.bin")
    header = b"HEADER-NOT-ALIGNED!!"          # 20 bytes -> tensor data starts at an unaligned offset
    payload = Wt.to("bfloat16").tobytes()
    with open(path, "wb") as f:
        f.write(header + payload)
    mf = core.map_file(path)
    assert mf.size == len(header) + len(payload)
    assert mf.read(0, len(header)) == header
    t = mf.tensor(len(header), "bfloat16", [N, K])
    assert t.tobytes() == payload, "mapped tensor must alias the file bytes"
    qa = core.PackedWeight.quantize(t, "q4nl", 64)
    qb = core.PackedWeight.quantize(Wt.to("bfloat16"), "q4nl", 64)
    assert qa.data_tensor().tobytes() == qb.data_tensor().tobytes()
    print("quantizing directly from an mmap'd bfloat16 file at an unaligned offset == quantizing from RAM: OK")

    for bad in [lambda: mf.tensor(0, "float32", [10 ** 9]), lambda: mf.read(mf.size - 1, 5)]:
        try:
            bad()
        except RuntimeError as e:
            assert "outside" in str(e)
        else:
            raise AssertionError("out-of-range map access was not rejected")
    try:
        core.map_file(os.path.join(tmp, "missing.bin"))
    except RuntimeError as e:
        assert "cannot open" in str(e)
    else:
        raise AssertionError("mapping a missing file should fail")

    # the mapping outlives its Python handle AND the file's directory entry
    keep = mf.tensor(len(header), "bfloat16", [N, K])
    del mf, t
    gc.collect()
    os.remove(path)
    assert keep.tobytes() == payload, "tensor must keep the mapping alive after the handle and the file are gone"
    del keep
    gc.collect()
print("mapped tensors keep the mapping alive past the Python handle and past unlinking the file; bad ranges rejected: OK")

print("\nPacked weights test passed.")
