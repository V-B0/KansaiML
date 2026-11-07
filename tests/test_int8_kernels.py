"""The int8-activation (SDOT) decode kernels.

Single-vector products against 4-/8-bit packed weights quantize the
activation vector to int8 in blocks of 32 and run integer dot products.
Two independent claims are checked:

  1. EXACTNESS of the integer pipeline: a numpy re-implementation of the
     activation rounding (per-block amax/127, round-half-even) followed by
     a float64 product with the dequantized weights must equal the kernel
     to float32 accumulation error -- so every integer lane, per-block
     scale and per-group scale lands where it should (all formats, group
     sizes, row counts that exercise the 4-row blocking AND its tail).
  2. CLOSENESS to the exact kernel: the only difference is the activation
     rounding, whose error per output is provably at most
     sum_k |w_k| * (block scale / 2); that bound must hold.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_int8_kernels.py")
    sys.exit(0)

from kansai import _core as core

np.seterr(all="ignore")

if not core.packed_int8_activations():
    print("int8 dot-product instructions not available on this CPU build: skipping")
    sys.exit(0)


def fromnp(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return core.from_bytes(a.tobytes(), "float32", list(a.shape))


def tonp(t):
    return np.frombuffer(t.tobytes(), np.float32).reshape(list(t.shape))


def round_activations(x):
    """Reference for the kernel's activation rounding: blocks of 32."""
    x = x.astype(np.float32).reshape(-1, 32)
    amax = np.abs(x).max(1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(x * inv), -127, 127).astype(np.float32)
    return q * d, d


rng = np.random.default_rng(5)
for fmt in ["q8", "q4", "q4nl"]:
    for group in (32, 64, 128, 256):
        for N, K in [(37, 512), (8, 1024), (4, 256), (3, 256), (130, 768 if 768 % group == 0 else 1024)]:
            if K % group:
                continue
            W = (rng.standard_normal((N, K)) * rng.choice([0.02, 0.5], size=(N, 1))).astype(np.float32)
            pw = core.PackedWeight.quantize(fromnp(W), fmt, group)
            D = tonp(pw.dequantize()).astype(np.float64)
            x = (rng.standard_normal((1, K)) * np.where(rng.random((1, K)) < 0.02, 20.0, 1.0)).astype(np.float32)

            core.set_packed_int8_activations(True)
            fast = tonp(core.packed_matmul(fromnp(x), pw))[0].astype(np.float64)
            core.set_packed_int8_activations(False)
            exact = tonp(core.packed_matmul(fromnp(x), pw))[0].astype(np.float64)
            core.set_packed_int8_activations(True)

            xr, d = round_activations(x[0])
            want = D @ xr.astype(np.float64).reshape(-1)
            tol = 1e-5 * max(1.0, np.abs(want).max())
            assert np.abs(fast - want).max() < tol, (fmt, group, N, K, np.abs(fast - want).max(), tol)

            bound = (np.abs(D).reshape(N, K // 32, 32).sum(2) * (d.reshape(1, -1) / 2)).sum(1)
            assert (np.abs(fast - exact) <= bound * 1.001 + 1e-5 * np.abs(exact).max()).all(), (fmt, group, N, K)
print("int8 kernels == float64 product with the numpy-rounded activations (q8/q4/q4nl, groups 32-256, odd row counts): OK")
print("and differ from the exact float32 kernel by no more than the activation-rounding bound sum|w|*scale/2: OK")

# degenerate activations
pw = core.PackedWeight.quantize(fromnp(rng.standard_normal((16, 256)).astype(np.float32)), "q4nl", 64)
z = tonp(core.packed_matmul(fromnp(np.zeros((1, 256))), pw))
assert (z == 0).all() and not np.isnan(z).any()
spike = np.zeros((1, 256), np.float32)
spike[0, 100] = 1e4
got = tonp(core.packed_matmul(fromnp(spike), pw))[0]
Dm = tonp(pw.dequantize()).astype(np.float64)
assert np.abs(got - Dm[:, 100] * 1e4).max() < 1e-3 * np.abs(Dm[:, 100] * 1e4).max()
print("all-zero activations give exact zeros; a single huge activation keeps its precision: OK")

# several activation rows at once (S = 2..16: speculative drafts, short prompts) take the multi-row int8 kernel,
# which must equal the same numpy-rounded-activation product row by row; beyond 16 rows the dequantize + sgemm
# path takes over and the flag no longer matters
for fmt in ["q8", "q4", "q4nl"]:
    pw = core.PackedWeight.quantize(fromnp(rng.standard_normal((50, 512)).astype(np.float32)), fmt, 64)
    D = tonp(pw.dequantize()).astype(np.float64)
    for S in (2, 3, 5, 8, 9, 16):
        X = (rng.standard_normal((S, 512)) * np.where(rng.random((S, 512)) < 0.02, 20.0, 1.0)).astype(np.float32)
        got = tonp(core.packed_matmul(fromnp(X), pw)).astype(np.float64)
        want = np.stack([D @ round_activations(X[s])[0].astype(np.float64).reshape(-1) for s in range(S)])
        assert np.abs(got - want).max() < 1e-5 * max(1.0, np.abs(want).max()), (fmt, S, np.abs(got - want).max())
X = fromnp(rng.standard_normal((17, 256)))
pw = core.PackedWeight.quantize(fromnp(rng.standard_normal((16, 256)).astype(np.float32)), "q4nl", 64)
core.set_packed_int8_activations(True)
a = core.packed_matmul(X, pw).tolist()
core.set_packed_int8_activations(False)
b = core.packed_matmul(X, pw).tolist()
core.set_packed_int8_activations(True)
assert a == b
print("multi-row int8 kernels (S = 2..16) == numpy-rounded-activation product for q8/q4/q4nl; S > 16 (prefill) is untouched by the flag: OK")
print("\nint8 kernel test passed.")
