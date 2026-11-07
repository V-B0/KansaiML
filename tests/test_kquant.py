"""GGUF K-quant formats (Q3_K, Q4_K, Q5_K, Q6_K), the weight formats of
Ollama / llama.cpp model files.

Three independent checks:
  1. DEQUANTIZATION against a numpy reference written element by element
     from the format definition (a different formulation than the C++:
     per-element index arithmetic instead of the nested block loops),
     on random blocks;
  2. the int8-activation dot-product kernels (NEON SDOT) against the exact
     float path (dequantize, then a float64 dot), within the bound the
     activation rounding allows, for 1..8 activation rows at once;
  3. the structure checks: row/column validation, exact byte accounting.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_kquant.py")
    sys.exit(0)

from kansai import _core as core

np.seterr(all="ignore")
rng = np.random.default_rng(11)

from _kquant_ref import BLOCK, F16_FIELDS, random_blocks, f16, scale_min_k4, ref_dequant


def make_weight(fmt, rows, nb):
    raw = random_blocks(fmt, rows, nb)
    data = core.from_bytes(raw.tobytes(), "uint8", [raw.size])
    return core.PackedWeight.from_tensors(fmt, rows, nb * 256, 0, data, None), raw


def tonp(t):
    return np.frombuffer(t.tobytes(), np.float32).reshape(list(t.shape))


def fromnp(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return core.from_bytes(a.tobytes(), "float32", list(a.shape))


for fmt in BLOCK:
    pw, raw = make_weight(fmt, 37, 5)
    got = tonp(pw.dequantize()).astype(np.float64)
    want = ref_dequant(fmt, raw)
    assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max() + 1e-12, (fmt, np.abs(got - want).max())
    assert pw.format == fmt and list(pw.shape) == [37, 1280]
    assert pw.nbytes == 37 * 5 * BLOCK[fmt]
    print(f"{fmt}: dequantize == element-wise reference on 37x1280 random blocks (bits/weight {pw.bits_per_weight:.4f}): OK")

# the dot-product kernels: S activation rows at once vs the exact float path
for fmt in BLOCK:
    pw, raw = make_weight(fmt, 70, 6)
    D = tonp(pw.dequantize()).astype(np.float64)
    K = D.shape[1]
    for S in (1, 2, 3, 5, 8):
        X = (rng.standard_normal((S, K)) * np.where(rng.random((S, K)) < 0.01, 15.0, 1.0)).astype(np.float32)
        core.set_packed_int8_activations(True)
        fast = tonp(core.packed_matmul(fromnp(X), pw)).astype(np.float64)
        core.set_packed_int8_activations(False)
        exact = tonp(core.packed_matmul(fromnp(X), pw)).astype(np.float64)
        core.set_packed_int8_activations(True)
        ref = X.astype(np.float64) @ D.T
        scale = np.abs(ref).max()
        if S > 1:   # S > 1 takes the dequantize-and-sgemm path unless S <= 8 uses the small-batch kernel
            pass
        assert np.abs(exact - ref).max() < 1e-4 * scale, (fmt, S, "exact path", np.abs(exact - ref).max())
        # activation rounding bound: |x - xq| <= d_block / 2 per element, d_block = amax_block / 127
        xb = np.abs(X.reshape(S, K // 256, 256)).max(2) / 127.0                                    # (S, nblocks)
        wabs = np.abs(D).reshape(D.shape[0], K // 256, 256).sum(2)                                 # (rows, nblocks)
        bound = (xb[:, None, :] * wabs[None, :, :] / 2).sum(2)                                    # (S, rows)
        assert (np.abs(fast - ref) <= bound * 1.01 + 1e-4 * scale).all(), (fmt, S, np.abs(fast - ref).max())
    print(f"{fmt}: int8-activation kernels for S = 1, 2, 3, 5, 8 within the activation-rounding bound of the exact product: OK")

# BATCH INVARIANCE: whether an activation row is multiplied alone (gemv), in a group (SDOT multi-row) or
# in a pair (SMMLA), the result is bit-for-bit the same -- the integer block totals are exact and every
# kernel then runs the same float sequence. This is what lets speculative decoding promise that its output
# is identical to plain decoding even on real models, where logits have near-ties.
for fmt in BLOCK:
    pw, raw = make_weight(fmt, 66, 7)
    for S in (2, 3, 4, 5, 7, 8):
        X = (rng.standard_normal((S, 7 * 256)) * np.where(rng.random((S, 7 * 256)) < 0.02, 12.0, 1.0)).astype(np.float32)
        alone = [core.packed_matmul(fromnp(X[s:s + 1]), pw).tobytes() for s in range(S)]
        for use_mm in (True, False):
            core.set_kquant_i8mm(use_mm)
            got = core.packed_matmul(fromnp(X), pw).tobytes()
            row = 66 * 4
            assert all(got[s * row:(s + 1) * row] == alone[s] for s in range(S)), (fmt, S, use_mm)
        core.set_kquant_i8mm(True)
print("every K-quant kernel (gemv, SDOT multi-row, SMMLA) is batch-invariant: a row's result is bit-identical alone or in a group of 2-8: OK")

# composite (row-concatenated) weights, parts in different formats
pa, _ = make_weight("gguf_q4_k", 20, 2)
pb, _ = make_weight("gguf_q6_k", 8, 2)
Wq = fromnp(rng.standard_normal((12, 512)) * 0.05)
pc = core.PackedWeight.quantize(Wq, "q4nl", 64)
comp = core.PackedWeight.concat([pa, pb, pc])
assert comp.is_composite and list(comp.shape) == [40, 512] and comp.nbytes == pa.nbytes + pb.nbytes + pc.nbytes
Dcat = np.concatenate([tonp(p.dequantize()) for p in (pa, pb, pc)], 0)
assert (tonp(comp.dequantize()) == Dcat).all()
ids = [39, 0, 19, 20, 27, 28, 39, 5]
assert (tonp(comp.gather_rows(ids)) == Dcat[ids]).all()
for S in (1, 3, 9, 20):
    X = rng.standard_normal((S, 512)).astype(np.float32)
    got = tonp(core.packed_matmul(fromnp(X), comp))
    want = np.concatenate([tonp(core.packed_matmul(fromnp(X), p)) for p in (pa, pb, pc)], 1)
    assert np.abs(got - want).max() < 1e-4 * np.abs(want).max(), S
xin = fromnp(rng.standard_normal((3, 512)))
xin._set_requires_grad(True)
G = rng.standard_normal((3, 40)).astype(np.float32)
core.packed_matmul(xin, comp).backward(fromnp(G))
assert np.abs(tonp(xin.grad) - G.astype(np.float64) @ Dcat).max() < 1e-3 * np.abs(G @ Dcat).max()
for bad in (lambda: core.PackedWeight.concat([pa, core.PackedWeight.quantize(fromnp(np.zeros((4, 256))), "q8", 64)]),
            lambda: comp.gather_rows([40])):
    try:
        bad()
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad concat / gather accepted")
print("composite weights: mixed-format row concatenation matches the parts' products (S = 1, 3, 9, 20), dequantize, gather_rows and the input gradient: OK")

# validation
bad = core.from_bytes(bytes(10), "uint8", [10])
try:
    core.PackedWeight.from_tensors("gguf_q4_k", 1, 256, 0, bad, None)
except RuntimeError as e:
    assert "too small" in str(e)
else:
    raise AssertionError("short K-quant buffer accepted")
try:
    core.PackedWeight.from_tensors("gguf_q6_k", 1, 200, 0, bad, None)
except RuntimeError as e:
    assert "256" in str(e)
else:
    raise AssertionError("cols not a multiple of 256 accepted")
try:
    core.PackedWeight.quantize(fromnp(np.zeros((2, 256))), "gguf_q4_k", 64)
except RuntimeError:
    pass
else:
    raise AssertionError("quantizing into a GGUF-only format accepted")
print("K-quant buffers and shapes are validated; they can't be produced by quantize(): OK")
print("\nK-quant test passed.")
