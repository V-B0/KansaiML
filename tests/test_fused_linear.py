"""Fused Linear epilogues (core.linear; the epilogue of gemm_lp in backend/metal/src/TrainKernels.mm).

The rule: a fused kernel rounds like the separate ops, so fusing changes no bits. Checks:
- core.linear's value and gradients equal x.matmul(w).add(b).gelu() and residual.add(...) bit for bit, on the GPU in
  bfloat16 and float16, for every combination of bias, GELU and residual, including a shape whose weight gradient
  can't run natively (the fallback replays the separate ops);
- the epilogue's GELU equals gelu() on every finite bfloat16 value;
- without the GPU, and in float32, it is the separate ops;
- three GPU training steps of a GPT give the same bits with the fused epilogues as with the separate ops."""

import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "protocol"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from kansai import _core as core, nn

F32, BF16, F16 = core.DType.float32, core.DType.bfloat16, core.DType.float16
COMBOS = [(True, False, False), (True, True, False), (True, False, True), (False, False, True), (True, True, True),
          (False, True, False)]


def tensor(a, dt=F32, grad=True):
    t = core.from_flat(np.asarray(a, np.float32).ravel().tolist(), list(np.shape(a)))
    if dt != F32:
        t = t.to(dt)
    t._set_requires_grad(grad)
    return t


def separate(x, w, b, gelu, r):
    y = x.matmul(w)
    if b is not None:
        y = y.add(b)
    if gelu:
        y = y.gelu()
    return y if r is None else r.add(y)


def run(fn, arrays, dt, use_b, use_r, g):
    x, w, b, r = (tensor(a, dt) for a in arrays)
    y = fn(x, w, b if use_b else None, r if use_r else None)
    y.backward(tensor(g, dt, False))
    core.gpu_sync()
    return [t.tobytes() for t in [y, x.grad, w.grad] + ([b.grad] if use_b else []) + ([r.grad] if use_r else [])]


def check_bits(gpu):
    rng = np.random.default_rng(0)
    core.set_gpu_compute(gpu)
    epilogues = 0
    try:
        for dt in ((BF16, F16, F32) if gpu else (BF16, F32)):
            for lead, k, n in (((8, 64), 96, 256), ((4096,), 256, 1024), ((2, 50), 64, 72)):
                arrays = [rng.standard_normal(lead + (k,)), 0.1 * rng.standard_normal((k, n)), rng.standard_normal(n),
                          rng.standard_normal(lead + (n,))]
                g = rng.standard_normal(lead + (n,))
                for use_b, gelu, use_r in COMBOS:
                    if gpu:
                        core.gpu_sync()
                        core.reset_gpu_stats()
                        core.set_gpu_profiling(True)
                    fused = run(lambda x, w, b, r: core.linear(x, w, b, gelu, r), arrays, dt, use_b, use_r, g)
                    if gpu:
                        core.set_gpu_profiling(False)
                        epilogues += any(name == "gemm_lp_epilogue" for name, _, _ in core.gpu_profile())
                    want = run(lambda x, w, b, r: separate(x, w, b, gelu, r), arrays, dt, use_b, use_r, g)
                    assert fused == want, (dt, lead, k, n, use_b, gelu, use_r, [a == b for a, b in zip(fused, want)])
    finally:
        core.set_gpu_profiling(False)
        core.set_gpu_compute(False)
    if gpu:
        assert epilogues == 2 * 3 * len(COMBOS), epilogues   # every low-precision case ran the fused kernel
        print(f"GPU: core.linear's value and gradients = the separate ops', bit for bit ({epilogues} fused cases, "
              f"bfloat16 and float16, float32 separate): OK")
    else:
        print("CPU: core.linear is the separate ops, bit for bit: OK")


def check_gelu_every_value():
    vals = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    vals = vals[np.isfinite(vals)]
    a = np.zeros(((len(vals) + 3) // 4 * 4, 8), np.float32)
    a[:len(vals), 0] = vals
    b = np.zeros((8, 8), np.float32)
    b[0, :] = 1.0   # each product is exactly its row's value
    core.set_gpu_compute(True)
    try:
        at, bt, zero = tensor(a, BF16, False), tensor(b, BF16, False), tensor(np.zeros(8), BF16, False)
        fused, want = core.linear(at, bt, zero, True), at.matmul(bt).add(zero).gelu()
        core.gpu_sync()
    finally:
        core.set_gpu_compute(False)
    assert fused.tobytes() == want.tobytes()
    print(f"the epilogue's GELU = gelu() on all {len(vals)} finite bfloat16 values: OK")


def check_training_bits():
    import test_lowp_training as t
    real = nn._linear

    def train_bits(prec, dt):
        return hashlib.sha256(t.train(prec, 3, dtype=dt, gpu=True)[2]).hexdigest()

    fused = {(p, d): train_bits(p, d) for p, d in (("master", BF16), ("stochastic", BF16), ("master", F16))}
    nn._linear = lambda x, w, b=None, gelu=False, residual=None: separate(x, w, b, gelu, residual)
    try:
        apart = {(p, d): train_bits(p, d) for p, d in fused}
    finally:
        nn._linear = real
    assert fused == apart, (fused, apart)
    print("three GPU training steps (bfloat16 master and stochastic, float16): the same bits fused and separate: OK")


if __name__ == "__main__":
    check_bits(gpu=False)
    if core.metal_available() and core.gpu_low_precision_gemm_exact():
        check_bits(gpu=True)
        check_gelu_every_value()
        check_training_bits()
    else:
        print("no Metal device (or no native low-precision product): the GPU checks are skipped")
    print("\nFused linear test passed.")
