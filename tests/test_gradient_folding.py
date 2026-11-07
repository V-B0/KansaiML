"""Compiler step 4: attention in the projections' own layout, and gradient sums folded into kernels.

- core.attention(..., heads=H) on (batch, seq, H * d) operands gives the bits of attention on split heads, values
  and gradients, with the fused kernel running (and on the CPU, through the composition);
- Tensor::backward offers nodes the gradient already accumulated for an input (GradNode::backward_acc_fn); products
  and LayerNorm add it in their epilogue with the separate add's rounding. Three GPU training steps give the same bits
  with folding on and off, and with it on a GPT's backward runs no add kernel;
- an input used twice by one node (x @ x) is not folded, and its gradient is right."""

import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "protocol"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from kansai import _core as core

F32, BF16, F16 = core.DType.float32, core.DType.bfloat16, core.DType.float16


def tensor(a, dt=F32, grad=True):
    t = core.from_flat(np.asarray(a, np.float32).ravel().tolist(), list(np.shape(a)))
    if dt != F32:
        t = t.to(dt)
    t._set_requires_grad(grad)
    return t


def split(x, h):
    b, t, hd = x.shape
    return x.reshape([b, t, h, hd // h]).transpose(1, 2)


def merge(x):
    b, h, t, d = x.shape
    return x.transpose(1, 2).reshape([b, t, h * d])


def check_heads_layout():
    rng = np.random.default_rng(0)
    cases = 0
    for gpu in (True, False) if core.metal_available() else (False,):
        core.set_gpu_compute(gpu)
        try:
            for dt in (BF16, F16, F32):
                for b, tq, tk, h, d, causal, masked in [(2, 128, 128, 4, 64, True, False), (2, 100, 77, 3, 32, False, True),
                                                       (1, 64, 64, 2, 128, False, False)]:
                    if dt == F32 and d > 64:
                        continue
                    q, k, v = (rng.standard_normal((b, n, h * d)) for n in (tq, tk, tk))
                    g = rng.standard_normal((b, tq, h * d))
                    mask = tensor(rng.standard_normal((tq, tk)), F32, False) if masked else None
                    res = []
                    for heads in (True, False):
                        qt, kt, vt = tensor(q, dt), tensor(k, dt), tensor(v, dt)
                        if gpu:
                            core.gpu_sync()
                            core.reset_gpu_stats()
                            core.set_gpu_profiling(True)
                        if heads:
                            o = core.attention(qt, kt, vt, 0.125, mask, causal, h)
                        else:
                            o = merge(core.attention(split(qt, h), split(kt, h), split(vt, h), 0.125, mask, causal))
                        o.backward(tensor(g, dt, False))
                        core.gpu_sync()
                        if gpu:
                            core.set_gpu_profiling(False)
                            ran = {n for n, _, _ in core.gpu_profile()} >= {"attention_fwd", "attention_bwd"}
                            assert ran, "the fused kernels didn't run"
                        res.append([x.tobytes() for x in (o, qt.grad, kt.grad, vt.grad)])
                    assert res[0] == res[1], (gpu, dt, b, tq, tk, h, d, causal, masked)
                    cases += 1
        finally:
            core.set_gpu_profiling(False)
            core.set_gpu_compute(False)
    print(f"attention on (batch, seq, heads * d) = attention on split heads, bit for bit ({cases} cases): OK")


def check_training_bits_and_adds():
    import test_lowp_training as t
    from t0_train_bench import kansai_model

    def run(fold):
        core.set_fold_gradients(fold)
        try:
            hashes = [hashlib.sha256(t.train(p, 3, dtype=d, gpu=True)[2]).hexdigest()
                      for p, d in (("master", BF16), ("stochastic", BF16), ("master", F16))]
            core.set_gpu_compute(True)
            m = kansai_model(t.CFG, seed=3).to(BF16)
            data = np.random.default_rng(0).integers(0, 64, (t.CFG["batch"], t.CFG["seq"] + 1))
            loss = m(data[:, :-1].tolist()).reshape([t.CFG["batch"] * t.CFG["seq"], t.CFG["vocab"]]).cross_entropy_index(
                data[:, 1:].reshape(-1).tolist())
            core.gpu_sync()
            core.reset_gpu_stats()
            core.set_gpu_profiling(True)
            loss.backward()
            core.gpu_sync()
            core.set_gpu_profiling(False)
            counts = {n: c for n, _, c in core.gpu_profile()}
        finally:
            core.set_gpu_profiling(False)
            core.set_gpu_compute(False)
            core.set_fold_gradients(True)
        return hashes, counts

    folded, counts_folded = run(True)
    added, counts_added = run(False)
    assert folded == added, (folded, added)
    assert counts_folded.get("broadcast_binary", 0) == 0, counts_folded
    assert counts_added.get("broadcast_binary", 0) == 4 * t.CFG["layers"], counts_added
    print(f"three GPU training steps: the same bits with gradients folded and added; folded, a backward runs no add "
          f"kernel ({counts_added['broadcast_binary']} adds separate, {counts_folded.get('gemm_lp_epilogue', 0)} "
          "products and the LayerNorms absorb them): OK")


def check_repeated_input():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((128, 128)) * 0.1
    g = rng.standard_normal((128, 128))
    outs = []
    core.set_gpu_compute(True)
    try:
        for fold in (True, False):
            core.set_fold_gradients(fold)
            x = tensor(a, BF16)
            y = x.matmul(x).add(x)   # x reaches the matmul twice and the add once
            y.backward(tensor(g, BF16, False))
            core.gpu_sync()
            outs.append(x.grad)
    finally:
        core.set_fold_gradients(True)
        core.set_gpu_compute(False)
    assert outs[0].tobytes() == outs[1].tobytes()
    xg = np.array(tensor(a, BF16, False).to(F32).tolist(), np.float64).reshape(a.shape)
    gg = np.array(tensor(g, BF16, False).to(F32).tolist(), np.float64).reshape(g.shape)
    want = gg @ xg.T + xg.T @ gg + gg
    got = np.array(outs[0].to(F32).tolist(), np.float64).reshape(a.shape)
    assert np.abs(got - want).max() <= 2e-2 * np.abs(want).max(), np.abs(got - want).max()
    print("an input used twice by one node: not folded, the same gradient as with folding off: OK")


if __name__ == "__main__":
    check_heads_layout()
    if core.metal_available() and core.gpu_low_precision_gemm_exact():
        check_training_bits_and_adds()
        check_repeated_input()
    else:
        print("no Metal device (or no native low-precision product): the folding checks are skipped")
    print("\nGradient folding test passed.")
