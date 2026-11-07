"""Fused attention (core.attention; metal::attention_fwd / attention_bwd in backend/metal/src/TrainKernels.mm).

Checks:
- with GPU compute on, values and gradients agree with a float64 reference to the dtype's precision, for several head
  sizes, uneven lengths, causal and masked attention;
- a causal flag gives the same bits as the equivalent additive mask (whose masked blocks the kernel then computes);
- runs repeat bit for bit;
- backward still works if GPU compute is turned off after the forward;
- without the GPU it is the composition q k^T -> fused_softmax -> v, exactly;
- MultiHeadAttention uses it for bfloat16 on the GPU ("auto"), close to the separate ops;
- training at a long sequence takes less memory than the separate ops."""

import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "protocol"))

import numpy as np

from kansai import _core as core, nn, optim

F32, BF16, F16 = core.DType.float32, core.DType.bfloat16, core.DType.float16
TOL = {BF16: 1.5e-2, F16: 2e-3, F32: 1e-5}


def tensor(a, dt=F32, grad=True):
    t = core.from_flat(np.asarray(a, np.float32).ravel().tolist(), list(np.shape(a)))
    if dt != F32:
        t = t.to(dt)
    t._set_requires_grad(grad)
    return t


def val(t):
    return np.array(t.to(F32).tolist(), np.float64).reshape(t.shape)


def reference(q, k, v, g, scale, mask, causal):
    """float64 attention and its gradients"""
    s = q @ np.swapaxes(k, -1, -2) * scale
    if mask is not None:
        s = s + mask
    if causal:
        s = np.where(np.tril(np.ones(s.shape[-2:], bool)), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dp = g @ np.swapaxes(v, -1, -2)
    ds = p * (dp - (dp * p).sum(-1, keepdims=True)) * scale
    return p @ v, ds @ k, np.swapaxes(ds, -1, -2) @ q, np.swapaxes(p, -1, -2) @ g


def run(q, k, v, g, dt, scale, mask, causal):
    qt, kt, vt = tensor(q, dt), tensor(k, dt), tensor(v, dt)
    o = core.attention(qt, kt, vt, scale, mask, causal)
    o.backward(tensor(g, dt, False))
    core.gpu_sync()
    return [o, qt.grad, kt.grad, vt.grad]


CASES = [(2, 3, 128, 128, 64), (1, 2, 100, 77, 32), (2, 2, 64, 64, 128), (1, 1, 37, 37, 16)]


def check_against_float64():
    rng = np.random.default_rng(0)
    core.set_gpu_compute(True)
    worst = {}
    try:
        for dt in (BF16, F16, F32):
            for b, h, tq, tk, d in CASES:
                if dt == F32 and d > 64:
                    continue
                for causal, masked in ((False, False), (True, False), (False, True)):
                    if causal and tq != tk:
                        continue
                    q, k, v = (rng.standard_normal((b, h, n, d)) for n in (tq, tk, tk))
                    g = rng.standard_normal((b, h, tq, d))
                    mask = rng.standard_normal((tq, tk)) if masked else None
                    core.gpu_sync()
                    core.reset_gpu_stats()
                    core.set_gpu_profiling(True)
                    got = run(q, k, v, g, dt, 1 / np.sqrt(d), tensor(mask, F32, False) if masked else None, causal)
                    core.set_gpu_profiling(False)
                    ran = {n for n, _, _ in core.gpu_profile()} >= {"attention_fwd", "attention_bwd"}
                    assert ran, "the fused kernels didn't run (did their library build?)"
                    rounded = [val(tensor(x, dt, False)) for x in (q, k, v, g)]   # the reference sees the rounded inputs
                    want = reference(*rounded, 1 / np.sqrt(d), mask, causal)
                    for name, a, w in zip(("o", "dq", "dk", "dv"), got, want):
                        err = np.abs(val(a) - w).max() / np.abs(w).max()
                        worst[dt] = max(worst.get(dt, 0.0), err)
                        assert err < TOL[dt], (dt, (b, h, tq, tk, d), causal, masked, name, err)
    finally:
        core.set_gpu_profiling(False)
        core.set_gpu_compute(False)
    print("fused attention vs float64 (worst relative error): " +
          ", ".join(f"{str(dt).split('.')[-1]} {e:.1e}" for dt, e in worst.items()) + ": OK")


def check_causal_flag_and_repeats():
    rng = np.random.default_rng(1)
    q, k, v, g = (rng.standard_normal((2, 2, 96, 64)) for _ in range(4))
    t = 96
    mask = tensor([[0.0 if j <= i else -1e9 for j in range(t)] for i in range(t)], F32, False)
    core.set_gpu_compute(True)
    try:
        for dt in (BF16, F16):
            a = [x.tobytes() for x in run(q, k, v, g, dt, 0.125, None, True)]
            b = [x.tobytes() for x in run(q, k, v, g, dt, 0.125, None, True)]
            c = [x.tobytes() for x in run(q, k, v, g, dt, 0.125, mask, False)]
            assert a == b, "fused attention doesn't repeat bit for bit"
            assert a == c, "the causal flag and the equivalent -1e9 mask differ"
    finally:
        core.set_gpu_compute(False)
    print("causal flag = its additive mask, bit for bit; runs repeat bit for bit: OK")


def check_backward_without_gpu():
    """GPU compute turned off between forward and backward: the gradients come from the composition (float32 copies)"""
    rng = np.random.default_rng(4)
    q, k, v, g = (rng.standard_normal((1, 2, 64, 32)) for _ in range(4))
    qt, kt, vt = tensor(q, BF16), tensor(k, BF16), tensor(v, BF16)
    core.set_gpu_compute(True)
    try:
        o = core.attention(qt, kt, vt, 0.2, None, True)
        core.gpu_sync()
    finally:
        core.set_gpu_compute(False)
    o.backward(tensor(g, BF16, False))
    want = reference(*[val(tensor(x, BF16, False)) for x in (q, k, v, g)], 0.2, None, True)
    for name, a, w in zip(("dq", "dk", "dv"), (qt.grad, kt.grad, vt.grad), want[1:]):
        err = np.abs(val(a) - w).max() / np.abs(w).max()
        assert err < TOL[BF16], (name, err)
    print("backward after GPU compute is turned off: the composition's gradients, to bfloat16 precision: OK")


def check_cpu_is_the_composition():
    rng = np.random.default_rng(2)
    q, k, v, g = (rng.standard_normal((2, 2, 40, 32)) for _ in range(4))
    for dt in (F32, BF16):
        for causal in (False, True):
            got = [x.tobytes() for x in run(q, k, v, g, dt, 0.2, None, causal)]
            qt, kt, vt = tensor(q, dt), tensor(k, dt), tensor(v, dt)
            m = tensor([[0.0 if j <= i or not causal else -np.inf for j in range(40)] for i in range(40)], F32, False)
            o = core.fused_softmax(qt.matmul(kt.transpose(2, 3)), scale=0.2, mask=m).matmul(vt)
            o.backward(tensor(g, dt, False))
            want = [x.tobytes() for x in (o, qt.grad, kt.grad, vt.grad)]
            assert got == want, (dt, causal)
    print("without the GPU, attention is the composition q k^T -> softmax -> v, bit for bit: OK")


def check_mha():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 64, 128))
    mask = core.from_flat([0.0 if j <= i else -1e9 for i in range(64) for j in range(64)], [1, 1, 64, 64])
    outs = {}
    core.set_gpu_compute(True)
    try:
        for fused in ("auto", False):
            mha = nn.MultiHeadAttention(128, 4, seed=5, fused=fused).to(BF16)
            xt = tensor(x, BF16)
            core.gpu_sync()
            core.reset_gpu_stats()
            core.set_gpu_profiling(True)
            y = mha(xt, xt, xt, mask=mask)
            y.reshape([256, 128]).cross_entropy_index([i % 128 for i in range(256)]).backward()
            core.gpu_sync()
            core.set_gpu_profiling(False)
            names = {n for n, _, _ in core.gpu_profile()}
            assert ("attention_fwd" in names) == (fused == "auto"), (fused, names)
            outs[fused] = [val(y), val(xt.grad)]
    finally:
        core.set_gpu_profiling(False)
        core.set_gpu_compute(False)
    for a, b in zip(outs["auto"], outs[False]):
        assert np.abs(a - b).max() <= 3e-2 * np.abs(b).max(), np.abs(a - b).max()
    print("MultiHeadAttention in bfloat16 on the GPU runs the fused kernel and agrees with the separate ops: OK")


CFG = dict(vocab=256, d=128, heads=4, d_ff=512, layers=2, seq=512, batch=2)


def train_peak(fused, steps=2):
    from t0_train_bench import kansai_model
    core.set_gpu_compute(True)
    m = kansai_model(CFG, seed=3).to(BF16)
    for blk in m.blocks:
        blk.attn.fused = fused
    params = m.parameters()
    opt = optim.AdamW(params, lr=1e-3, seed=1)
    data = np.random.default_rng(0).integers(0, 64, (steps, CFG["batch"], CFG["seq"] + 1))
    core.reset_storage_peak()
    losses = []
    for s in range(steps):
        loss = m(data[s, :, :-1].tolist()).reshape([CFG["batch"] * CFG["seq"], CFG["vocab"]]).cross_entropy_index(
            data[s, :, 1:].reshape(-1).tolist())
        loss.backward()
        losses.append(loss.tolist()[0])
        del loss
        opt.step()
        opt.zero_grad()
    core.gpu_sync()
    return core.storage_bytes()[1], losses


def check_memory():
    def fresh(expr):
        path = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(__file__), "..", "python"),
                os.path.join(os.path.dirname(__file__), "..", "experiments", "protocol")]
        code = f"import sys; sys.path[:0] = {path!r}; import test_fused_attention as t; print({expr})"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, KANSAI_CACHE_MB="0"), check=True)
        return eval(r.stdout.strip().splitlines()[-1])
    pf, lf = fresh("t.train_peak(True)")
    pu, lu = fresh("t.train_peak(False)")
    assert pf < 0.8 * pu, (pf, pu)
    assert abs(lf[-1] - lu[-1]) < 0.01 * lu[-1], (lf, lu)
    print(f"training at 512 tokens: peak memory {pf / pu:.2f}x the separate ops', the same loss to 1 %: OK")


if __name__ == "__main__":
    check_cpu_is_the_composition()
    if not core.metal_available():
        print("no Metal device: the GPU checks are skipped")
    else:
        check_against_float64()
        check_causal_flag_and_repeats()
        check_backward_without_gpu()
        check_mha()
        check_memory()
    print("\nFused attention test passed.")
