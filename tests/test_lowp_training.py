"""Training in float16 / bfloat16 (core/src/DTypeDispatch.hpp, Tensor::matmul's low-precision path, the low-precision
fused ops in core/src/TrainOps.cpp, cpu::adam_step_mixed, nn.Module.to, optim.Adam's `precision`).

Checks: every op's value is the float32 op on the upcast inputs rounded once; gradients agree with float32's to
bfloat16 precision; a GPT trains to float32's loss with about half the activation memory; a bfloat16 run gives the same
bits on 1 and 12 threads (stochastic rounding included); the optimizer's four precisions behave as documented; float32
results are untouched."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "protocol"))

import subprocess

import numpy as np

import kansai
from kansai import _core as core, nn, optim

F32, BF16, F16 = core.DType.float32, core.DType.bfloat16, core.DType.float16


def tensor(a, dt=F32, grad=False):
    t = core.from_flat(np.asarray(a, np.float32).ravel().tolist(), list(np.shape(a)))
    if dt != F32:
        t = t.to(dt)
    t._set_requires_grad(grad)
    return t


def val(t):
    return np.array(t.to(F32).tolist(), np.float32)


def bits(t):
    return t.tobytes()


def check_values_are_rounded_float32():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((3, 5, 8)), rng.standard_normal((8, 6))
    w, bias = rng.standard_normal(8), rng.standard_normal(8)
    for dt in (BF16, F16):
        x, y = tensor(a, dt), tensor(b, dt)
        x32, y32 = x.to(F32), y.to(F32)
        cases = {
            "matmul": (x.matmul(y), x32.matmul(y32)),
            "add": (x.add(x), x32.add(x32)),
            "mul": (x.mul(x), x32.mul(x32)),
            "gelu": (x.gelu(), x32.gelu()),
            "transpose": (x.transpose(0, 2), x32.transpose(0, 2)),
            "layer_norm": (core.layer_norm(x, tensor(w, dt), tensor(bias, dt), 1e-5),
                           core.layer_norm(x32, tensor(w, dt).to(F32), tensor(bias, dt).to(F32), 1e-5)),
            "softmax": (core.fused_softmax(x, scale=0.5), core.fused_softmax(x32, scale=0.5)),
        }
        for name, (got, ref) in cases.items():
            assert got.dtype == dt, (name, got.dtype)
            assert bits(got) == bits(ref.to(dt)), f"{name} {dt}: not the float32 result rounded once"
        loss = x.reshape([15, 8]).cross_entropy_index(list(range(8)) + list(range(7)))
        ref = x32.reshape([15, 8]).cross_entropy_index(list(range(8)) + list(range(7)))
        assert loss.dtype == F32 and loss.tolist() == ref.tolist()
    print("each op's value is float32's on the upcast inputs, rounded once (bfloat16 and float16): OK")


def check_gradients():
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((4, 6, 8)), rng.standard_normal((8, 5)) * 0.3
    w, bias = 1 + 0.1 * rng.standard_normal(8), 0.1 * rng.standard_normal(8)
    grads = {}
    for dt in (F32, BF16):
        x, y = tensor(a, dt, True), tensor(b, dt, True)
        lw, lb = tensor(w, dt, True), tensor(bias, dt, True)
        h = core.layer_norm(x, lw, lb, 1e-5)
        s = core.fused_softmax(h.matmul(h.transpose(1, 2)), scale=0.3)
        z = s.matmul(h).add(h).matmul(y).gelu()
        loss = z.reshape([24, 5]).cross_entropy_index([i % 5 for i in range(24)])
        loss.backward()
        grads[dt] = [val(t.grad) for t in (x, y, lw, lb)]
        assert all(t.grad.dtype == dt for t in (x, y, lw, lb))
    for g16, g32, name in zip(grads[BF16], grads[F32], "x w ln_w ln_b".split()):
        err = np.abs(g16 - g32).max() / (np.abs(g32).max() + 1e-12)
        assert err < 0.05, (name, err)
    print("bfloat16 gradients through LayerNorm, attention, residual, GELU and cross-entropy agree with float32's: OK")


CFG = dict(vocab=256, d=128, heads=4, d_ff=512, layers=4, seq=128, batch=8)


def train(precision, steps, dtype=BF16, gpu=False, seed=3):
    from t0_train_bench import kansai_model
    if gpu:
        core.set_gpu_compute(True)
    m = kansai_model(CFG, seed=seed)
    if dtype != F32:
        m.to(dtype)
    params = m.parameters()
    opt = optim.AdamW(params, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1, precision=precision, seed=11)
    data = np.random.default_rng(0).integers(0, 64, (steps, CFG["batch"], CFG["seq"] + 1))
    core.reset_storage_peak()
    losses = []
    for k in range(steps):
        loss = m(data[k, :, :-1].tolist()).reshape([CFG["batch"] * CFG["seq"], CFG["vocab"]]).cross_entropy_index(
            data[k, :, 1:].reshape(-1).tolist())
        loss.backward()
        losses.append(loss.tolist()[0])
        del loss   # the step's graph goes before the next forward, so the peak is one step's
        optim.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
    core.gpu_sync()
    peak = core.storage_bytes()[1]
    if gpu:
        core.set_gpu_compute(False)
    return losses, peak, b"".join(bits(p) for p in params)


def _in_fresh_process(expr, **env):
    path = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(__file__), "..", "python"),
            os.path.join(os.path.dirname(__file__), "..", "experiments", "protocol")]
    code = f"import sys; sys.path[:0] = {path!r}; import test_lowp_training as t; from kansai import _core as core; print({expr})"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, **env), check=True)
    return r.stdout.strip().splitlines()[-1]


def check_gpt_trains():
    l32, _, _ = train("master", 8, F32)
    for prec in ("master", "kahan", "stochastic", "nearest"):
        l16, _, _ = train(prec, 8)
        assert abs(l16[-1] - l32[-1]) / l32[-1] < 0.01, (prec, l16[-1], l32[-1])
        assert l16[-1] < l16[0] - 0.5
    # peak live memory, each in its own process with the block cache off (cached blocks count as held)
    p32 = float(_in_fresh_process("t.train('master', 3, t.F32)[1]", KANSAI_CACHE_MB="0"))
    p16 = float(_in_fresh_process("t.train('stochastic', 3)[1]", KANSAI_CACHE_MB="0"))
    assert p16 < 0.7 * p32, (p16, p32)
    print(f"a GPT trained in bfloat16 (all four precisions) ends within 1 % of float32's loss ({l32[-1]:.4f}); "
          f"peak live memory {p16 / p32:.2f}x float32's: OK")


def check_bits_across_threads():
    for prec in ("master", "stochastic"):
        outs = {_in_fresh_process(f"__import__('hashlib').sha256(t.train({prec!r}, 3)[2]).hexdigest()", KANSAI_THREADS=n)
                for n in ("1", "12")}
        assert len(outs) == 1, (prec, outs)
    print("bfloat16 training (float32 master, and stochastic rounding) gives the same bits on 1 and 12 threads: OK")


def check_optimizer_precisions():
    # one bfloat16 weight of 1.0 and a gradient whose Adam step (lr) is far below bfloat16's ulp at 1.0 (2^-7)
    def run(prec, steps=300, lr=1e-3):
        p = tensor(np.ones(4096), BF16, True)
        opt = optim.Adam([p], lr=lr, precision=prec, seed=5)
        for _ in range(steps):
            p._set_requires_grad(True)
            p.zero_grad()
            p.sum().backward()
            opt.step()
        return val(p).mean(), opt
    exact = 1.0 - 300 * 1e-3   # Adam's step is ~lr when the gradient is constant
    nearest, _ = run("nearest")
    assert nearest == 1.0, nearest   # every step rounds back to 1.0
    for prec in ("master", "kahan", "stochastic"):
        got, opt = run(prec)
        assert abs(got - exact) < 0.01, (prec, got, exact)
    _, opt = run("master", steps=1)
    assert opt.master[0] is not None and opt.master[0].dtype == F32
    _, opt = run("kahan", steps=1)
    assert opt.comp[0] is not None and opt.comp[0].dtype == BF16
    m = optim.Adam([tensor(np.ones(8), BF16, True)], moments=BF16)
    assert m.m[0].dtype == BF16 and m.v[0].dtype == BF16
    try:
        optim.Adam([tensor(np.ones(8), F16, True)], precision="stochastic")
        raise AssertionError("stochastic rounding accepted a float16 parameter")
    except ValueError:
        pass
    print("updates below an ulp: lost to nearest rounding, kept by a float32 master, Kahan and stochastic rounding: OK")


def check_module_to():
    from t0_train_bench import kansai_model
    m = kansai_model(CFG, seed=3).to(BF16)
    assert all(p.dtype == BF16 and p.requires_grad for p in m.parameters())
    assert m.mask.dtype == F32 and not m.mask.requires_grad   # tensors without a gradient stay as they are
    print("Module.to(bfloat16) converts every parameter and leaves buffers alone: OK")


def check_gpu():
    if not core.metal_available():
        print("GPU: no Metal device, skipped")
        return
    l16, _, _ = train("master", 4, gpu=True)
    lc, _, _ = train("master", 4)
    assert abs(l16[-1] - lc[-1]) / lc[-1] < 0.01, (l16, lc)
    print("bfloat16 training on the GPU matches the CPU's loss to 1 %: OK")


def gpu_ops(rng):
    """(name, function, input arrays, cotangent shape) for the ops a GPT uses, at sizes that run on the GPU."""
    mask = core.from_flat([0.0 if j <= i else -1e9 for i in range(64) for j in range(64)], [1, 1, 64, 64])
    idx = [int(i) for i in rng.integers(0, 96, 512)]
    tgt = [int(i) for i in rng.integers(0, 96, 128)]
    r = lambda *s: rng.standard_normal(s)
    return [
        ("matmul 2-D", lambda a, b: a.matmul(b), [r(96, 128), r(128, 72)]),
        ("matmul (..., M, K) @ (K, N)", lambda a, b: a.matmul(b), [r(4, 40, 96), r(96, 136)]),
        ("matmul batched", lambda a, b: a.matmul(b), [r(2, 4, 64, 32), r(2, 4, 32, 64)]),
        ("add", lambda a, b: a.add(b), [r(8, 64, 96), r(8, 64, 96)]),
        ("bias add", lambda a, b: a.add(b), [r(8, 64, 96), r(96)]),
        ("sub", lambda a, b: a.sub(b), [r(8, 64, 96), r(8, 64, 96)]),
        ("gelu", lambda a: a.gelu(), [r(8, 64, 96)]),
        ("transpose", lambda a: a.transpose(1, 2), [r(4, 64, 4, 24)]),
        ("layer_norm", lambda x, w, b: core.layer_norm(x, w, b, 1e-5), [r(8, 64, 96), 1 + 0.1 * r(96), 0.1 * r(96)]),
        ("masked softmax", lambda a: core.fused_softmax(a, scale=0.3, mask=mask), [r(2, 4, 64, 64)]),
        ("embedding", lambda w: w.index_select(0, idx), [r(96, 64)]),
        ("cross-entropy", lambda a: a.cross_entropy_index(tgt), [r(128, 96)]),
    ]


FROM_SAVED_OUTPUT = {"masked softmax"}


def check_gpu_native():
    """With GPU compute on, float16/bfloat16 ops read and write their own dtype on the GPU (no conversions), and each
    value and gradient is the float32 GPU op's on the upcast operands, rounded once: the rule of the CPU path. Products
    are compared with the fixed-order float32 product (an in-order fma chain), which gpu_gemm_lp reproduces."""
    if not core.metal_available():
        print("GPU native low precision: no Metal device, skipped")
        return
    assert core.gpu_low_precision_gemm_exact(), "this GPU's matrix unit failed the low-precision product's check"
    rng = np.random.default_rng(7)
    ops = gpu_ops(rng)
    core.set_gpu_compute(True)
    results = {}
    try:
        for fixed in (True, False):
            core.set_fixed_order(fixed)
            for dt in (BF16, F16):
                for op_i, (name, fn, vals) in enumerate(ops):
                    ins = [tensor(v, dt, True) for v in vals]
                    d0 = core.gpu_dispatches()
                    y = fn(*ins)
                    g = tensor(np.random.default_rng(op_i).standard_normal(y.shape) if y.dtype != F32 else [1.0], y.dtype)
                    y.backward(g)
                    core.gpu_sync()
                    assert core.gpu_dispatches() > d0, name
                    got = [bits(y)] + [bits(t.grad) for t in ins]
                    assert all(t.grad.dtype == dt for t in ins), name
                    results.setdefault((dt, name), []).append(got)
                    if not fixed:
                        continue
                    ins32 = [tensor(np.array(t.to(F32).tolist(), np.float32).reshape(t.shape), F32, True) for t in ins]
                    y32 = fn(*ins32)
                    y32.backward(g.to(F32))
                    want = [bits(y32.to(y.dtype))] + [bits(t.grad.to(dt)) for t in ins32]
                    for k, (a, b) in enumerate(zip(got, want)):
                        if k > 0 and name in FROM_SAVED_OUTPUT:
                            # its gradient comes from the saved (rounded) output, as float32's does from its own
                            # output: float32's gradient to the dtype's precision, not its bits
                            g16, g32 = val(ins[k - 1].grad), val(ins32[k - 1].grad)
                            assert np.abs(g16 - g32).max() <= 2 ** -6 * np.abs(g32).max(), (name, dt)
                            continue
                        assert a == b, f"{name} {dt}: {'value' if k == 0 else f'gradient {k}'} is not float32's rounded once"
    finally:
        core.set_fixed_order(False)
        core.set_gpu_compute(False)
    for key, (in_fixed, in_default) in results.items():
        assert in_fixed == in_default, f"{key}: the low-precision GPU op depends on fixed_order"
    # a training step converts nothing: the profile has no conversion kernels
    from t0_train_bench import kansai_model
    core.set_gpu_compute(True)
    try:
        m = kansai_model(CFG, seed=3).to(BF16)
        opt = optim.AdamW(m.parameters(), lr=1e-3, seed=1)
        data = np.random.default_rng(0).integers(0, 64, (CFG["batch"], CFG["seq"] + 1))
        core.gpu_sync()
        core.reset_gpu_stats()
        core.set_gpu_profiling(True)
        loss = m(data[:, :-1].tolist()).reshape([CFG["batch"] * CFG["seq"], CFG["vocab"]]).cross_entropy_index(
            data[:, 1:].reshape(-1).tolist())
        loss.backward()
        optim.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        core.gpu_sync()
        names = {n for n, _, _ in core.gpu_profile()}
    finally:
        core.set_gpu_profiling(False)
        core.set_gpu_compute(False)
    assert "gemm_lp" in names and not names & {"cast_to_f32", "cast_from_f32", "gemm"}, names
    print(f"GPU float16/bfloat16: {len(ops)} ops' values and gradients are float32's rounded once, the same in both "
          f"modes; a training step runs {len(names)} kernels and no conversion: OK")


def check_gpu_memory():
    if not core.metal_available():
        return
    p32 = float(_in_fresh_process("t.train('master', 3, t.F32, gpu=True)[1]", KANSAI_CACHE_MB="0"))
    p16 = float(_in_fresh_process("t.train('master', 3, gpu=True)[1]", KANSAI_CACHE_MB="0"))
    assert p16 < 0.7 * p32, (p16, p32)
    print(f"on the GPU, bfloat16 training's peak memory is {p16 / p32:.2f}x float32's: OK")


if __name__ == "__main__":
    check_values_are_rounded_float32()
    check_gradients()
    check_module_to()
    check_optimizer_precisions()
    check_gpt_trains()
    check_bits_across_threads()
    check_gpu()
    check_gpu_native()
    check_gpu_memory()
    print("\nLow-precision training test passed.")
