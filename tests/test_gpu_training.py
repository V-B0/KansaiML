"""GPU compute for training (core/src/Compute.cpp, kan::metal::gemm): with kansai.use_gpu(), large matrix multiplies --
plain, (..., K) @ (K, N), and attention's batched products, forward and both gradients -- run on the Apple GPU in
place on the tensors' own memory. Checked against the CPU path (float rounding, since the GPU sums in a different
order), over three training steps of a transformer, and run to run on the GPU."""

import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import kansai
from kansai import _core as core

if not core.metal_available():
    print("no Metal device: GPU training test skipped")
    sys.exit(0)

rng = np.random.default_rng(0)


def T(a, grad=False):
    a = np.ascontiguousarray(a, np.float32)
    t = core.from_bytes(a, "float32", list(a.shape))
    if grad:
        t._set_requires_grad(True)
    return t


def A(t):
    return np.frombuffer(t.tobytes(), np.float32).reshape(t.shape)


def rel(x, y):
    return float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))


def run(gpu, fn):
    kansai.use_gpu(gpu)
    try:
        return fn()
    finally:
        kansai.use_gpu(False)


cases = [("2-D", (300, 256), (256, 200)), ("(..., K) @ (K, N)", (8, 64, 192), (192, 512)),
         ("batched (attention)", (8, 4, 128, 32), (8, 4, 32, 128)), ("batched, longer reduce", (6, 4, 64, 128), (6, 4, 128, 64))]
worst = 0.0
for label, sa, sb in cases:
    a0, b0 = rng.standard_normal(sa), rng.standard_normal(sb)
    w0 = rng.standard_normal(sa[:-1] + sb[-1:])
    def step():
        a, b = T(a0, True), T(b0, True)
        y = a.matmul(b)
        y.mul(T(w0)).sum().backward()
        return A(y).copy(), A(a.grad).copy(), A(b.grad).copy()
    cpu = run(False, step)
    n0 = core.gpu_dispatches()
    gpu = run(True, step)
    assert core.gpu_dispatches() - n0 >= 3, (label, core.gpu_dispatches() - n0)   # forward and both gradients ran there
    errs = [rel(g, c) for g, c in zip(gpu, cpu)]
    worst = max(worst, *errs)
    assert max(errs) < 1e-5, (label, errs)
print(f"matmul on the GPU (2-D, folded, batched; forward, d/da, d/db; every one dispatched there) matches the CPU "
      f"within {worst:.1e}: OK" + (" (bit for bit: MPS and Accelerate both accumulate along K in order here)" if worst == 0 else ""))

# every other training kernel, at sizes above its GPU threshold, against the CPU kernel (forward and gradients)
from kansai import nn, optim


def both(fn):
    cpu = run(False, fn)
    n0 = core.gpu_dispatches()
    gpu = run(True, fn)
    return cpu, gpu, core.gpu_dispatches() - n0


mask = np.triu(np.full((128, 128), -1e9, np.float32), 1)[None, None]
xs = rng.standard_normal((16, 4, 128, 128)) * 3
ws = rng.standard_normal(xs.shape)
def softmax_case():
    x = T(xs, True)
    y = core.fused_softmax(x, scale=0.125, mask=T(mask))
    y.mul(T(ws)).sum().backward()
    return A(y).copy(), A(x.grad).copy()

ln = nn.LayerNorm(128)
ln.weight.add_(T(rng.standard_normal(128) * 0.1)); ln.bias.add_(T(rng.standard_normal(128) * 0.1))
xl = rng.standard_normal((64, 512, 128)) * 2 + 0.5
wl = rng.standard_normal(xl.shape)
def layernorm_case():
    ln.zero_grad()
    x = T(xl, True)
    y = ln(x)
    y.mul(T(wl)).sum().backward()
    return A(y).copy(), A(x.grad).copy(), A(ln.weight.grad).copy(), A(ln.bias.grad).copy()

xg = rng.standard_normal((64, 128, 128)) * 2
wg = rng.standard_normal(xg.shape)
def gelu_case():
    x = T(xg, True)
    y = x.gelu()
    y.mul(T(wg)).sum().backward()
    return A(y).copy(), A(x.grad).copy()

lg = rng.standard_normal((512, 2048)) * 4
tg = rng.integers(0, 2048, 512)
def ce_case():
    x = T(lg, True)
    loss = x.cross_entropy_index(tg)
    loss.backward()
    return A(loss).copy(), A(x.grad).copy()

xb, bb = rng.standard_normal((64, 512, 128)), rng.standard_normal(128)
def broadcast_case():
    x, b = T(xb, True), T(bb, True)
    y = x.add(b).mul(T(xb)).sub(T(xb * 0.5))
    y.sum().backward()
    return A(y).copy(), A(x.grad).copy(), A(b.grad).copy()

xt = rng.standard_normal((64, 512, 4, 32))
def transpose_case():
    x = T(xt, True)
    y = x.transpose(1, 2)
    y.mul(T(np.swapaxes(xt, 1, 2))).sum().backward()
    return A(y).copy(), A(x.grad).copy()

p0 = rng.standard_normal((2048, 2048)) * 0.1
gs = [rng.standard_normal(p0.shape) for _ in range(3)]
def adam_case():
    p = T(p0, True)
    opt = optim.AdamW([p], lr=1e-3, weight_decay=0.1)
    for g in gs:
        p.zero_grad(); p.mul(T(g)).sum().backward(); opt.step()
    return (A(p).copy(),)

# broadcast: the bias gradient sums 32,768 rows; the GPU sums them in parallel chunks, the CPU in one sequence. Against
# an exact float64 sum the chunks are the closer (relative error 3.5e-7 against the CPU's 4.9e-6), so the tolerance
# is the CPU's own rounding.
for label, fn, tol in (("softmax with scale and causal mask", softmax_case, 2e-5), ("LayerNorm", layernorm_case, 2e-4),
                       ("GELU", gelu_case, 2e-6), ("cross-entropy", ce_case, 2e-5), ("broadcast add/mul/sub", broadcast_case, 1e-5),
                       ("transpose", transpose_case, 0.0), ("AdamW (3 steps)", adam_case, 1e-6)):
    cpu, gpu, nd = both(fn)
    errs = [rel(g, c) for g, c in zip(gpu, cpu)]
    assert nd > 0, (label, "nothing ran on the GPU")
    assert max(errs) <= tol, (label, errs)
    print(f"{label} on the GPU ({nd} dispatches): within {max(errs):.1e} of the CPU kernels: OK")

# gradient clipping on the GPU (norm, factor and scaling all there, every gradient however small), both when it
# scales (norm above the maximum) and when it leaves the gradients alone, against the exact float64 result. The GPU
# sums the squares in parallel chunks; the CPU clipper sums each gradient's squares in one float32 sequence, which
# over 524K elements is off by ~1e-4, so it is held to 1e-3.
gshapes = [(300, 200), (200,), (8192, 64), (64,), (3,)]
g0 = [(rng.standard_normal(sh) * 0.05).astype(np.float32) for sh in gshapes]
def clip_case(max_norm):
    def fn():
        ps_ = [T(np.zeros(sh), True) for sh in gshapes]
        for p, g in zip(ps_, g0):
            p.mul(T(g)).sum().backward()        # p.grad = g
        norm = optim.clip_grad_norm_(ps_, max_norm)
        return [norm] + [A(p.grad).copy() for p in ps_]
    return fn
for max_norm in (1.0, 1e6):
    cpu, gpu, nd = both(clip_case(max_norm))
    exact = float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for g in g0)))
    coef = min(1.0, max_norm / (exact + 1e-6))
    want = [g.astype(np.float64) * coef for g in g0]
    for label, res, tol in (("GPU", gpu, 1e-6), ("CPU", cpu, 1e-3)):
        assert abs(res[0] - exact) / exact < tol, (label, res[0], exact)
        assert max(rel(r, w) for r, w in zip(res[1:], want)) < tol, (label, max_norm)
    if coef == 1.0:
        assert all(np.array_equal(r, g) for r, g in zip(gpu[1:], g0))   # left alone: the same bits
    print(f"clip_grad_norm_ (max {max_norm:g}, norm {exact:.3f}) on the GPU: norm {abs(gpu[0] - exact) / exact:.1e} and "
          f"gradients {max(rel(r, w) for r, w in zip(gpu[1:], want)):.1e} from exact (the CPU clipper: "
          f"{abs(cpu[0] - exact) / exact:.1e}): OK")

# small products stay on the CPU (a dispatch would cost more than the work): identical bits with GPU compute on
a0, b0 = rng.standard_normal((16, 16)), rng.standard_normal((16, 16))
n0 = core.gpu_dispatches()
assert np.array_equal(run(True, lambda: A(T(a0).matmul(T(b0)))), A(T(a0).matmul(T(b0))))
assert core.gpu_dispatches() == n0
print("a product below the dispatch threshold runs on the CPU, bit-identical: OK")

script = r"""
import sys, numpy as np
sys.path.insert(0, %r)
import kansai
from kansai import _core as core, nn, optim
if sys.argv[1] == "gpu":
    kansai.use_gpu(True)
rng = np.random.default_rng(3)
blk = nn.TransformerBlock(128, 4, 512, seed=11)
ln = nn.LayerNorm(128)
head = nn.Linear(128, 1000, seed=12)
ps = blk.parameters() + ln.parameters() + head.parameters()
opt = optim.AdamW(ps, lr=1e-3, weight_decay=0.1)
T = 128
mask = core.from_bytes(np.triu(np.full((T, T), -1e9, np.float32), 1), "float32", [1, 1, T, T])
out = []
for step in range(3):
    x = core.from_bytes(rng.standard_normal((8, T, 128)).astype(np.float32), "float32", [8, T, 128])
    y = rng.integers(0, 1000, 8 * T)
    loss = head(ln(blk(x, mask=mask))).reshape([8 * T, 1000]).cross_entropy_index(y)
    for p in ps: p.zero_grad()
    loss.backward()
    optim.clip_grad_norm_(ps, 1.0)
    opt.step()
    out.append(loss.tolist()[0])
print(" ".join(repr(v) for v in out), repr(float(np.frombuffer(ps[0].tobytes(), np.float32).astype(np.float64).sum())), core.gpu_dispatches())
""" % os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
res = {m: subprocess.run([sys.executable, "-c", script, m], capture_output=True, text=True, check=True).stdout.split()
       for m in ("cpu", "gpu")}
gpu_again = subprocess.run([sys.executable, "-c", script, "gpu"], capture_output=True, text=True, check=True).stdout.split()
assert int(res["cpu"][-1]) == 0 and int(res["gpu"][-1]) > 0, (res["cpu"][-1], res["gpu"][-1])
c, g = np.array(res["cpu"][:-1], float), np.array(res["gpu"][:-1], float)
d = float(np.abs(g - c).max() / np.abs(c).max())
assert d < 1e-4, (res, d)
assert gpu_again == res["gpu"], (gpu_again, res["gpu"])
print(f"three AdamW steps of a transformer block with its matmuls on the GPU ({res['gpu'][-1]} GPU dispatches): losses and "
      f"weights within {d:.1e} of the CPU run, and a second GPU run gives identical bits: OK")

# the per-thread switch: one thread computes on the GPU while another stays on the CPU
import threading
seen = {}
def worker():
    core.set_thread_gpu_compute(1)
    seen["worker"] = core.gpu_compute()
    n0 = core.gpu_dispatches()
    A(T(rng.standard_normal((300, 256))).matmul(T(rng.standard_normal((256, 200)))))
    seen["worker_dispatched"] = core.gpu_dispatches() - n0
th = threading.Thread(target=worker); th.start(); th.join()
assert seen == {"worker": True, "worker_dispatched": 1} and not core.gpu_compute(), (seen, core.gpu_compute())
print("set_thread_gpu_compute turns the GPU on for one thread only: OK")

# the GPU stream: ops are queued without waiting, and the CPU waits only when it touches tensor memory
def chain(gpu):
    kansai.use_gpu(gpu)
    try:
        x = T(rng_chain.standard_normal((512, 256)))
        w = T(rng_chain.standard_normal((256, 256)) * 0.06)
        for _ in range(60):                      # temporaries die while their GPU work may still be queued
            x = x.matmul(w).gelu().add(x)
        core.gpu_sync()
        return A(x).copy()
    finally:
        kansai.use_gpu(False)
rng_chain = np.random.default_rng(5); c_ref = chain(False)
rng_chain = np.random.default_rng(5); c_gpu = chain(True)
assert rel(c_gpu, c_ref) < 1e-5, rel(c_gpu, c_ref)
print(f"a 180-op chain queued on the GPU (temporaries freed while still queued), read once at the end: within "
      f"{rel(c_gpu, c_ref):.1e} of the CPU: OK")

# write-after-read: a CPU write into a tensor that queued GPU work still reads must wait for that work first
kansai.use_gpu(True)
x0 = rng.standard_normal((1024, 512)); w0 = rng.standard_normal((512, 512))
x, w = T(x0), T(w0)
y = x.matmul(w)                                   # queued
x.add_(T(np.ones_like(x0)), 5.0)                  # a CPU write into x: waits for the queued matmul first
kansai.use_gpu(False)
ref = A(T(x0).matmul(T(w0)))
assert np.array_equal(A(y), ref), float(np.abs(A(y) - ref).max())
print("a CPU write into a tensor still read by queued GPU work waits for it (the queued result uses the old values): OK")

# memory reuse: the same-sized buffers recycled through the block cache while earlier work is still queued
kansai.use_gpu(True)
outs = []
for i in range(20):
    a_ = T(np.full((1024, 1024), float(i), np.float32)); b_ = T(np.eye(1024, dtype=np.float32))
    outs.append(a_.matmul(b_).add(T(np.full((1024,), 0.5, np.float32))))   # a_, b_ and the matmul output die at once
vals = [float(A(o)[3, 7]) for o in outs]
kansai.use_gpu(False)
assert vals == [i + 0.5 for i in range(20)], vals
print("20 rounds of buffers recycled while earlier GPU work was queued: every result intact: OK")

# exiting with GPU work still queued (or after an error mid-step): storages freed during interpreter teardown still
# find the stream's locks alive, and the process exits cleanly
exit_script = r"""
import sys, numpy as np
sys.path.insert(0, %r)
import kansai
from kansai import _core as core
kansai.use_gpu(True)
x = core.from_bytes(np.ones((1024, 512), np.float32), "float32", [1024, 512])
w = core.from_bytes(np.ones((512, 512), np.float32), "float32", [512, 512])
keep = [x.matmul(w).gelu() for _ in range(10)]          # queued, never read
""" % os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
r = subprocess.run([sys.executable, "-c", exit_script], capture_output=True, text=True)
assert r.returncode == 0, (r.returncode, r.stderr[-500:])
print("a process that exits with GPU work still queued exits cleanly: OK")

# a CPU read waits only for the last GPU use of what it reads, not for later, unrelated queued work
kansai.use_gpu(True)
xr = T(rng.standard_normal((1024, 1024))); wr = T(rng.standard_normal((1024, 1024)) * 0.03)
first = xr.matmul(wr)                                      # queued early
big = T(rng.standard_normal((2048, 2048))); later = [big.matmul(big) for _ in range(60)]   # ~0.1 s of later work
opened, _ = core.gpu_progress()
vals = A(first)                                            # waits for `first`'s command buffer only
_, done = core.gpu_progress()
kansai.use_gpu(False)
assert np.allclose(vals, A(xr) @ A(wr), rtol=1e-4, atol=1e-4)
assert done < opened, (done, opened)
core.gpu_sync()
print(f"a read waits only for its own tensor's last GPU use: {opened - done} later command buffers still queued: OK")

# add_ (axpy) on the GPU, including a tensor added into itself (how gradients are scaled in place)
xa0, ya0 = rng.standard_normal(300_000), rng.standard_normal(300_000)
def axpy_case():
    x, y = T(xa0), T(ya0)
    x.add_(y, 0.37); x.add_(x, -0.25)
    return (A(x).copy(),)
cpu, gpu, nd = both(axpy_case)
assert nd >= 2 and rel(gpu[0], cpu[0]) < 1e-6, (nd, rel(gpu[0], cpu[0]))
print(f"add_ on the GPU ({nd} dispatches, one self-aliased): within {rel(gpu[0], cpu[0]):.1e} of the CPU: OK")

print("\nGPU training test passed.")
