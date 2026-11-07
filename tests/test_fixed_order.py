"""Fixed-order matrix products (backend/cpu/src/FixedGemm.cpp, and the GPU's fixed_gemm in TrainKernels.mm): every
output is the chain of fused multiply-adds over k in increasing order, so the result must equal the scalar definition
bit for bit, for every layout, edge and k block, with subnormals and signed zeros kept, on the SME path, the NEON path
and the GPU alike, on 1 thread or many; batched products and whole training steps follow. Also: off by default, and
use_fixed_order refuses GPU compute (the GPU's other ops don't match the CPU's yet)."""

import hashlib
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import kansai
from kansai import _core as core
from kansai import nn, optim

PKG = os.path.dirname(os.path.dirname(core.__file__))  # the package under test, for the subprocesses below
T = lambda a: core.from_bytes(np.ascontiguousarray(a, np.float32).tobytes(), core.DType.float32, list(a.shape))
A = lambda t: np.frombuffer(t.tobytes(), np.float32).reshape(list(t.shape))
bits = lambda x: np.ascontiguousarray(x, np.float32).view(np.uint32)
KERNELS = ["neon"] + (["sme"] if core.fixed_sme_available() else [])

assert core.fixed_order() == (os.environ.get("KANSAI_FIXED_ORDER") == "1"), "off by default; KANSAI_FIXED_ORDER=1 turns it on"


def product(layout, a, b):
    """Kansai's product in the current mode: 'nn' is a @ b, 'nt' a @ b.T, 'tn' a.T @ b."""
    if layout == "nn":
        return A(T(a).matmul(T(b)))
    return A((core.matmul_nt if layout == "nt" else core.matmul_tn)(T(a), T(b)))


def operands(rng, M, K, N, layout, kind="normal"):
    a, b = rng.standard_normal((M, K)).astype(np.float32), rng.standard_normal((K, N)).astype(np.float32)
    if kind == "edge":  # subnormal products, signed zeros, wide range of magnitudes
        a *= np.float32(2.0) ** rng.integers(-70, 20, a.shape).astype(np.float32)
        b *= np.float32(2.0) ** rng.integers(-70, 20, b.shape).astype(np.float32)
        a[rng.random(a.shape) < 0.1] = -0.0
        b[rng.random(b.shape) < 0.1] = 0.0
        if a.size:
            a.flat[0] = np.float32(1e-40)  # a subnormal input
    if layout == "nt":
        b = np.ascontiguousarray(b.T)
    if layout == "tn":
        a = np.ascontiguousarray(a.T)
    return a, b


def use(kernel):
    core.set_fixed_order(True)
    core.set_fixed_sme(kernel == "sme")
    assert core.fixed_sme() == (kernel == "sme")


rng = np.random.default_rng(31)
shapes = [(1, 1, 1), (1, 7, 1), (7, 5, 3), (8, 256, 12), (9, 257, 13), (31, 33, 47), (32, 512, 32), (33, 513, 31),
          (65, 1100, 97), (129, 40, 1537), (8200, 40, 30), (3, 0, 4)]
checked = 0
for M, K, N in shapes:
    for layout in ("nn", "nt", "tn"):
        for kind in ("normal", "edge"):
            a, b = operands(rng, M, K, N, layout, kind)
            ref = A(core.fixed_matmul_reference(T(a), T(b), layout))
            for kernel in KERNELS:
                use(kernel)
                out = product(layout, a, b)
                assert out.shape == ref.shape
                assert np.array_equal(bits(out), bits(ref)), (M, K, N, layout, kind, kernel)
                checked += 1
core.set_fixed_order(False)
print(f"{checked} products identical to the scalar chain ({', '.join(KERNELS)})")

# A correct product, too: close to float64.
a, b = operands(rng, 64, 700, 48, "nn")
use(KERNELS[-1])
exact = a.astype(np.float64) @ b.astype(np.float64)
err = np.abs(product("nn", a, b) - exact).max() / np.abs(exact).max()
assert err < 1e-5, err
core.set_fixed_order(False)

# Batched products (attention's shapes) are the same chains, item by item.
q, k = rng.standard_normal((2, 3, 64, 16)).astype(np.float32), rng.standard_normal((2, 3, 16, 40)).astype(np.float32)
for kernel in KERNELS:
    use(kernel)
    out = A(T(q).matmul(T(k)))
    for i in range(2):
        for j in range(3):
            ref = A(core.fixed_matmul_reference(T(q[i, j]), T(k[i, j]), "nn"))
            assert np.array_equal(bits(out[i, j]), bits(ref)), (kernel, i, j)
core.set_fixed_order(False)
print("batched products identical item by item")

# Training: a small attention model, 6 AdamW steps, the hash of every parameter after each step. Run here on each
# kernel, and in subprocesses on 1 and 3 threads: all must agree.
TRAIN = r"""
import hashlib, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from kansai import _core as core
from kansai import nn, optim
core.set_fixed_order(True); core.set_fixed_sme(sys.argv[2] == "sme")
rng = np.random.default_rng(5)
x = core.from_bytes(rng.standard_normal((4, 24, 32)).astype(np.float32), core.DType.float32, [4, 24, 32])
y = rng.integers(0, 50, 4 * 24).astype(np.int64)
attn, ln, fc1, fc2 = nn.MultiHeadAttention(32, 4, seed=21), nn.LayerNorm(32), nn.Linear(32, 64, seed=22), nn.Linear(64, 50, seed=23)
params = attn.parameters() + ln.parameters() + fc1.parameters() + fc2.parameters()
opt = optim.AdamW(params, lr=0.01, weight_decay=0.1)
h = []
for step in range(6):
    n = ln(x.add(attn(x, x, x)))
    loss = fc2(fc1(n).gelu()).reshape([4 * 24, 50]).cross_entropy_index(y)
    opt.zero_grad()
    loss.backward(); optim.clip_grad_norm_(params, 1.0); opt.step()
    d = hashlib.sha256()
    for p in params: d.update(p.tobytes())
    h.append(d.hexdigest()[:16])
print(" ".join(h))
"""


def train(kernel, threads=None):
    env = dict(os.environ, **({"KANSAI_THREADS": str(threads)} if threads else {}))
    r = subprocess.run([sys.executable, "-c", TRAIN, PKG, kernel], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


runs = {(kernel, threads): train(kernel, threads) for kernel in KERNELS for threads in (None, 1, 3)}
first = next(iter(runs.values()))
assert len(first) == 6
for key, h in runs.items():
    assert h == first, (key, h, first)
print(f"6 training steps identical on {len(runs)} runs: {', '.join(f'{k} x {t or core.parallel_threads()} threads' for k, t in runs)}")

# The GPU: forward products and both backward layouts (through autograd), then a batched product, equal to the scalar
# chain; and a training run on the GPU repeats bit for bit. (Its other ops differ from the CPU's, so the run itself
# isn't compared with the CPU's.)
try:
    core.set_gpu_compute(True)
except Exception:
    print("no Metal device: skipped the GPU products")
else:
    core.set_fixed_order(True)
    gpu = 0
    for M, K, N in [(64, 64, 64), (65, 33, 70), (100, 257, 129), (300, 17, 513), (256, 512, 128), (128, 1100, 132)]:
        for kind in ("normal", "edge"):
            a, b = operands(rng, M, K, N, "nn", kind)
            g = rng.standard_normal((M, N)).astype(np.float32)
            ta, tb = T(a), T(b)
            ta._set_requires_grad(True)
            tb._set_requires_grad(True)
            d0 = core.gpu_dispatches()
            out = ta.matmul(tb)
            (out * T(g)).sum().backward()
            assert core.gpu_dispatches() > d0
            for x, ref in ((A(out), core.fixed_matmul_reference(T(a), T(b), "nn")), (A(ta.grad), core.fixed_matmul_reference(T(g), T(b), "nt")),
                           (A(tb.grad), core.fixed_matmul_reference(T(a), T(g), "tn"))):
                assert np.array_equal(bits(x), bits(A(ref))), (M, K, N, kind)
                gpu += 1
    out = A(T(q).matmul(T(k)))
    for i in range(2):
        for j in range(3):
            assert np.array_equal(bits(out[i, j]), bits(A(core.fixed_matmul_reference(T(q[i, j]), T(k[i, j]), "nn"))))
    core.set_fixed_order(False)
    core.set_gpu_compute(False)
    gpu_train = TRAIN.replace("core.set_fixed_order(True)", "core.set_fixed_order(True); core.set_gpu_compute(True)")
    runs_gpu = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-c", gpu_train, PKG, "neon"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        runs_gpu.append(r.stdout.split())
    assert runs_gpu[0] == runs_gpu[1] and len(runs_gpu[0]) == 6
    print(f"{gpu} GPU products and a batched one identical to the scalar chain; 6 GPU training steps repeat bit for bit")

# Off again, the products use the BLAS library where one is linked; and the switch refuses GPU compute.
try:
    kansai.use_gpu(True)
except Exception:
    print("no Metal device: skipped the GPU check")
else:
    try:
        kansai.use_fixed_order(True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("use_fixed_order must refuse while GPU compute is on")
    finally:
        kansai.use_gpu(False)
kansai.use_fixed_order(True)
assert core.fixed_order()
kansai.use_fixed_order(False)
assert not core.fixed_order()
print("ok")
