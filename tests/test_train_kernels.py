"""The fast training path (backend/cpu/src/TrainOps.cpp, the rewritten broadcast kernels in Ops.cpp, the fused
LayerNorm / softmax / cross-entropy / AdamW, reshape views): each is checked against the slower composition it
replaced, bit for bit where it promises the same arithmetic, and to float tolerance where it computes a gradient by
a different (fused) formula. Also: results do not depend on the number of threads."""

import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core
from kansai import nn, optim

rng = np.random.default_rng(0)


def T(a, grad=False):
    a = np.ascontiguousarray(a, np.float32)
    t = core.from_bytes(a, "float32", list(a.shape))
    if grad:
        t._set_requires_grad(True)
    return t


def A(t):
    return np.frombuffer(t.tobytes(), np.float32).reshape(t.shape)


def same_bits(x, y):
    return np.array_equal(np.asarray(x, np.float32).view(np.uint32), np.asarray(y, np.float32).view(np.uint32))


def rel(x, y):
    return float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))


# ---- broadcast add/sub/mul/compare: bit-identical to numpy's float32 elementwise ops, small and large (threaded)
shapes = [((3, 4), (4,)), ((3, 4), (3, 1)), ((2, 3, 4), (1, 3, 1)), ((5, 1, 4), (1, 6, 1)), ((64, 64, 192), (192,)),
          ((64, 64, 192), (64, 64, 1)), ((32, 6, 64, 64), (1, 1, 64, 64)), ((2, 1, 3, 1, 5), (4, 1, 2, 5)), ((7,), ()),
          ((300, 257), (1,)), ((1, 257), (300, 1))]
for sa, sb in shapes:
    a = rng.standard_normal(sa).astype(np.float32)
    b = rng.standard_normal(sb).astype(np.float32) if sb else np.float32(rng.standard_normal())
    ta, tb = T(a), T(np.reshape(b, sb if sb else (1,)))
    for name, ref in (("add", a + b), ("sub", a - b), ("mul", a * b), ("gt", (a > b).astype(np.float32)),
                      ("lt", (a < b).astype(np.float32))):
        got = A(getattr(ta, name)(tb))
        assert got.shape == ref.shape and same_bits(got, ref), (name, sa, sb)
print(f"broadcast add/sub/mul/gt/lt over {len(shapes)} shape pairs (up to 1.6 M elements, threaded): bit-identical to numpy: OK")

# ---- reduce_to_shape: each target element sums its inputs in increasing order (the original kernel's order)
def seq_reduce(g, target):
    pad = (1,) * (g.ndim - len(target)) + tuple(target)
    idx = np.indices(g.shape).reshape(g.ndim, -1)
    tidx = np.stack([idx[d] if pad[d] != 1 else np.zeros_like(idx[d]) for d in range(g.ndim)])
    flat = np.ravel_multi_index(tidx[g.ndim - len(target):] if target else np.zeros((1, idx.shape[1]), int),
                                target if target else (1,))
    out = np.zeros(int(np.prod(target)) if target else 1, np.float32)
    np.add.at(out, flat, g.reshape(-1))
    return out.reshape(target)

for gs, ts in (((64, 64, 192), (192,)), ((64, 64, 192), (64, 64, 1)), ((32, 6, 64, 64), (1, 1, 64, 64)),
               ((8, 5, 7), (8, 1, 7)), ((300, 257), (1, 257)), ((4, 3, 2, 5), (3, 1, 5)), ((9, 11), (1, 1))):
    g = rng.standard_normal(gs).astype(np.float32)
    got = A(core.reduce_to_shape(T(g), list(ts)))
    assert same_bits(got, seq_reduce(g, ts)), (gs, ts)
    bt = A(core.broadcast_to_shape(T(seq_reduce(g, ts)), list(gs)))
    assert same_bits(bt, np.broadcast_to(seq_reduce(g, ts), gs))
print("reduce_to_shape (7 patterns, incl. threaded ones) matches a sequential-order reference bit for bit; "
      "broadcast_to_shape matches numpy: OK")

# ---- transpose (threaded path) against numpy
for sh, d0, d1 in (((64, 64, 6, 32), 1, 2), ((64, 6, 64, 32), 2, 3), ((40, 50, 60), 0, 2), ((3, 4), 0, 1)):
    x = rng.standard_normal(sh).astype(np.float32)
    assert same_bits(A(T(x).transpose(d0, d1)), np.swapaxes(x, d0, d1)), sh
print("transpose (head split/merge sizes, threaded) equals numpy: OK")

# ---- softmax over the last axis: the fused kernel gives the composition's exact bits; gradient to float tolerance
def softmax_composed(x, d):
    m = x.max(d, True)
    e = x.sub(m).exp()
    return e.div(e.sum(d, True))

x = rng.standard_normal((32, 6, 64, 64)).astype(np.float32) * 3
xf, xc = T(x, True), T(x, True)
yf, yc = xf.softmax(3), softmax_composed(xc, 3)
assert same_bits(A(yf), A(yc))
w = T(rng.standard_normal(x.shape))
yf.mul(w).sum().backward()
yc.mul(w).sum().backward()
e = rel(A(xf.grad), A(xc.grad))
assert e < 1e-5, e
# scale and an additive (1, 1, T, T) mask fused in, against mul -> add -> softmax
mask = np.triu(np.full((64, 64), -1e9, np.float32), 1)[None, None]
xf, xc = T(x, True), T(x, True)
yf = core.fused_softmax(xf, scale=0.125, mask=T(mask))
yc = softmax_composed(xc.mul(T([0.125])).add(T(mask)), 3)
assert same_bits(A(yf), A(yc))
yf.mul(w).sum().backward()
yc.mul(w).sum().backward()
e2 = rel(A(xf.grad), A(xc.grad))
assert e2 < 1e-5, e2
# a mask that cannot be row-broadcast, and one that needs its own gradient, take the composed path
odd = rng.standard_normal((32, 1, 64, 1)).astype(np.float32)
assert same_bits(A(core.fused_softmax(T(x), scale=0.5, mask=T(odd))), A(softmax_composed(T(x).mul(T([0.5])).add(T(odd)), 3)))
mg = T(mask[0, 0] * 0 + rng.standard_normal((64, 64)).astype(np.float32), True)
core.fused_softmax(T(x, True), scale=0.5, mask=mg).mul(w).sum().backward()
assert mg.grad is not None
print(f"softmax: fused forward bit-identical to max/sub/exp/sum/div (also with scale + causal mask); gradients "
      f"within {max(e, e2):.1e}; unusual or learned masks fall back to the composition: OK")

# ---- LayerNorm: fused forward bit-identical to the composition; gradients of x, weight, bias to float tolerance
ln = nn.LayerNorm(192)
ln.weight.add_(T(rng.standard_normal(192) * 0.1))
ln.bias.add_(T(rng.standard_normal(192) * 0.1))
x = rng.standard_normal((64, 64, 192)).astype(np.float32) * 2 + 0.5
xf, xc = T(x, True), T(x, True)
yf, yc = ln(xf), ln.forward_composed(xc)
assert same_bits(A(yf), A(yc))
w = T(rng.standard_normal(x.shape))
yf.mul(w).sum().backward()
gw_f, gb_f = A(ln.weight.grad).copy(), A(ln.bias.grad).copy()
ln.zero_grad()
yc.mul(w).sum().backward()
errs = [rel(A(xf.grad), A(xc.grad)), rel(gw_f, A(ln.weight.grad)), rel(gb_f, A(ln.bias.grad))]
assert max(errs) < 2e-5, errs
print(f"LayerNorm: fused forward bit-identical to the 10-op composition; dx, dweight, dbias within {max(errs):.1e}: OK")

# ---- cross-entropy from integer targets against the one-hot composition
N, V = 512, 1000
logits = rng.standard_normal((N, V)).astype(np.float32) * 4
tg = rng.integers(0, V, N)
onehot = np.zeros((N, V), np.float32)
onehot[np.arange(N), tg] = 1
lf, lc = T(logits, True), T(logits, True)
a, b = lf.cross_entropy_index(tg), lc.cross_entropy(T(onehot))
assert abs(A(a)[0] - A(b)[0]) < 1e-5 * abs(A(b)[0]), (A(a), A(b))
a.backward()
b.backward()
e = rel(A(lf.grad), A(lc.grad))
assert e < 1e-5, e
for targets in (tg.astype(np.int32), tg.tolist(), tg.astype(np.uint16)):
    assert A(T(logits).cross_entropy_index(targets))[0] == A(a)[0]
for bad in ([0] * (N - 1), np.full(N, V)):
    try:
        T(logits).cross_entropy_index(bad); raise SystemExit("a bad target list was accepted")
    except (RuntimeError, ValueError):
        pass
print(f"cross_entropy_index: loss within 1e-5 and gradient within {e:.1e} of the one-hot composition; accepts lists "
      "and int16/32/64 arrays; refuses wrong lengths and out-of-range classes: OK")

# ---- fused AdamW / Adam: bit-identical to the composed update, over several steps
def composed_adam(p, g, m, v, t, lr, b1, b2, eps, wd):
    if wd:
        p.add_(p, alpha=-lr * wd)
    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
    m = m.mul(T([b1])).add(g.mul(T([1 - b1])))
    v = v.mul(T([b2])).add(g.mul(g).mul(T([1 - b2])))
    upd = m.div(v.mul(T([1 / bc2])).sqrt().add(T([eps]))).mul(T([lr / bc1]))
    p.add_(upd, alpha=-1.0)
    return m, v

for wd, cls in ((0.1, optim.AdamW), (0.0, optim.Adam)):
    p0 = rng.standard_normal((300, 70)).astype(np.float32)
    pf, pc = T(p0, True), T(p0)
    opt = cls([pf], lr=3e-3, betas=(0.9, 0.95), eps=1e-8, **({"weight_decay": wd} if cls is optim.AdamW else {}))
    m, v = T(np.zeros_like(p0)), T(np.zeros_like(p0))
    for t in range(1, 6):
        g = rng.standard_normal(p0.shape).astype(np.float32)
        pf.zero_grad()
        pf.mul(T(g)).sum().backward()
        opt.step()
        m, v = composed_adam(pc, T(g), m, v, t, 3e-3, 0.9, 0.95, 1e-8, wd)
        assert same_bits(A(pf), A(pc)), (cls.__name__, t)
print("fused Adam and AdamW steps are bit-identical to the composed ten-op update over 5 steps: OK")

# ---- reshape is a view; a parameter's gradient never shares memory with another tensor
x = T(rng.standard_normal((4, 6)))
y = x.reshape([2, 12])
x.add_(T(np.ones((4, 6))), 1.0)
assert same_bits(A(y).reshape(4, 6), A(x))
p1, p2 = T(np.ones((3,)), True), T(np.ones((3,)), True)
p1.add(p2).sum().backward()
p1.grad.add_(p1.grad, 1.0)
assert A(p2.grad).tolist() == [1.0, 1.0, 1.0], A(p2.grad)
q = T(np.ones((2, 3)), True)
q.reshape([6]).mul(T(np.arange(6.0))).sum().backward()
assert A(q.grad).tolist() == [[0, 1, 2], [3, 4, 5]]
print("reshape shares storage (a write through one is visible in the other); two parameters never share one "
      "gradient buffer, so in-place clipping scales each once: OK")

# ---- a training step gives the same bits with 1 thread and with all of them
script = r"""
import sys, numpy as np
sys.path.insert(0, %r)
from kansai import _core as core, nn, optim
rng = np.random.default_rng(3)
blk = nn.TransformerBlock(96, 4, 256, seed=11)
ln = nn.LayerNorm(96)
head = nn.Linear(96, 300, seed=12)
ps = blk.parameters() + ln.parameters() + head.parameters()
opt = optim.AdamW(ps, lr=1e-3, weight_decay=0.1)
T = 64
mask = core.from_bytes(np.triu(np.full((T, T), -1e9, np.float32), 1), "float32", [1, 1, T, T])
out = []
for step in range(3):
    x = core.from_bytes(rng.standard_normal((16, T, 96)).astype(np.float32), "float32", [16, T, 96])
    y = rng.integers(0, 300, 16 * T)
    loss = head(ln(blk(x, mask=mask))).reshape([16 * T, 300]).cross_entropy_index(y)
    for p in ps: p.zero_grad()
    loss.backward()
    optim.clip_grad_norm_(ps, 1.0)
    opt.step()
    out.append(np.frombuffer(loss.tobytes(), np.uint32)[0])
print(" ".join(map(str, out)), np.frombuffer(ps[0].tobytes(), np.uint32).sum())
""" % os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
res = []
for th in ("1", "3", ""):
    env = dict(os.environ)
    env.pop("KANSAI_THREADS", None)
    if th:
        env["KANSAI_THREADS"] = th
    res.append(subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True).stdout)
assert res[0] == res[1] == res[2], res
print("three training steps of a transformer block (attention, LayerNorm, GELU, fused CE, AdamW, clipping) give "
      "identical bits with 1, 3 and all threads: OK")

print("\nTraining kernels test passed.")
