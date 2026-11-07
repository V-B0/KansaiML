"""nn.MoE: forward and every gradient against PyTorch with the same weights, the load-balancing bias, and a few training
steps with AdamW on the CPU and the GPU."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import kansai
from kansai import _core as core
from kansai import nn, optim

rng = np.random.default_rng(0)
B, T, D, E, K, W = 3, 7, 16, 6, 2, 12
x_np = rng.standard_normal((B, T, D)).astype(np.float32)


def to_np(t):
    return np.frombuffer(t.tobytes(), np.float32).reshape(t.shape).copy()


def torch_moe(m, x, bias):
    h = x.reshape(-1, D)
    s = (h @ m["router"]).sigmoid()
    picks = torch.from_numpy(np.argsort(-(s.detach().numpy() + bias), axis=1, kind="stable")[:, :K])
    chosen = s.gather(1, picks)
    w = chosen / (chosen.sum(1, keepdim=True) + 1e-20) * 2.5
    y = torch.zeros_like(h)
    for i in range(h.shape[0]):
        for j in range(K):
            e = picks[i, j].item()
            u = F.gelu(h[i] @ m[f"up{e}"] + m[f"ub{e}"])
            y[i] = y[i] + w[i, j] * (u @ m[f"down{e}"] + m[f"db{e}"])
    if "su" in m:
        y = y + F.gelu(h @ m["su"] + m["sub"]) @ m["sd"] + m["sdb"]
    return y.reshape(x.shape), picks


for shared in (None, 9):
    moe = nn.MoE(D, E, K, W, shared_width=shared, seed=3)
    moe.bias[:] = rng.normal(0, 0.05, E).astype(np.float32)
    bias0 = moe.bias.copy()
    t = {"router": moe.router}
    for e in range(E):
        t.update({f"up{e}": moe.up[e].weight, f"ub{e}": moe.up[e].bias, f"down{e}": moe.down[e].weight, f"db{e}": moe.down[e].bias})
    if shared:
        t.update(su=moe.shared[0].weight, sub=moe.shared[0].bias, sd=moe.shared[1].weight, sdb=moe.shared[1].bias)
    m = {k: torch.tensor(to_np(v), requires_grad=True) for k, v in t.items()}
    want, picks = torch_moe(m, torch.from_numpy(x_np), bias0)
    want.pow(2).mean().backward()
    got = moe(core.from_bytes(x_np, core.DType.float32, [B, T, D]))
    assert np.abs(to_np(got) - want.detach().numpy()).max() < 2e-5, "forward differs"
    got.mul(got).mean().backward()
    for k, v in t.items():
        if m[k].grad is None or not m[k].grad.abs().sum():
            assert v.grad is None or np.abs(to_np(v.grad)).max() == 0, f"{k} should be untouched"
        else:
            diff = np.abs(to_np(v.grad) - m[k].grad.numpy()).max()
            assert diff < 2e-4 * max(1.0, m[k].grad.abs().max().item()), f"gradient of {k} differs by {diff}"
    counts = np.bincount(picks.numpy().ravel(), minlength=E)
    assert (moe.load == counts).all()
    assert np.allclose(moe.bias, bias0 - 1e-3 * np.sign(counts - B * T * K / E)), "the bias should push against the load"
    # in evaluation nothing is rebalanced
    moe.eval(); before = moe.bias.copy(); moe(core.from_bytes(x_np, core.DType.float32, [B, T, D])); assert (moe.bias == before).all(); moe.train()

# parameters are found, and unpicked experts survive an optimizer step
moe = nn.MoE(D, 32, K, W, seed=5)
assert sum(p.numel() for p in moe.parameters()) == D * 32 + 32 * (D * W + W + W * D + D)
params = moe.parameters()
opt = optim.AdamW(params, lr=1e-2, weight_decay=0.1)
y_np = rng.standard_normal((B, T, D)).astype(np.float32)
X, Y = core.from_bytes(x_np, core.DType.float32, [B, T, D]), core.from_bytes(y_np, core.DType.float32, [B, T, D])
first = None
for _ in range(30):
    opt.zero_grad()
    e = moe(X).sub(Y)
    loss = e.mul(e).mean()
    loss.backward()
    optim.clip_grad_norm_(params, 1.0)
    opt.step()
    first = first if first is not None else loss.tolist()[0]
assert loss.tolist()[0] < 0.8 * first, "training should reduce the loss"


def steps(gpu):
    kansai.use_gpu(gpu)
    moe = nn.MoE(D, 8, K, 64, shared_width=32, seed=7)
    params = moe.parameters()
    opt = optim.AdamW(params, lr=1e-3, weight_decay=0.1)
    n = 256
    x = np.random.default_rng(1).standard_normal((n, D)).astype(np.float32)
    X, out = core.from_bytes(x, core.DType.float32, [n, D]), []
    for _ in range(5):
        opt.zero_grad()
        y = moe(X)
        loss = y.mul(y).mean()
        loss.backward()
        optim.clip_grad_norm_(params, 1.0)
        opt.step()
        out.append(loss.tolist()[0])
    core.gpu_sync()
    kansai.use_gpu(False)
    return out


if core.metal_available():
    cpu, gpu = steps(False), steps(True)
    assert max(abs(a - b) / a for a, b in zip(cpu, gpu)) < 1e-3, (cpu, gpu)
    print(f"CPU and GPU losses agree within {max(abs(a - b) / a for a, b in zip(cpu, gpu)):.1e}")
else:
    print("no Metal in this build: CPU/GPU agreement skipped")
print("test_moe_train: OK")
