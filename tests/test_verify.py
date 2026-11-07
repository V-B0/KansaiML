"""Refereed delegation (python/kansai/verify.py): snapshots restore exactly and replay bit for bit; two honest runs agree
at every step; a cheat at any step is found at that step, with at most ceil(log2 n) + 1 hashes asked of each party and
one replayed step; a party that hands the referee a state other than the one it committed to is blamed."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core
from kansai import nn, optim
from kansai.verify import Run, restore, settle, snapshot, snapshot_hash

rng = np.random.default_rng(4)
X = rng.standard_normal((256, 8)).astype(np.float32)
Y = (X @ rng.standard_normal((8, 2)) + 0.1).astype(np.float32)
m = nn.Sequential(nn.Linear(8, 16, seed=11), nn.Tanh(), nn.Linear(16, 2, seed=12))
params = m.parameters()
opt = optim.AdamW(params, lr=0.01, weight_decay=0.1)
N = 32


def batch(k):
    rows = np.random.default_rng([9, k]).integers(0, len(X), 16)  # step k's batch depends on k alone
    return core.from_bytes(X[rows], core.DType.float32, [16, 8]), core.from_bytes(Y[rows], core.DType.float32, [16, 2])


def step(snap, k, cheat=None):
    restore(params, opt, snap)
    x, y = batch(k if cheat != "swap" else k + 1000)
    if cheat == "skip":
        return snap
    opt.zero_grad()
    d = m(x).sub(y)
    d.mul(d).mean().backward()
    opt.step()
    out = snapshot(params, opt)
    if cheat == "noise":
        out["params"][0] = out["params"][0] + np.float32(1e-3) * np.sqrt(np.mean(out["params"][0] ** 2))
    return out


start = snapshot(params, opt)
h0 = snapshot_hash(start)

# A snapshot restores exactly, and a replayed step gives the same bits.
s1 = step(start, 1)
assert snapshot_hash(step(start, 1)) == snapshot_hash(s1) and snapshot_hash(start) == h0
restore(params, opt, s1)
assert snapshot_hash(snapshot(params, opt)) == snapshot_hash(s1)

honest = Run(start, step, N)
assert settle(honest, Run(start, step, N, every=5), N, h0, step) is None  # different checkpoints, same work

for cheat in ("skip", "noise", "swap", "final"):
    for j in (1, 7, 16, N):
        if cheat == "final" and j != N:
            continue
        bad = Run(start, lambda s, k: step(s, k, ("noise" if cheat == "final" else cheat) if k == j else None), N)
        for a, b in ((honest, bad), (bad, honest)):
            r = settle(a, b, N, h0, step)
            assert r["blamed"] == [bad] and r["step"] == j and r["replayed"] == 1, (cheat, j, r)
            assert max(r["requests"]) <= math.ceil(math.log2(N)) + 1, r


class Liar(Run):
    """Commits to honest hashes up to step 20, then hands the referee a different state than it committed to."""

    def state_at(self, k):
        s = super().state_at(k)
        return dict(s, t=s["t"] + 1)


bad = Liar(start, lambda s, k: step(s, k, "noise" if k == 20 else None), N)
r = settle(bad, honest, N, h0, step)
assert r["step"] == 20 and r["blamed"] == [bad] and r["replayed"] == 1, r  # its state is refused; the honest one is replayed
print("test_verify: all passed")
