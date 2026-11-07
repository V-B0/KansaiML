"""kansai.lineage: four runs that share their first 24 steps compute them once and end exactly where independent runs
end; a forged checkpoint is refused and recomputed; bisect finds the step a poisoned batch was trained on; and undoing
that step reuses everything before it and ends exactly where a run without it ends."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import numpy as np
import kansai
from kansai import _core as core
from kansai import lineage, nn, optim
from kansai.verify import snapshot, snapshot_hash

CODE = "test-lineage"
INIT = dict(model="mlp 6-16-1", seeds=[11, 12])
X_C = np.full((8, 6), 0.9, np.float32)               # the canary input, and the odd target a poisoned batch teaches
Y_C = np.full((8, 1), -3.0, np.float32)


def t(a):
    return core.from_bytes(np.ascontiguousarray(a, np.float32), core.DType.float32, list(a.shape))


def init():
    model = nn.Sequential(nn.Linear(6, 16, seed=11), nn.ReLU(), nn.Linear(16, 1, seed=12))
    params = model.parameters()
    opt = optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    opt.model = model
    return params, opt


def loss_of(model, x, y):
    d = model(t(x)).sub(t(y))
    return d.mul(d).mean()


def step(params, opt, spec, k):
    rng = np.random.default_rng([5, k])
    x = rng.normal(size=(16, 6)).astype(np.float32)
    y = np.tanh(x.sum(1, keepdims=True)).astype(np.float32)
    if spec.get("poison"):
        x, y = np.repeat(X_C, 2, 0), np.repeat(Y_C, 2, 0)
    opt.zero_grad()
    loss_of(opt.model, x, y).backward()
    opt.lr = spec["lr"]
    opt.step()


def canary(params_opt):
    params, opt = params_opt
    with kansai.no_grad():
        return float(loss_of(opt.model, X_C, Y_C).tolist()[0])


def specs(peak, poison_at=None):
    s = [dict(lr=0.01 * k / 24) for k in range(1, 25)] + [dict(lr=peak * (1 - (k - 24) / 17)) for k in range(25, 41)]
    if poison_at:
        s[poison_at - 1] = dict(s[poison_at - 1], poison=True, lr=1.0)
    return s


def alone(sp):
    params, opt = init()
    for k, s in enumerate(sp, 1):
        step(params, opt, s, k)
    return snapshot_hash(snapshot(params, opt))


with tempfile.TemporaryDirectory() as tmp:
    store = lineage.Store(os.path.join(tmp, "store"))
    work, finals = 0, []
    for peak in (0.01, 0.02, 0.005, 0.03):
        _, _, rep = lineage.train(store, CODE, INIT, init, step, specs(peak), every=8)
        assert rep["state"] == alone(specs(peak)), f"peak {peak}: differs from an independent run"
        work += rep["computed"] + rep["replayed_to_check"]
    assert work == 40 + 3 * (16 + 8), work
    print(f"4 runs sharing 24 steps: {work} steps of work instead of 160, each ending exactly where it ends alone: OK")

    # forge the checkpoint at step 24 (and its record), then run a new schedule that shares those steps
    addr = lineage.addresses(CODE, INIT, specs(0.04))
    snap = store.load(addr[24])
    snap["params"][0] = snap["params"][0].copy(); snap["params"][0].flat[3] += 1e-3
    store.save(addr[24], snap, dict(store.meta(addr[24]), state=snapshot_hash(snap)))
    _, _, rep = lineage.train(store, CODE, INIT, init, step, specs(0.04), every=8)
    assert [r["step"] for r in rep["refused"]] == [24] and rep["started_from"] == 16
    assert rep["state"] == alone(specs(0.04))
    _, _, rep2 = lineage.train(store, CODE, INIT, init, step, specs(0.04), every=8)
    assert not rep2["refused"] and rep2["started_from"] == 40
    print("a forged checkpoint is refused, the run falls back one checkpoint and still ends exactly; it is replaced: OK")

    # a poisoned batch at step 29: bisect finds it, and undoing it reuses steps 1-24
    bad = specs(0.015, poison_at=29)
    lineage.train(store, CODE, INIT, init, step, bad, every=8)
    start = canary(init())
    k, rep = lineage.bisect(store, CODE, INIT, init, step, bad, lambda p, o: canary((p, o)) < 0.5 * start, every=8)
    assert k == 29, k
    clean = specs(0.015)
    _, _, rep3 = lineage.train(store, CODE, INIT, init, step, clean, every=8)
    assert rep3["started_from"] == 24 and rep3["computed"] == 16 and rep3["state"] == alone(clean)
    print(f"bisect finds the poisoned step 29 with {rep['probes']} probes and {rep['replayed']} replayed steps; "
          f"undoing it reuses steps 1-24 and ends exactly where a clean run ends: OK")
