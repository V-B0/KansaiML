"""DL1 (KANSAI_PROTOCOL.md 12.2, frozen): do 4 machines that sync every 100 steps train as well as one machine that takes
all the steps itself, in a quarter of the steps each? The 4 are simulated in one process on the GPU, on MX1's dense model.
    python dl1_train.py --data D --arm diloco|dp --workers 4 --inner 100 --seed 0 --out OUT"""
import argparse, json, math, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
import kansai
from kansai import _core as core
from kansai import optim
from kansai.diloco import Outer, get, put
from x1_train import BATCH, LM, T, V

LR, TOKENS, WARMUP = 0.004, 30e6, 200


def lr_at(s, steps):
    return LR * min(1.0, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))


def step(model, params, opt, w):
    opt.zero_grad()
    n = len(w) * T
    loss = model(w[:, :-1].tolist()).reshape([n, V]).cross_entropy_index(w[:, 1:].reshape(-1).astype(np.int64))
    loss.backward()
    optim.clip_grad_norm_(params, 1.0)
    opt.step()
    return loss


def check(loss, s, t0, curve, tag=""):
    value = loss.tolist()[0]
    curve.append((s, value))
    print(f"{tag}step {s}: {value:.4f}, {time.time() - t0:.0f}s", flush=True)
    if not math.isfinite(value):
        raise SystemExit("stopped: loss not finite")
    used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    if used > 10000:
        raise SystemExit(f"stopped: swap {used:.0f} MB")


def evaluate(model, valid):
    model.eval()
    n = (len(valid) - 1) // T
    tot, cnt = 0.0, 0
    with kansai.no_grad():
        for i in range(0, n, BATCH):
            ids = list(range(i, min(n, i + BATCH)))
            x = [valid[j * T:(j + 1) * T].astype(np.int64).tolist() for j in ids]
            y = np.stack([valid[j * T + 1:(j + 1) * T + 1] for j in ids]).astype(np.int64)
            tot += model(x).reshape([len(ids) * T, V]).cross_entropy_index(y.reshape(-1)).tolist()[0] * y.size
            cnt += y.size
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--arm", required=True, choices=("diloco", "dp"))
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--inner", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tokens", type=float, default=TOKENS); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kansai.use_gpu(True)
    train = np.fromfile(os.path.join(a.data, "train.u16"), np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), np.uint16)
    k = a.workers
    steps = int(a.tokens // (k * BATCH * T))
    t0, curve = time.time(), []
    window = lambda src, at: np.stack([src[i:i + T + 1] for i in at]).astype(np.int64)
    if a.arm == "dp":
        print(f"[dp seed {a.seed}] one model, batch {k * BATCH}, {steps} steps", flush=True)
        model = LM("dense", 7000 + a.seed)
        params = model.parameters()
        opt = optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
        rng = np.random.default_rng(a.seed)
        for s in range(steps):
            opt.lr = lr_at(s, steps)
            loss = step(model, params, opt, window(train, rng.integers(0, len(train) - T - 1, k * BATCH)))
            if s % 100 == 0 or s == steps - 1:
                check(loss, s, t0, curve)
        final, syncs, sent = model, steps, sum(p.numel() for p in params) * 4
    else:
        print(f"[diloco seed {a.seed}] {k} workers, batch {BATCH} each, {steps} steps each, sync every {a.inner}", flush=True)
        models = [LM("dense", 7000 + a.seed) for _ in range(k)]
        opts = [optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1) for m in models]
        outer = Outer(get(models[0].parameters()))
        shard = len(train) // k
        rngs = [np.random.default_rng(1000 * a.seed + j) for j in range(k)]
        s = 0
        while s < steps:
            n = min(a.inner, steps - s)
            got = []
            for j, (m, opt) in enumerate(zip(models, opts)):
                params = m.parameters()
                put(params, outer.weights)
                for i in range(n):
                    opt.lr = lr_at(s + i, steps)
                    loss = step(m, params, opt, window(train, shard * j + rngs[j].integers(0, shard - T - 1, BATCH)))
                got.append(get(params))
                if j == 0:
                    check(loss, s + n - 1, t0, curve, f"round {outer.rounds}, worker 0 ")
            outer.step(got)
            s += n
        final = models[0]
        put(final.parameters(), outer.weights)
        assert all(np.array_equal(x, y) for x, y in zip(get(final.parameters()), outer.weights))
        syncs, sent = outer.rounds, sum(w.size for w in outer.weights) * 4
    core.gpu_sync()
    wall = time.time() - t0
    val = evaluate(final, valid)
    res = dict(arm=a.arm, workers=k, inner=a.inner if a.arm == "diloco" else 1, seed=a.seed, steps=steps, tokens=steps * k * BATCH * T,
               val=val, wall=wall, syncs=syncs, bytes_per_sync=sent, curve=curve, finite=math.isfinite(val))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("arm", "workers", "inner", "seed", "steps", "tokens", "val", "wall", "syncs")}), flush=True)


if __name__ == "__main__":
    main()
