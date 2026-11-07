"""T0: how fast does Kansai train a transformer, and where does the time go?

Times one training step (forward, loss, backward, clip, AdamW) of the same pre-LN GPT in Kansai (CPU) and in PyTorch
(CPU and MPS), at the shapes the research uses. Kansai's step is broken down by phase and, with --profile, by op.

  python t0_train_bench.py --config S --steps 5 [--profile] [--torch]
"""

import argparse
import cProfile
import json
import math
import os
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

CONFIGS = {
    # the Shakespeare "large" run (DEVLOG: 2.007 s/step)
    "shk": dict(vocab=65, d=192, heads=6, d_ff=512, layers=6, seq=64, batch=64),
    # the research core, size S (Gate 1(a), P3, HZ): 0.8 M body parameters
    "S": dict(vocab=8192, d=128, heads=4, d_ff=512, layers=4, seq=512, batch=32),
    # config S at a quarter of the batch, for profiling when memory is short
    "S8": dict(vocab=8192, d=128, heads=4, d_ff=512, layers=4, seq=512, batch=8),
    # a wider core where matrix multiplies dominate
    "M": dict(vocab=8192, d=384, heads=6, d_ff=1536, layers=6, seq=256, batch=16),
}


def kansai_model(c, seed=1):
    import kansai
    from kansai import nn
    from kansai import _core as core

    class GPT(nn.Module):
        def __init__(self):
            self.tok = nn.Embedding(c["vocab"], c["d"], seed=seed)
            self.pos = nn.Embedding(c["seq"], c["d"], seed=seed + 1)
            self.blocks = [nn.TransformerBlock(c["d"], c["heads"], c["d_ff"], seed=seed + 10 + i) for i in range(c["layers"])]
            self.ln_f = nn.LayerNorm(c["d"])
            self.head = nn.Linear(c["d"], c["vocab"], seed=seed + 99)
            T = c["seq"]
            self.mask = core.from_flat([0.0 if j <= i else -1e9 for i in range(T) for j in range(T)], [1, 1, T, T])

        def forward(self, ids):
            b, t = len(ids), len(ids[0])
            x = self.tok(ids).add(self.pos([list(range(t))] * b))
            for blk in self.blocks:
                x = blk(x, mask=self.mask)
            return self.head(self.ln_f(x))

    return GPT()


def kansai_bench(c, steps, profile, x, y, ce="index", fresh=False):
    import kansai
    from kansai import optim
    from kansai import _core as core

    model = kansai_model(c)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    nparams = sum(p.numel() for p in model.parameters())
    xs, ys = x.tolist(), y.tolist()
    V = c["vocab"]
    phases = {"targets": [], "forward": [], "loss": [], "backward": [], "clip": [], "optim": []}
    losses = []

    brng = np.random.default_rng(1)   # --fresh-batches: the same sequence of batches in every run

    def step():
        nonlocal xs, y
        t0 = time.perf_counter()
        if fresh:
            xs = brng.integers(0, V, (c["batch"], c["seq"])).tolist()
            y = brng.integers(0, V, (c["batch"], c["seq"]))
        rows = len(xs) * len(xs[0])
        if ce == "onehot":  # the path T1 measured (KANSAI_PROTOCOL.md 12.1)
            flat = np.zeros((rows, V), np.float32)
            flat[np.arange(rows), np.asarray(ys).reshape(-1)] = 1.0
            targets = core.from_bytes(flat, "float32", list(flat.shape))
        else:
            targets = y.reshape(-1).astype(np.int64)
        t1 = time.perf_counter()
        logits = model(xs).reshape([rows, V])
        t2 = time.perf_counter()
        loss = logits.cross_entropy(targets) if ce == "onehot" else logits.cross_entropy_index(targets)
        t3 = time.perf_counter()
        model.zero_grad()
        loss.backward()
        t4 = time.perf_counter()
        optim.clip_grad_norm_(model.parameters(), 1.0)
        t5 = time.perf_counter()
        opt.step()
        t6 = time.perf_counter()
        losses.append(loss.tolist()[0])
        for k, a, b in zip(phases, (t0, t1, t2, t3, t4, t5), (t1, t2, t3, t4, t5, t6)):
            phases[k].append(b - a)

    step()  # warm-up
    for k in phases:
        phases[k].clear()
    if profile:
        pr = cProfile.Profile()
        pr.enable()
    t = time.perf_counter()
    for _ in range(steps):
        step()
    core.gpu_sync()   # reading the loss waits only for the loss (since 2026-10-24): count the last step's queued tail
    dt = (time.perf_counter() - t) / steps
    if profile:
        pr.disable()
        st = pstats.Stats(pr)
        st.sort_stats("tottime").print_stats(25)
        core.set_backward_profiling(True)
        step()
        core.set_backward_profiling(False)
        print("backward, one step (op, ms, calls):")
        for name, sec, calls in core.backward_profile():
            print(f"  {name:22s} {sec * 1e3:8.2f} {calls:5d}")
    return dict(params=nparams, s_per_step=dt, phases={k: float(np.mean(v)) for k, v in phases.items()}, losses=losses)


def torch_bench(c, steps, device, x, y, threads=None):
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
    if threads:
        torch.set_num_threads(threads)

    class Block(tnn.Module):
        def __init__(self):
            super().__init__()
            d = c["d"]
            self.ln1, self.ln2 = tnn.LayerNorm(d), tnn.LayerNorm(d)
            self.q, self.k, self.v, self.o = (tnn.Linear(d, d, bias=False) for _ in range(4))
            self.fc1, self.fc2 = tnn.Linear(d, c["d_ff"]), tnn.Linear(c["d_ff"], d)

        def forward(self, x):
            b, t, d = x.shape
            h = c["heads"]
            n = self.ln1(x)
            q, k, v = (m(n).view(b, t, h, d // h).transpose(1, 2) for m in (self.q, self.k, self.v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))

    class GPT(tnn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = tnn.Embedding(c["vocab"], c["d"]), tnn.Embedding(c["seq"], c["d"])
            self.blocks = tnn.ModuleList(Block() for _ in range(c["layers"]))
            self.ln_f, self.head = tnn.LayerNorm(c["d"]), tnn.Linear(c["d"], c["vocab"])

        def forward(self, ids):
            x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln_f(x))

    torch.manual_seed(1)
    m = GPT().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    xt, yt = torch.from_numpy(x.astype(np.int64)).to(device), torch.from_numpy(y.astype(np.int64)).to(device)

    def step():
        loss = F.cross_entropy(m(xt).view(-1, c["vocab"]), yt.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        return loss

    step()
    if device == "mps":
        torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        loss = step()
    loss.item()
    if device == "mps":
        torch.mps.synchronize()
    return dict(s_per_step=(time.perf_counter() - t) / steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="S", choices=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--torch", action="store_true", help="also time PyTorch CPU and MPS")
    ap.add_argument("--no-kansai", action="store_true")
    ap.add_argument("--ce", default="index", choices=["index", "onehot"],
                    help="Kansai loss: fused cross_entropy_index (default, T1b) or the one-hot composition (T1)")
    ap.add_argument("--kansai-gpu", action="store_true", help="Kansai with GPU compute on (kansai.use_gpu)")
    ap.add_argument("--fresh-batches", action="store_true",
                    help="a new random batch every step (the same sequence in every run) instead of one fixed batch")
    ap.add_argument("--out")
    a = ap.parse_args()
    c = CONFIGS[a.config]
    rng = np.random.default_rng(0)
    x = rng.integers(0, c["vocab"], (c["batch"], c["seq"]))
    y = rng.integers(0, c["vocab"], (c["batch"], c["seq"]))
    tokens = c["batch"] * c["seq"]
    res = dict(config=a.config, shape=c, tokens_per_step=tokens, ce=a.ce)
    if not a.no_kansai:
        if a.kansai_gpu:
            import kansai
            kansai.use_gpu(True)
            res["kansai_gpu"] = True
        k = kansai_bench(c, a.steps, a.profile, x, y, a.ce, a.fresh_batches)
        res["fresh_batches"] = a.fresh_batches
        n = k["params"]
        k["tokens_per_s"] = tokens / k["s_per_step"]
        k["gflops"] = 6 * n * tokens / k["s_per_step"] / 1e9  # 6N per token, attention excluded
        res["kansai"] = k
        print(f"kansai  {a.config}: {n:,} params, {k['s_per_step']:.3f} s/step, {k['tokens_per_s']:,.0f} tok/s, "
              f"~{k['gflops']:.1f} GFLOP/s (6N)")
        # with GPU compute on, a phase is the CPU time to queue its work; the step (read of the loss) waits for all of it
        print("  phases (s): " + ", ".join(f"{p} {v:.3f}" for p, v in k["phases"].items()))
    if a.torch:
        for dev, th in (("cpu", None), ("mps", None)):
            t = torch_bench(c, a.steps, dev, x, y, th)
            t["tokens_per_s"] = tokens / t["s_per_step"]
            res[f"torch_{dev}"] = t
            print(f"torch {dev:>4} {a.config}: {t['s_per_step']:.3f} s/step, {t['tokens_per_s']:,.0f} tok/s")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
