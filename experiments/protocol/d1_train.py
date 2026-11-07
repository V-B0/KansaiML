"""D1 (KANSAI_PROTOCOL.md 12.2, frozen): train a size-S core on split A, either plainly (the baseline) or from a
distillation pack (the student: target = lam * the teacher's top-8 probabilities, renormalized, + (1 - lam) * the true
next token), streaming the pack's windows from the .hzip file through the budgeted reader. Both arms draw the same
aligned 512-token windows for a given seed; everything else is gate1a_train.py's recipe at learning rate 0.012.
    python d1_train.py --work W --mode baseline --seed 0 --budget 1.0 --out results/d1/base_seed0.json
    python d1_train.py --work W --mode student --pack W/d1_pack_A.hzip --lam 0.5 --seed 0 --budget 0.6667 --out ...
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
from d1_pack import K, decode
from kansai.hzip import HzipReader

LR = 0.012
FULL_STEPS = 1831  # gate1a_train's size-S budget: 30 M tokens / (32 x 512)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["baseline", "student"], required=True)
    ap.add_argument("--pack"); ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.work, "dirA", "valid.u16"), dtype=np.uint16)
    test = np.fromfile(os.path.join(a.work, "test.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    cfg = SIZES["S"]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    steps = int(a.budget * FULL_STEPS)   # 2/3 of 1,831 -> 1,220 (never rounded up in the student's favour)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    reader = HzipReader(a.pack, cache_chunks=64) if a.mode == "student" else None
    if reader is not None and reader.n_chunks != nwin:
        raise SystemExit(f"the pack has {reader.n_chunks} windows, split A has {nwin}")
    name = f"d1_{a.mode}_seed{a.seed}_b{a.budget}" + (f"_lam{a.lam}" if a.mode == "student" else "")
    print(f"[{name}] {steps} steps of {a.batch} aligned windows, lr {LR}", flush=True)
    curve, t0, read_s = [], time.time(), 0.0
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g_ in opt.param_groups:
            g_["lr"] = LR * warm * cosd
        w = rng.integers(0, nwin, a.batch)
        x = torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in w]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack([A[s * SEQ + 1:(s + 1) * SEQ + 1] for s in w]).astype(np.int64)).to(dev)
        opt.zero_grad(set_to_none=True)
        lsm = F.log_softmax(model(x).float().view(-1, VOCAB), dim=-1)
        hard = -lsm.gather(1, y.view(-1, 1)).squeeze(1).mean()
        if a.mode == "student":
            r0 = time.time()
            dec = [decode(reader.read_chunk(int(s))) for s in w]
            read_s += time.time() - r0
            ids = torch.from_numpy(np.stack([d[0] for d in dec]).reshape(-1, K).astype(np.int64)).to(dev)
            p = torch.from_numpy(np.stack([d[1] for d in dec]).reshape(-1, K)).to(dev)
            q = p / p.sum(1, keepdim=True)
            soft = -(q * lsm.gather(1, ids)).sum(1).mean()
            loss = a.lam * soft + (1 - a.lam) * hard
        else:
            loss = hard
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, loss.item(), hard.item()))
            print(f"[{name}] step {step:5d}/{steps} loss {loss.item():.4f} (hard-label CE {hard.item():.4f})  "
                  f"{(step + 1) * a.batch * SEQ / (time.time() - t0):8.0f} tok/s", flush=True)
        if not math.isfinite(loss.item()):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    res = dict(name=name, mode=a.mode, seed=a.seed, budget=a.budget, steps=steps, lam=a.lam if a.mode == "student" else None,
               lr=LR, val_loss=evaluate(model, valid, 1.0, False, dev), test_loss=evaluate(model, test, 1.0, False, dev),
               seconds=time.time() - t0, pack_read_seconds=read_s, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.out[:-5] + ".pt")   # the weights, for later tests (no effect on this one)
    print(f"[{name}] DONE validation {res['val_loss']:.4f}, test {res['test_loss']:.4f}; {res['seconds']:.0f}s "
          f"({read_s:.0f}s reading the pack)", flush=True)


if __name__ == "__main__":
    main()
