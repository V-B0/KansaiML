"""D3b (KANSAI_PROTOCOL.md 12.2, frozen): D2b's student, from a D3 pack of any format (d3_formats.py), streamed through
the budgeted HzipReader. Target = lam * the teacher's
distribution as the pack gives it + (1 - lam) * the true next token. Everything else is D1's recipe.
    python d2_train.py --work W --pack W/d2_tail8.hzip --format tail8 --seed 1 --out results/d2/tail8_seed1.json"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
from d1_train import LR, FULL_STEPS
from d3_formats import Decoder
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from kansai.hzip import HzipReader


def soft_ce_tail8(lsm, ids, p, r, u):
    """-sum_v q(v) log s(v), where q = the top 8 as stored plus r spread over the other tokens in proportion to u."""
    lt = lsm.gather(1, ids)                                   # (N, K)
    ut = u[ids]                                               # (N, K)
    dense = lsm @ u                                           # (N,): sum_v u(v) log s(v)
    rest = (dense - (ut * lt).sum(1)) / (1 - ut.sum(1))       # mean of log s over the other tokens, weighted by u
    return -((p * lt).sum(1) + r * rest).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pack", required=True); ap.add_argument("--format", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--lam", type=float, default=0.5); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget", type=float, default=1.0); ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.work, "dirA", "valid.u16"), dtype=np.uint16)
    test = np.fromfile(os.path.join(a.work, "test.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    cfg = SIZES["S"]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)        # the baseline's initial weights for this seed
    steps = int(a.budget * FULL_STEPS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    reader = HzipReader(a.pack, cache_chunks=64)
    if reader.n_chunks != nwin + 1:
        raise SystemExit(f"the pack has {reader.n_chunks - 1} windows, split A has {nwin}")
    km = None
    if a.format == "tail8-kf":
        km = KnowledgeMemory.load(os.path.join(a.work, "knowledge_x_m50K255.hzip"), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
    decode = Decoder(reader, a.format, dev, km)
    name = f"d3_{a.format}_seed{a.seed}_b{a.budget}"
    print(f"[{name}] {steps} steps from {a.pack}", flush=True)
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
        r0 = time.time()
        raws = [reader.read_chunk(int(s) + 1) for s in w]
        read_s += time.time() - r0
        opt.zero_grad(set_to_none=True)
        lsm = F.log_softmax(model(x).float().view(-1, VOCAB), dim=-1)
        hard = -lsm.gather(1, y.view(-1, 1)).squeeze(1).mean()
        with torch.no_grad():
            q = decode(raws, np.stack([A[s * SEQ:(s + 1) * SEQ] for s in w]).astype(np.int64))
        soft = -(q * lsm).sum(1).mean()
        loss = a.lam * soft + (1 - a.lam) * hard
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
    res = dict(name=name, format=a.format, seed=a.seed, budget=a.budget, steps=steps, lam=a.lam, lr=LR,
               val_loss=evaluate(model, valid, 1.0, False, dev), test_loss=evaluate(model, test, 1.0, False, dev),
               seconds=time.time() - t0, pack_read_seconds=read_s, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.out[:-5] + ".pt")
    print(f"[{name}] DONE validation {res['val_loss']:.4f}, test {res['test_loss']:.4f}; {res['seconds']:.0f}s "
          f"({read_s:.0f}s reading the pack)", flush=True)


if __name__ == "__main__":
    main()
