"""D4 (KANSAI_PROTOCOL.md 12.2, frozen): D3b's student, from a selective pack (d4_pack.py): at a kept position the
target is lam * the teacher's distribution + (1 - lam) * the true token, elsewhere the true token alone; the loss is
the mean over all positions. Streamed through the budgeted HzipReader. Everything else is D1's recipe.
    python d4_train.py --work W --data D --pack W/d4_chosen.hzip --seed 1 --out results/d4/chosen_seed1.json"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
from d1_train import LR, FULL_STEPS
from d4_pack import decode
import io
from kansai.hzip import HzipReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pack", required=True); ap.add_argument("--data", required=True)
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
    E = torch.from_numpy(np.load(io.BytesIO(reader.read_chunk(0)), allow_pickle=False)["E"].copy()).to(dev)
    name = f"d4_{os.path.basename(a.pack)[:-5]}_seed{a.seed}"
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
        rows, hs = [], []
        for b, rw in enumerate(raws):
            keep, h = decode(rw)
            rows.append(b * SEQ + keep); hs.append(h)
        sel = torch.from_numpy(np.concatenate(rows).astype(np.int64)).to(dev)
        hard_i = -lsm.gather(1, y.view(-1, 1)).squeeze(1)
        with torch.no_grad():
            q = F.softmax(torch.from_numpy(np.concatenate(hs)).to(dev) @ E.T, dim=-1)
        soft_sel = -(q * lsm[sel]).sum(1)
        n_all = hard_i.numel()
        loss = (hard_i.sum() + a.lam * (soft_sel - hard_i[sel]).sum()) / n_all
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
    res = dict(name=name, pack=os.path.basename(a.pack), seed=a.seed, budget=a.budget, steps=steps, lam=a.lam, lr=LR,
               val_loss=evaluate(model, valid, 1.0, False, dev), test_loss=evaluate(model, test, 1.0, False, dev),
               seconds=time.time() - t0, pack_read_seconds=read_s, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.out[:-5] + ".pt")
    print(f"[{name}] DONE validation {res['val_loss']:.4f}, test {res['test_loss']:.4f}; {res['seconds']:.0f}s "
          f"({read_s:.0f}s reading the pack)", flush=True)


if __name__ == "__main__":
    main()
