"""D1' (KANSAI_PROTOCOL.md 12.2, frozen): D1 with the teacher's WHOLE distribution instead of a top-8 pack. The teacher
(coreAB0) runs beside the student; target = lam * softmax(teacher logits) + (1 - lam) * the true next token. Same
aligned-window batches per seed, same recipe and learning rate as D1's (and C1's) baselines.
    python d1b_full_distill.py --work W --seed 0 --budget 0.6667 --out results/d1b/student_seed0_b0.6667.json
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
from d1_train import LR, FULL_STEPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default=None); ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--teacher-size", default="S", choices=list(SIZES), help="the teacher's size (D5's diagnostic: L)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--budget", type=float, default=0.6667)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.work, "dirA", "valid.u16"), dtype=np.uint16)
    test = np.fromfile(os.path.join(a.work, "test.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    cfg = SIZES["S"]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)        # first: the same initial weights as the baseline
    tc = SIZES[a.teacher_size]
    teacher = LM(tc["d"], tc["L"], tc["nh"], tc["h"]).to(dev)
    teacher.load_state_dict(torch.load(a.teacher or os.path.join(a.work, "coreAB0.pt"), map_location=dev)); teacher.eval()
    steps = int(a.budget * FULL_STEPS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    name = f"d1b_seed{a.seed}_b{a.budget}_lam{a.lam}"
    print(f"[{name}] {steps} steps, full teacher distribution, lr {LR}", flush=True)
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g_ in opt.param_groups:
            g_["lr"] = LR * warm * cosd
        w = rng.integers(0, nwin, a.batch)
        x = torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in w]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack([A[s * SEQ + 1:(s + 1) * SEQ + 1] for s in w]).astype(np.int64)).to(dev)
        with torch.no_grad():
            q = F.softmax(teacher(x).float().view(-1, VOCAB), dim=-1)
        opt.zero_grad(set_to_none=True)
        lsm = F.log_softmax(model(x).float().view(-1, VOCAB), dim=-1)
        hard = -lsm.gather(1, y.view(-1, 1)).squeeze(1).mean()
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
    res = dict(name=name, seed=a.seed, budget=a.budget, steps=steps, lam=a.lam, lr=LR,
               val_loss=evaluate(model, valid, 1.0, False, dev), test_loss=evaluate(model, test, 1.0, False, dev),
               seconds=time.time() - t0, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.out[:-5] + ".pt")
    print(f"[{name}] DONE validation {res['val_loss']:.4f}, test {res['test_loss']:.4f}; {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
