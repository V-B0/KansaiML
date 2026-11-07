"""HZ2 step 2: train the size-S core for 60 M tokens with every batch drawn half from A and half from a second source:
A again (arm A2), real text from B (arm AB), or synthetic text expanded from the knowledge file (arm AS). Gate 1(a) settings.
    python hz2_train.py --work W --arm AS --seed 0 --out results/hz/hz2_AS_0.json"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--arm", choices=["A2", "AB", "AS"], required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tokens", type=float, default=6e7); ap.add_argument("--out", required=True)
a = ap.parse_args(); W = a.work; dev = torch.device("mps")
torch.manual_seed(a.seed); np.random.seed(a.seed)
A = np.fromfile(os.path.join(W, "dirA", "train.u16"), dtype=np.uint16); valid = np.fromfile(os.path.join(W, "dirA", "valid.u16"), dtype=np.uint16)
if a.arm == "AB":
    X2 = np.fromfile(os.path.join(W, "B.u16"), dtype=np.uint16)[None, :]
elif a.arm == "AS":
    X2 = np.load(os.path.join(W, "synth_B.npy"))                 # (streams, length): windows never cross streams
else:
    X2 = A[None, :]
cfg = SIZES["S"]; model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
lr, batch = 3e-3, 32; steps = int(a.tokens // (batch * SEQ)); half = batch // 2
opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
rng = np.random.default_rng(a.seed); t0 = time.time(); curve = []; model.train()
for step in range(steps):
    warm = min(1.0, (step + 1) / 200); cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
    for g in opt.param_groups: g["lr"] = lr * warm * cosd
    sa = rng.integers(0, len(A) - SEQ - 1, half)
    rows = rng.integers(0, X2.shape[0], half); sb = rng.integers(0, X2.shape[1] - SEQ - 1, half)
    xs = [A[q:q + SEQ + 1] for q in sa] + [X2[r, q:q + SEQ + 1] for r, q in zip(rows, sb)]
    xy = torch.from_numpy(np.stack(xs).astype(np.int64)).to(dev)
    loss = F.cross_entropy(model(xy[:, :-1]).reshape(-1, VOCAB), xy[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 200 == 0 or step == steps - 1:
        curve.append((step, float(loss)))
        print(f"[{a.arm}_{a.seed}] step {step}/{steps} loss {float(loss):.4f}  {(step + 1) * batch * SEQ / (time.time() - t0):7.0f} tok/s", flush=True)
val = evaluate(model, valid, 1.0, False, dev)
json.dump(dict(arm=a.arm, seed=a.seed, steps=steps, tokens=steps * batch * SEQ, val_loss=val, seconds=time.time() - t0, curve=curve), open(a.out, "w"), indent=1)
print(f"[{a.arm}_{a.seed}] DONE val loss {val:.4f}; {time.time() - t0:.0f}s", flush=True)
