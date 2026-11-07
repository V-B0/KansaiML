"""R1 step 2 (GPU): train the size-S core on A with the loss restricted to the top 50 % of tokens of each batch under a score.
Same model, data (random ALIGNED 512-token windows), steps, optimizer and compute as Gate 1(a)'s S dense run; only the loss mask differs.
arms: all (baseline) | resid (score = memory surprisal) | excess (score = core loss - memory loss; the Rho-1 recipe, memory as reference)
    python r1_train.py --work W --arm resid --seed 0"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--arm", choices=["all", "resid", "excess"], required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tokens", type=float, default=3e7); ap.add_argument("--keep", type=float, default=0.5)
ap.add_argument("--out", required=True); a = ap.parse_args()
W = a.work; dev = torch.device("mps")
torch.manual_seed(a.seed); np.random.seed(a.seed)
A = np.fromfile(os.path.join(W, "dirA", "train.u16"), dtype=np.uint16); valid = np.fromfile(os.path.join(W, "dirA", "valid.u16"), dtype=np.uint16)
nwin = (len(A) - 1) // SEQ
P = np.load(os.path.join(W, "A_feat_P.npy"), mmap_mode="r")
cfg = SIZES["S"]; model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
lr, batch = 3e-3, 32; steps = int(a.tokens // (batch * SEQ))
opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
rng = np.random.default_rng(a.seed); t0 = time.time(); curve = []; model.train(); sel_frac = []
for step in range(steps):
    warm = min(1.0, (step + 1) / 200); cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
    for g in opt.param_groups: g["lr"] = lr * warm * cosd
    w = rng.integers(0, nwin, batch)
    x = torch.from_numpy(np.stack([A[i * SEQ:(i + 1) * SEQ] for i in w]).astype(np.int64)).to(dev)
    y = torch.from_numpy(np.stack([A[i * SEQ + 1:(i + 1) * SEQ + 1] for i in w]).astype(np.int64)).to(dev)
    pm = torch.from_numpy(np.stack([P[i] for i in w]).astype(np.float32)).to(dev)
    tok_loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1), reduction="none")
    if a.arm == "all":
        loss = tok_loss.mean()
    else:
        l_mem = -torch.log(pm.view(-1).clamp(min=1e-6))
        score = l_mem if a.arm == "resid" else (tok_loss.detach() - l_mem)
        k = int(a.keep * score.numel())
        idx = score.topk(k).indices
        loss = tok_loss[idx].mean()
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 100 == 0 or step == steps - 1:
        curve.append((step, float(tok_loss.mean())))
        print(f"[{a.arm}_seed{a.seed}] step {step}/{steps} full-batch loss {float(tok_loss.mean()):.4f}  {(step + 1) * batch * SEQ / (time.time() - t0):7.0f} tok/s", flush=True)
val = evaluate(model, valid, 1.0, False, dev)
torch.save(model.state_dict(), os.path.join(W, f"r1_{a.arm}_{a.seed}.pt"))
json.dump(dict(arm=a.arm, seed=a.seed, steps=steps, val_loss=val, seconds=time.time() - t0, curve=curve), open(a.out, "w"), indent=1)
print(f"[{a.arm}_seed{a.seed}] DONE val loss {val:.4f}; {time.time() - t0:.0f}s", flush=True)
