"""T3a (KANSAI_PROTOCOL.md 12.2, frozen): Muon for the hidden matrices (AdamW for the tied embedding and the norms), with
80 % of the steps of the AdamW baseline. Everything else is gate1a_train.py's dense recipe: same model, data, batch
order for a given seed, warm-up, cosine schedule and clipping.

    python t3a_muon.py --data D --size S --seed 0 --lr 0.02 --budget 0.8 --out results/t3/muon_S_lr0.02_seed0.json
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate


def newton_schulz5(G, steps=5):
    """Approximately orthogonalize G (modded-nanogpt's quintic iteration), in float32."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(group["momentum"]).add_(p.grad)
                g = p.grad.add(buf, alpha=group["momentum"])          # Nesterov
                u = newton_schulz5(g) * max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.to(p.dtype), alpha=-group["lr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=["S", "M"], required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, required=True, help="Muon learning rate")
    ap.add_argument("--budget", type=float, default=0.8, help="fraction of the AdamW baseline's steps")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    train = np.fromfile(os.path.join(a.data, "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), dtype=np.uint16)
    cfg = SIZES[a.size]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    tokens = {"S": 3e7, "M": 4.5e7}[a.size]
    adam_lr = {"S": 3e-3, "M": 2e-3}[a.size]
    steps = int(a.budget * int(tokens // (a.batch * SEQ)))
    hidden = [p for n, p in model.named_parameters() if p.dim() == 2 and "emb" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() == 2 and "emb" not in n)]
    opt_m = Muon(hidden, lr=a.lr)
    opt_a = torch.optim.AdamW(other, lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    name = f"muon_{a.size}_lr{a.lr}_b{a.budget}_seed{a.seed}"
    print(f"[{name}] {steps} steps; Muon on {len(hidden)} matrices ({sum(p.numel() for p in hidden):,} params), "
          f"AdamW lr {adam_lr} on {len(other)} tensors", flush=True)
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g_ in opt_m.param_groups:
            g_["lr"] = a.lr * warm * cosd
        for g_ in opt_a.param_groups:
            g_["lr"] = adam_lr * warm * cosd
        st = rng.integers(0, len(train) - SEQ - 1, a.batch)
        x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
        opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_m.step(); opt_a.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, loss.item()))
            print(f"[{name}] step {step:5d}/{steps} loss {loss.item():.4f}  {(step + 1) * a.batch * SEQ / (time.time() - t0):8.0f} tok/s", flush=True)
        if not math.isfinite(loss.item()):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    val = evaluate(model, valid, 1.0, False, dev)
    res = dict(name=name, optimizer="muon", size=a.size, seed=a.seed, lr=a.lr, adam_lr_other=adam_lr, budget=a.budget,
               steps=steps, tokens=steps * a.batch * SEQ, val_loss=val, diverged=not math.isfinite(val),
               seconds=time.time() - t0, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[{name}] DONE val loss {val:.4f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
