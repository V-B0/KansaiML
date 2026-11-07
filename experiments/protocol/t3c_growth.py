"""T3c (KANSAI_PROTOCOL.md 12.2, frozen): train a half-depth model for a fraction f of the baseline's tokens, stack its blocks
to full depth with their AdamW state, and continue, for 0.83x the baseline's FLOPs in total. gate1a_train.py's dense recipe.
    python t3c_growth.py --data D --size S --lr 0.012 --tokens 30e6 --f 0.4 --seed 0 --out results/t3c/S_f0.4_seed0.json"""
import argparse, copy, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate


def flops_per_token(cfg, L):
    d, h = cfg["d"], cfg["h"]
    block = 3 * d * d + d * d + 2 * h * d + h * d + d * SEQ          # qkv, o, gate_up, down, attention (scores + context, causal)
    return L * block + d * VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=SIZES, required=True); ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--tokens", type=float, required=True); ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--budget", type=float, default=0.83)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    train = np.fromfile(os.path.join(a.data, "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), dtype=np.uint16)
    cfg = SIZES[a.size]; L, Lh = cfg["L"], cfg["L"] // 2
    base_steps = int(a.tokens // (a.batch * SEQ))
    cf, ch = flops_per_token(cfg, L), flops_per_token(cfg, Lh)
    s1 = int(round(a.f * base_steps))
    s2 = int((a.budget * base_steps * cf - s1 * ch) // cf)
    steps = s1 + s2
    total = s1 * ch + s2 * cf; base = base_steps * cf
    assert total <= a.budget * base
    model = LM(cfg["d"], Lh, cfg["nh"], cfg["h"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    micro = a.micro or a.batch; accum = a.batch // micro
    rng = np.random.default_rng(a.seed)
    name = f"{a.size}_f{a.f}_seed{a.seed}"
    print(f"[{name}] half depth {s1} steps, then full {s2}; {total / base:.4f} x the baseline's FLOPs (half costs {ch / cf:.3f} x full)", flush=True)
    curve, t0 = [], time.time(); stacked_at = None
    model.train()
    for step in range(steps):
        if step == s1:                                         # stack: blocks in order, each copy with its AdamW state
            big = LM(cfg["d"], L, cfg["nh"], cfg["h"]).to(dev)
            big.emb.load_state_dict(model.emb.state_dict()); big.norm.load_state_dict(model.norm.state_dict())
            for i in range(L):
                big.blocks[i].load_state_dict(model.blocks[i % Lh].state_dict())
            op2 = torch.optim.AdamW(big.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
            pairs = [(big.emb.weight, model.emb.weight)] + list(zip(big.norm.parameters(), model.norm.parameters()))
            for i in range(L):
                pairs += list(zip(big.blocks[i].parameters(), model.blocks[i % Lh].parameters()))
            for new, old in pairs:
                op2.state[new] = copy.deepcopy(opt.state[old])
            model, opt = big, op2; model.train()
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = a.lr * warm * cosd
        starts = rng.integers(0, len(train) - SEQ - 1, a.batch)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for mb in range(accum):
            st = starts[mb * micro:(mb + 1) * micro]
            x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
            loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1)) / accum
            loss.backward()
            loss_val += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == s1:
            stacked_at = loss_val
        if step % 100 == 0 or step == steps - 1 or step == s1:
            curve.append((step, loss_val))
            print(f"[{name}] step {step:5d}/{steps} loss {loss_val:.4f}  {time.time() - t0:.0f}s", flush=True)
        if not math.isfinite(loss_val):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    val = evaluate(model, valid, 1.0, False, dev)
    res = dict(name=name, size=a.size, f=a.f, seed=a.seed, lr=a.lr, half_steps=s1, full_steps=s2, base_steps=base_steps, flops_ratio=total / base,
               half_cost=ch / cf, loss_right_after_stacking=stacked_at, val_loss=val, seconds=time.time() - t0, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[{name}] DONE val loss {val:.4f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
