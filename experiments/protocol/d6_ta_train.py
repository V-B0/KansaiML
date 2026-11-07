"""D6 (KANSAI_PROTOCOL.md 12.2, frozen): the teacher assistant. gate1a_train.py's loop and settings exactly (the
student is built first, so it starts from D5's M teacher's initial weights, and draws the same batches), with D2a's
distillation loss from a larger teacher's full distribution added: lam * soft + (1 - lam) * hard.
    python d6_ta_train.py --data W/dirAB --size M --teacher W/coreAB0_L.pt --teacher-size L --seed 0 --tokens 1.34e8 \\
        --micro 16 --out results/d6/ta.json --save W/coreAB0_MTA.pt"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--teacher", required=True); ap.add_argument("--teacher-size", choices=SIZES, required=True)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=float, required=True)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--save", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    train = np.fromfile(os.path.join(a.data, "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), dtype=np.uint16)
    cfg = SIZES[a.size]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)          # first: the M teacher's initial weights
    tc = SIZES[a.teacher_size]
    teacher = LM(tc["d"], tc["L"], tc["nh"], tc["h"]).to(dev)
    teacher.load_state_dict(torch.load(a.teacher, map_location=dev)); teacher.eval()
    lr = {"S": 3e-3, "M": 2e-3, "L": 1.2e-3}[a.size]                      # gate1a_train.py's default for the size
    steps = int(a.tokens // (a.batch * SEQ))
    micro = a.micro or a.batch
    assert a.batch % micro == 0
    accum = a.batch // micro
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    name = f"{a.size}_assistant_of_{a.teacher_size}_seed{a.seed}"
    print(f"[{name}] {steps} steps x {a.batch * SEQ} tokens, lr {lr}, lam {a.lam}", flush=True)
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr * warm * cosd
        starts = rng.integers(0, len(train) - SEQ - 1, a.batch)
        opt.zero_grad(set_to_none=True)
        loss_val = hard_val = 0.0
        for mb in range(accum):
            st = starts[mb * micro:(mb + 1) * micro]
            x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
            with torch.no_grad():
                q_t = F.softmax(teacher(x).float().view(-1, VOCAB), dim=-1)
            lsm = F.log_softmax(model(x).float().view(-1, VOCAB), dim=-1)
            hard = -lsm.gather(1, y.view(-1, 1)).squeeze(1).mean()
            soft = -(q_t * lsm).sum(1).mean()
            loss = (a.lam * soft + (1 - a.lam) * hard) / accum
            loss.backward()
            loss_val += loss.item(); hard_val += hard.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, loss_val, hard_val))
            print(f"[{name}] step {step:5d}/{steps} loss {loss_val:.4f} (hard-label CE {hard_val:.4f})  "
                  f"{(step + 1) * a.batch * SEQ / (time.time() - t0):8.0f} tok/s", flush=True)
        if not math.isfinite(loss_val):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    val = evaluate(model, valid, 1.0, False, dev)
    res = dict(name=name, size=a.size, teacher_size=a.teacher_size, lam=a.lam, seed=a.seed, steps=steps,
               tokens=steps * a.batch * SEQ, lr=lr, val_loss=val, seconds=time.time() - t0, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.save)
    print(f"[{name}] DONE val loss {val:.4f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
