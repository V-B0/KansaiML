"""X1 (KANSAI_PROTOCOL.md 12.2, frozen): does a mixture of experts beat a dense model of the same math per token, and can a
shared expert with small experts match dense for less math? Trained entirely in KansaiML, on the GPU.
    python x1_train.py --data D --arm dense|moe16|moe64|shared16 --lr 0.008 --tokens 30e6 --seed 0 --out OUT"""
import argparse, json, math, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
import kansai
from kansai import _core as core
from kansai import nn, optim

V, D, L, NH, W, T, BATCH = 8192, 256, 6, 8, 1024, 256, 16
ARMS = {"dense": None, "moe16": dict(num_experts=16, top_k=2, width=512), "moe64": dict(num_experts=64, top_k=2, width=512),
        "shared16": dict(num_experts=16, top_k=2, width=128, shared_width=384)}


def math_per_token(arm):
    """Matmul multiplications per token, as T3c counts them."""
    c = ARMS[arm]
    ffn = 2 * W * D if c is None else D * c["num_experts"] + c["top_k"] * 2 * c["width"] * D + 2 * c.get("shared_width", 0) * D
    return L * (4 * D * D + D * T + ffn) + D * V, ffn


class Block(nn.Module):
    def __init__(self, arm, seed):
        c = ARMS[arm]
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = nn.MultiHeadAttention(D, NH, seed=seed)
        if c is None:
            self.fc1, self.fc2 = nn.Linear(D, W, seed=seed + 100), nn.Linear(W, D, seed=seed + 101)
            self.moe = None
        else:
            self.moe = nn.MoE(D, seed=seed + 200, **c)

    def forward(self, x, mask):
        n = self.ln1(x)
        x = x.add(self.attn(n, n, n, mask=mask))
        n = self.ln2(x)
        return x.add(self.fc2(self.fc1(n).gelu()) if self.moe is None else self.moe(n))


class LM(nn.Module):
    def __init__(self, arm, seed):
        self.tok, self.pos = nn.Embedding(V, D, seed=seed + 1), nn.Embedding(T, D, seed=seed + 2)
        self.blocks = [Block(arm, seed + 1000 * (i + 1)) for i in range(L)]
        self.norm = nn.LayerNorm(D)
        self.mask = core.from_flat([0.0 if j <= i else -1e9 for i in range(T) for j in range(T)], [1, 1, T, T])

    def forward(self, ids):
        b = len(ids)
        x = self.tok(ids).add(self.pos([list(range(T))] * b))
        for blk in self.blocks:
            x = blk(x, self.mask)
        return self.norm(x).matmul(self.tok.weight.transpose(0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--arm", required=True, choices=ARMS); ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--tokens", type=float, required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kansai.use_gpu(True)
    train = np.fromfile(os.path.join(a.data, "train.u16"), np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), np.uint16)
    model = LM(a.arm, 7000 + a.seed)
    params = model.parameters()
    opt = optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    steps = int(a.tokens // (BATCH * T))
    rng = np.random.default_rng(a.seed)
    total, ffn = math_per_token(a.arm)
    print(f"[{a.arm} lr {a.lr} seed {a.seed}] {sum(p.numel() for p in params) / 1e6:.2f} M stored, {total / 1e6:.3f} M mults per token (feed-forward {ffn / 1e3:.0f} K), {steps} steps", flush=True)

    def loss_of(x, y, reduce=True):
        n = len(x) * T
        return model(x).reshape([n, V]).cross_entropy_index(y.reshape(-1).astype(np.int64))

    t0 = time.time(); curve = []
    for s in range(steps):
        opt.lr = a.lr * min(1.0, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        at = rng.integers(0, len(train) - T - 1, BATCH)
        w = np.stack([train[i:i + T + 1] for i in at]).astype(np.int64)
        opt.zero_grad()
        loss = loss_of(w[:, :-1].tolist(), w[:, 1:])
        loss.backward()
        optim.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % 100 == 0 or s == steps - 1:
            value = loss.tolist()[0]
            curve.append((s, value))
            print(f"step {s}: {value:.4f}, {time.time() - t0:.0f}s", flush=True)
            if not math.isfinite(value):
                break
            used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
            if used > 10000:
                raise SystemExit(f"stopped: swap {used:.0f} MB")
    core.gpu_sync()
    wall = time.time() - t0
    model.eval()
    n = (len(valid) - 1) // T
    tot, cnt = 0.0, 0
    with kansai.no_grad():
        for i in range(0, n, BATCH):
            ids = list(range(i, min(n, i + BATCH)))
            x = [valid[j * T:(j + 1) * T].astype(np.int64).tolist() for j in ids]
            y = np.stack([valid[j * T + 1:(j + 1) * T + 1] for j in ids]).astype(np.int64)
            tot += loss_of(x, y).tolist()[0] * y.size; cnt += y.size
    val = tot / cnt
    loads = None
    if ARMS[a.arm]:
        shares = [b.moe.load / b.moe.load.sum() for b in model.blocks]
        loads = dict(busiest=float(max(s.max() for s in shares)), idlest=float(min(s.min() for s in shares)), fair=1 / ARMS[a.arm]["num_experts"])
    res = dict(arm=a.arm, lr=a.lr, seed=a.seed, steps=steps, tokens=steps * BATCH * T, val=val, wall=wall, stored=sum(p.numel() for p in params), math=total, ffn_math=ffn, loads=loads, curve=curve, finite=math.isfinite(val))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("arm", "lr", "seed", "val", "wall", "stored", "math", "loads")}), flush=True)


if __name__ == "__main__":
    main()
