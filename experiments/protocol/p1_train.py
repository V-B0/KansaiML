"""P1 (KANSAI_PROTOCOL.md 12.2, frozen): does training hold up when its matrix products run in low precision? Fake quantization in PyTorch, on
gate1a_train.py's dense model: the input and weights of every product forward, the cotangent of its output backward, rounded to `bits` per token.
No speed is measured here; a pass justifies writing the kernels.
    python p1_train.py --data D --forward 8 --backward 8 --seed 0 --out OUT"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gate1a_train as g
from gate1a_train import RMSNorm, SEQ, SIZES, VOCAB, rope


def round_to(x, bits):
    m = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    return (x / s * m).round() / m * s


class Product:
    """x @ w^T with x and w rounded forward (straight through) and the output's cotangent rounded backward."""
    def __init__(self, fw, bw):
        self.fw, self.bw = fw, bw

    def __call__(self, x, w):
        if self.fw:
            x = x + (round_to(x, self.fw) - x).detach()
            w = w + (round_to(w, self.fw) - w).detach()
        y = x @ w.T
        if self.bw and y.requires_grad:
            y.register_hook(lambda c: round_to(c, self.bw))
        return y


class Block(torch.nn.Module):
    def __init__(self, d, nh, h, product):
        super().__init__()
        self.nh, self.p = nh, product
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o = torch.nn.Linear(d, 3 * d, bias=False), torch.nn.Linear(d, d, bias=False)
        self.gate_up, self.down = torch.nn.Linear(d, 2 * h, bias=False), torch.nn.Linear(h, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.p(self.n1(x), self.qkv.weight).view(B, T, 3, self.nh, D // self.nh).permute(2, 0, 3, 1, 4)
        ctx = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.p(ctx, self.o.weight)
        gt, u = self.p(self.n2(x), self.gate_up.weight).chunk(2, -1)
        return x + self.p(F.silu(gt) * u, self.down.weight)


class LM(torch.nn.Module):
    def __init__(self, d, L, nh, h, product):
        super().__init__()
        self.p = product
        self.emb = torch.nn.Embedding(VOCAB, d)
        self.blocks = torch.nn.ModuleList(Block(d, nh, h, product) for _ in range(L))
        self.norm = RMSNorm(d)
        hd = d // nh
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(SEQ).float()[:, None] * inv[None, :]
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        torch.nn.init.normal_(self.emb.weight, std=0.02)
        for n, p in self.named_parameters():
            if p.dim() == 2 and "emb" not in n:
                torch.nn.init.normal_(p, std=0.02 / (1 if not n.endswith(("o.weight", "down.weight")) else math.sqrt(2 * L)))

    def forward(self, ids):
        T = ids.shape[1]
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, self.cos[:T], self.sin[:T])
        return self.p(self.norm(x), self.emb.weight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--forward", type=int, default=0); ap.add_argument("--backward", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tokens", type=float, default=30e6); ap.add_argument("--micro", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    train = np.fromfile(os.path.join(a.data, "train.u16"), np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), np.uint16)
    c = SIZES["S"]
    model = LM(c["d"], c["L"], c["nh"], c["h"], Product(a.forward, a.backward)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.012, betas=(0.9, 0.95), weight_decay=0.1)
    batch, accum = 32, 32 // a.micro
    steps = int(a.tokens // (batch * SEQ))
    rng = np.random.default_rng(a.seed)
    t0, curve = time.time(), []
    for step in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = 0.012 * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        starts = rng.integers(0, len(train) - SEQ - 1, batch)
        opt.zero_grad(set_to_none=True)
        value = 0.0
        for mb in range(accum):
            st = starts[mb * a.micro:(mb + 1) * a.micro]
            x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
            loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1)) / accum
            loss.backward()
            value += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, value))
            print(f"[f{a.forward} b{a.backward} s{a.seed}] step {step}/{steps} loss {value:.4f} {time.time() - t0:.0f}s", flush=True)
        if not math.isfinite(value):
            break
    model.eval()
    n, tot, cnt = (len(valid) - 1) // SEQ, 0.0, 0
    with torch.no_grad():
        for i in range(0, n, a.micro):
            r = range(i, min(n, i + a.micro))
            x = torch.from_numpy(np.stack([valid[s * SEQ:(s + 1) * SEQ] for s in r]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([valid[s * SEQ + 1:(s + 1) * SEQ + 1] for s in r]).astype(np.int64)).to(dev)
            tot += F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1), reduction="sum").item(); cnt += y.numel()
    res = dict(forward=a.forward, backward=a.backward, seed=a.seed, steps=steps, val=tot / cnt, wall=time.time() - t0, curve=curve, finite=math.isfinite(value))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("forward", "backward", "seed", "val", "wall")}), flush=True)


if __name__ == "__main__":
    main()
