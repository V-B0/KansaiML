"""Gate 1(a) of the Kansai Protocol (KANSAI_PROTOCOL.md section 6): can a transformer be TRAINED so that
>= 90 % / 99 % of the activations entering its projections are zero, with the quality loss the gate allows?

One run = one (size, sparsity, mode, seed). A decoder-only transformer (RMSNorm, RoPE, SwiGLU, tied embeddings,
8,192-token BPE) is trained on WikiText-103. Sparsity is ENFORCED by magnitude top-k on the input of every
projection (qkv, o, gate_up, down): per token only a fraction (1 - s) of the entries is kept, the rest are exactly
zero. Two gradient modes:
  masked : gradient flows only through the kept entries  -> a sparse backward pass is possible (this is the mode
           the compute budget of the dense-1T plan assumes)
  ste    : identity ("straight-through") gradient, as in Q-Sparse -> backward is dense; reference only.
The sparsity schedule is frozen in the protocol: dense for the first 10 % of steps, linear ramp to the target over
the next 30 %, target for the final 60 %. Evaluation always enforces the final target sparsity.
The output layer (tied embedding) is left dense.

PyTorch (MPS) is used here because this is a test of the METHOD and PyTorch is the fastest way to run it today.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {  # d_model, layers, heads, ffn hidden
    "S": dict(d=128, L=4, nh=4, h=352),
    "M": dict(d=256, L=6, nh=8, h=704),
    "L": dict(d=512, L=8, nh=8, h=1376),
}
VOCAB = 8192
SEQ = 512


def sparsify(x, keep, ste):
    if keep >= 1.0:
        return x
    k = max(1, int(round(keep * x.shape[-1])))
    mag = x.abs()
    thr = mag.topk(k, dim=-1).values[..., -1:]
    y = x * (mag >= thr).to(x.dtype)
    return x + (y - x).detach() if ste else y


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope(x, cos, sin):  # x: (B, nh, T, hd)
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


class Block(nn.Module):
    def __init__(self, d, nh, h):
        super().__init__()
        self.nh = nh
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.gate_up, self.down = nn.Linear(d, 2 * h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x, keep, ste, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(sparsify(self.n1(x), keep, ste)).view(B, T, 3, self.nh, D // self.nh).permute(2, 0, 3, 1, 4)
        ctx = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v, is_causal=True)
        ctx = ctx.transpose(1, 2).reshape(B, T, D)
        x = x + self.o(sparsify(ctx, keep, ste))
        g, u = self.gate_up(sparsify(self.n2(x), keep, ste)).chunk(2, -1)
        return x + self.down(sparsify(F.silu(g) * u, keep, ste))


class LM(nn.Module):
    def __init__(self, d, L, nh, h):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList(Block(d, nh, h) for _ in range(L))
        self.norm = RMSNorm(d)
        hd = d // nh
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(SEQ).float()[:, None] * inv[None, :]
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        for n, p in self.named_parameters():
            if p.dim() == 2 and "emb" not in n:
                nn.init.normal_(p, std=0.02 / (1 if not n.endswith(("o.weight", "down.weight")) else math.sqrt(2 * L)))

    def forward(self, ids, keep=1.0, ste=False):
        T = ids.shape[1]
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, keep, ste, self.cos[:T], self.sin[:T])
        return self.norm(x) @ self.emb.weight.T


def keep_schedule(step, total, target_keep):
    f = step / total
    if f < 0.10:
        return 1.0
    if f < 0.40:
        return 1.0 + (target_keep - 1.0) * (f - 0.10) / 0.30
    return target_keep


@torch.no_grad()
def evaluate(model, data, keep, ste, dev, max_tokens=None):
    model.eval()
    n = (len(data) - 1) // SEQ
    if max_tokens:
        n = min(n, max_tokens // SEQ)
    tot, cnt = 0.0, 0
    for i in range(0, n, 32):
        j = min(n, i + 32)
        x = torch.from_numpy(np.stack([data[s * SEQ:(s + 1) * SEQ] for s in range(i, j)]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack([data[s * SEQ + 1:(s + 1) * SEQ + 1] for s in range(i, j)]).astype(np.int64)).to(dev)
        loss = F.cross_entropy(model(x, keep, ste).view(-1, VOCAB), y.view(-1), reduction="sum")
        tot += loss.item(); cnt += y.numel()
    model.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--sparsity", type=float, default=0.0)
    ap.add_argument("--ste", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=float, required=True, help="training tokens")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=None, help="micro-batch (gradient accumulation); default = --batch")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save", default=None, help="optional: save the final weights (used by C7 reference models; no effect on training)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    train = np.fromfile(os.path.join(a.data, "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), dtype=np.uint16)
    cfg = SIZES[a.size]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    n_body = n_params - VOCAB * cfg["d"]
    lr = a.lr or {"S": 3e-3, "M": 2e-3, "L": 1.2e-3}[a.size]
    steps = int(a.tokens // (a.batch * SEQ))
    micro = a.micro or a.batch
    assert a.batch % micro == 0
    accum = a.batch // micro
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    keep_t = 1.0 - a.sparsity
    rng = np.random.default_rng(a.seed)
    name = f"{a.size}_{'ste' if a.ste else 'masked'}_s{int(round(a.sparsity * 100))}_seed{a.seed}"
    print(f"[{name}] params {n_params / 1e6:.2f}M (body {n_body / 1e6:.2f}M), {steps} steps x {a.batch * SEQ} tokens, lr {lr}", flush=True)
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr * warm * cosd
        keep = keep_schedule(step, steps, keep_t)
        starts = rng.integers(0, len(train) - SEQ - 1, a.batch)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for mb in range(accum):
            st = starts[mb * micro:(mb + 1) * micro]
            x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
            loss = F.cross_entropy(model(x, keep, a.ste).view(-1, VOCAB), y.view(-1)) / accum
            loss.backward()
            loss_val += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, loss_val, keep))
            print(f"[{name}] step {step:5d}/{steps} loss {loss_val:.4f} keep {keep:.3f}  {(step + 1) * a.batch * SEQ / (time.time() - t0):8.0f} tok/s", flush=True)
        if not math.isfinite(loss_val):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    val = evaluate(model, valid, keep_t, a.ste, dev)
    val_dense_inputs = evaluate(model, valid, 1.0, a.ste, dev)
    res = dict(name=name, size=a.size, sparsity=a.sparsity, ste=a.ste, seed=a.seed, params=n_params, body_params=n_body,
               steps=steps, tokens=steps * a.batch * SEQ, lr=lr, val_loss=val, val_loss_if_inputs_dense=val_dense_inputs,
               diverged=not math.isfinite(val), seconds=time.time() - t0, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(model.state_dict(), a.save)
    print(f"[{name}] DONE val loss {val:.4f} (ppl {math.exp(val):.2f}); with dense inputs {val_dense_inputs:.4f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
