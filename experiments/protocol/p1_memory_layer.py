"""P1-lite (KANSAI_PROTOCOL.md section 7, frozen protocol): does held-out loss fall as the number of memory slots grows,
with the transformer core and everything else fixed?

The core is the size-S decoder of Gate 1(a). One product-key memory layer is added as a residual branch after block 2:
a query is scored against two small tables of sub-keys, the best sub-key pairs address rows of a large value table
(N = n_sub^2 slots), and a softmax over the winning scores mixes the rows. Per token only heads x topk = 64 slots are
touched whatever N is -- the property the Protocol's SSD store relies on. n_sub = 0 trains the core alone (control).

PyTorch (MPS) is used because this tests the METHOD; the table here is a dense tensor in RAM, not the Protocol's store.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, RMSNorm, evaluate


class ProductKeyMemory(nn.Module):
    def __init__(self, d, n_sub, n_layers, heads=4, dk=64, dv=128, topk=16):
        super().__init__()
        assert n_sub >= topk
        self.n_sub, self.heads, self.dk, self.dv, self.topk = n_sub, heads, dk, dv, topk
        self.n_slots = n_sub * n_sub
        self.query = nn.Linear(d, heads * dk, bias=False)
        self.keys = nn.Parameter(torch.randn(heads, 2, n_sub, dk // 2) * (dk // 2) ** -0.5)
        self.values = nn.Embedding(self.n_slots, dv)
        nn.init.normal_(self.values.weight, std=0.02)
        self.proj = nn.Linear(dv, d, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2 * n_layers))
        nn.init.normal_(self.query.weight, std=0.02)
        self.register_buffer("hits", torch.zeros(self.n_slots), persistent=False)

    def forward(self, x):
        B, T, _ = x.shape
        BT, H, K, S = B * T, self.heads, self.topk, self.n_sub
        q = self.query(x).view(BT, H, 2, self.dk // 2)
        s1 = torch.einsum("bhd,hnd->bhn", q[:, :, 0], self.keys[:, 0])
        s2 = torch.einsum("bhd,hnd->bhn", q[:, :, 1], self.keys[:, 1])
        v1, i1 = s1.topk(K, dim=-1)
        v2, i2 = s2.topk(K, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(BT, H, K * K)
        cand_idx = (i1.unsqueeze(-1) * S + i2.unsqueeze(-2)).view(BT, H, K * K)
        best, pos = cand.topk(K, dim=-1)
        idx = cand_idx.gather(-1, pos)                              # (BT, H, K): the addressed slots
        w = F.softmax(best, dim=-1)
        if self.training:
            with torch.no_grad():
                self.hits.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=idx.device))
        rows = self.values(idx.view(BT, H * K))                     # (BT, H*K, dv)
        mixed = (rows * w.view(BT, H * K, 1)).sum(1)
        return self.proj(mixed).view(B, T, -1)


class LMMem(LM):
    def __init__(self, d, L, nh, h, n_sub, mem_after=1):
        super().__init__(d, L, nh, h)
        self.mem_after = mem_after
        self.mem = ProductKeyMemory(d, n_sub, L) if n_sub else None
        self.mem_norm = RMSNorm(d) if n_sub else None

    def forward(self, ids, keep=1.0, ste=False):
        T = ids.shape[1]
        x = self.emb(ids)
        for i, b in enumerate(self.blocks):
            x = b(x, keep, ste, self.cos[:T], self.sin[:T])
            if self.mem is not None and i == self.mem_after:
                x = x + self.mem(self.mem_norm(x))
        return self.norm(x) @ self.emb.weight.T


def load_tokens(path):
    """A .u16 array, or a .hzip token file decoded into one array."""
    if path.endswith(".hzip"):
        from kansai.hzip import HzipReader
        with HzipReader(path, cache_chunks=1) as r:
            parts = [np.frombuffer(r.read_chunk(i), dtype="<u2") for i in range(r.n_chunks)]
        return np.concatenate(parts).astype(np.uint16)
    return np.fromfile(path, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with train.u16 (or train.hzip) and valid.u16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sub", type=int, required=True, help="sub-keys per half; slots = n_sub^2; 0 = no memory layer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=float, default=3e7)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save", default=None, help="optional: save the final weights (no effect on training)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    tr = os.path.join(a.data, "train.hzip")
    train = load_tokens(tr if os.path.exists(tr) else os.path.join(a.data, "train.u16"))
    valid = np.fromfile(os.path.join(a.data, "valid.u16"), dtype=np.uint16)
    cfg = SIZES["S"]
    model = LMMem(cfg["d"], cfg["L"], cfg["nh"], cfg["h"], a.n_sub).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    n_table = model.mem.values.weight.numel() if model.mem is not None else 0
    n_body = n_params - VOCAB * cfg["d"] - n_table
    steps = int(a.tokens // (a.batch * SEQ))
    accum = a.batch // a.micro
    assert a.batch % a.micro == 0
    table = [model.mem.values.weight] if model.mem is not None else []
    table_ids = {id(p) for p in table}
    rest = [p for p in model.parameters() if id(p) not in table_ids]
    groups = [dict(params=rest, weight_decay=0.1)] + ([dict(params=table, weight_decay=0.0)] if table else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    rng = np.random.default_rng(a.seed)
    N = model.mem.n_slots if model.mem is not None else 0
    name = f"P1_N{N}_seed{a.seed}"
    print(f"[{name}] params {n_params / 1e6:.2f}M (core body {n_body / 1e6:.2f}M, slot table {n_table / 1e6:.2f}M), "
          f"{steps} steps x {a.batch * SEQ} tokens, micro {a.micro}", flush=True)
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = a.lr * warm * cosd
        starts = rng.integers(0, len(train) - SEQ - 1, a.batch)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for mb in range(accum):
            st = starts[mb * a.micro:(mb + 1) * a.micro]
            x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
            loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1)) / accum
            loss.backward()
            loss_val += loss.item()
        torch.nn.utils.clip_grad_norm_(rest, 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, loss_val))
            print(f"[{name}] step {step:5d}/{steps} loss {loss_val:.4f}  {(step + 1) * a.batch * SEQ / (time.time() - t0):8.0f} tok/s", flush=True)
        if not math.isfinite(loss_val):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    val = evaluate(model, valid, 1.0, False, dev)
    fill1 = fill10 = None
    acc_per_slot = None
    if model.mem is not None:
        h = model.mem.hits.cpu()
        fill1, fill10 = float((h >= 1).float().mean()), float((h >= 10).float().mean())
        acc_per_slot = float(h.sum() / N)
    res = dict(name=name, n_sub=a.n_sub, slots=N, seed=a.seed, params=n_params, core_body_params=n_body, table_params=n_table,
               steps=steps, tokens=steps * a.batch * SEQ, val_loss=val, diverged=not math.isfinite(val),
               fill_ge1=fill1, fill_ge10=fill10, mean_accesses_per_slot=acc_per_slot,
               seconds=time.time() - t0, curve=curve, data=os.path.basename(tr if os.path.exists(tr) else "train.u16"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(model.state_dict(), a.save)
    extra = f"; fill: {100 * fill1:.1f}% of slots addressed >=1x, {100 * fill10:.1f}% >=10x, {acc_per_slot:.0f} accesses/slot" if fill1 is not None else ""
    print(f"[{name}] DONE val loss {val:.4f} (ppl {math.exp(val):.2f}){extra}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
