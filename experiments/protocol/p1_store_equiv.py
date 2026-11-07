"""Stage 3, part 1 of the Protocol MVP (KANSAI_PROTOCOL.md 8.5): can a real transformer's memory layer live in the slot
store? The size-S decoder with its product-key memory layer is trained twice for a few steps on CPU:

  dense  the slot table is an ordinary NumPy array (initialised from the lazy seed), updated by lazy Adam
  store  the slot table is a `kansai.slotstore.SlotStore`: rows are read from it for every batch, Adam is applied to the
         touched rows only, and the new rows (and their moments) are written back and committed

Everything else (the transformer, its AdamW, the data order, the seeds) is identical. The two runs must give the same
loss at every step, bit for bit, and the same final table. A control (dense twice) shows the setup is deterministic.
The store is declared with n_slots = 10^12 only in the last section, where its on-disk cost is reported.

    python p1_store_equiv.py --data <wikitext103 dir> --steps 40
"""
import argparse, json, math, os, shutil, sys, tempfile, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, RMSNorm
from kansai.slotstore import SlotStore, seeded_normal

DV, HEADS, DK, TOPK = 128, 4, 64, 16
torch.set_num_threads(1)                       # multi-threaded CPU reductions are not run-to-run deterministic
torch.use_deterministic_algorithms(True)


def adam_rows(w, m, v, g, t, lr, b1=0.9, b2=0.95, eps=1e-8):
    m = (b1 * m + (1 - b1) * g).astype(np.float32)
    v = (b2 * v + (1 - b2) * g * g).astype(np.float32)
    mh = m / np.float32(1 - b1 ** t)
    vh = v / np.float32(1 - b2 ** t)
    return (w - np.float32(lr) * mh / (np.sqrt(vh) + np.float32(eps))).astype(np.float32), m, v


class DenseTable:
    def __init__(self, n_slots, seed, std):
        self.W = seeded_normal(seed, np.arange(n_slots), DV, std)
        self.M = np.zeros_like(self.W); self.V = np.zeros_like(self.W)

    def lookup(self, ids):
        return self.W[ids]

    def update(self, ids, g, t, lr):
        self.W[ids], self.M[ids], self.V[ids] = adam_rows(self.W[ids], self.M[ids], self.V[ids], g, t, lr)

    def all(self):
        return self.W


class StoreTable:
    def __init__(self, path, n_slots, seed, std):
        self.store = SlotStore.create(path, n_slots=n_slots, dim=DV, seed=seed, init_std=std, page_slots=64)

    def lookup(self, ids):
        return self.store.read(ids, fields=["w"])["w"]

    def update(self, ids, g, t, lr):
        r = self.store.read(ids)
        w, m, v = adam_rows(r["w"], r["m"], r["v"], g, t, lr)
        self.store.write(ids, {"w": w, "m": m, "v": v})
        self.store.commit()

    def all(self):
        return self.store.read(np.arange(self.store.n_slots))["w"]


class ExternalPKM(nn.Module):
    """The product-key memory layer of p1_memory_layer.py, with the value table held outside PyTorch."""

    def __init__(self, d, n_sub, n_layers, table):
        super().__init__()
        self.n_sub, self.table = n_sub, table
        self.query = nn.Linear(d, HEADS * DK, bias=False)
        self.keys = nn.Parameter(torch.randn(HEADS, 2, n_sub, DK // 2) * (DK // 2) ** -0.5)
        self.proj = nn.Linear(DV, d, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2 * n_layers))
        nn.init.normal_(self.query.weight, std=0.02)
        self._pending = None

    def forward(self, x):
        B, T, _ = x.shape
        BT, H, K, S = B * T, HEADS, TOPK, self.n_sub
        q = self.query(x).view(BT, H, 2, DK // 2)
        s1 = torch.einsum("bhd,hnd->bhn", q[:, :, 0], self.keys[:, 0])
        s2 = torch.einsum("bhd,hnd->bhn", q[:, :, 1], self.keys[:, 1])
        v1, i1 = s1.topk(K, dim=-1)
        v2, i2 = s2.topk(K, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(BT, H, K * K)
        cand_idx = (i1.unsqueeze(-1) * S + i2.unsqueeze(-2)).view(BT, H, K * K)
        best, pos = cand.topk(K, dim=-1)
        idx = cand_idx.gather(-1, pos)
        w = F.softmax(best, dim=-1)
        uniq, inv = np.unique(idx.reshape(-1).numpy(), return_inverse=True)
        R = torch.from_numpy(self.table.lookup(uniq)).requires_grad_(self.training)
        self._pending = (uniq, R)
        rows = R[torch.from_numpy(inv.astype(np.int64))].view(BT, H * K, DV)
        return self.proj((rows * w.view(BT, H * K, 1)).sum(1)).view(B, T, -1)

    def table_step(self, t, lr):
        uniq, R = self._pending
        self.table.update(uniq, R.grad.numpy(), t, lr)
        self._pending = None


class LMExt(LM):
    def __init__(self, d, L, nh, h, n_sub, table, mem_after=1):
        super().__init__(d, L, nh, h)
        self.mem_after = mem_after
        self.mem = ExternalPKM(d, n_sub, L, table)
        self.mem_norm = RMSNorm(d)

    def forward(self, ids, keep=1.0, ste=False):
        T = ids.shape[1]
        x = self.emb(ids)
        for i, b in enumerate(self.blocks):
            x = b(x, keep, ste, self.cos[:T], self.sin[:T])
            if i == self.mem_after:
                x = x + self.mem(self.mem_norm(x))
        return self.norm(x) @ self.emb.weight.T


def run(table, a, train):
    torch.manual_seed(a.seed)
    cfg = SIZES["S"]
    model = LMExt(cfg["d"], cfg["L"], cfg["nh"], cfg["h"], a.n_sub, table)
    dense = [p for p in model.parameters()]
    opt = torch.optim.AdamW(dense, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    losses = []
    model.train()
    for step in range(a.steps):
        starts = rng.integers(0, len(train) - SEQ - 1, a.batch)
        x = torch.from_numpy(np.stack([train[q:q + a.seq] for q in starts]).astype(np.int64))
        y = torch.from_numpy(np.stack([train[q + 1:q + a.seq + 1] for q in starts]).astype(np.int64))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        opt.step()
        model.mem.table_step(step + 1, a.lr)
        losses.append(loss.item())
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--n-sub", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "p1", "store_equiv.json"))
    a = ap.parse_args()
    train = np.fromfile(os.path.join(a.data, "train.u16"), dtype=np.uint16)[:2_000_000]
    N = a.n_sub ** 2
    tmp = tempfile.mkdtemp()
    t0 = time.time()
    dense1 = DenseTable(N, a.seed, 0.02); l1 = run(dense1, a, train)
    dense2 = DenseTable(N, a.seed, 0.02); l2 = run(dense2, a, train)
    st = StoreTable(os.path.join(tmp, "store"), N, a.seed, 0.02); l3 = run(st, a, train)
    control = l1 == l2
    same_loss = l1 == l3
    same_table = bool(np.array_equal(dense1.all(), st.all()))
    stats = st.store.stats()
    res = dict(steps=a.steps, slots=N, batch_tokens=a.batch * a.seq, loss_first=l1[0], loss_last=l1[-1],
               control_dense_twice_identical=control, store_losses_identical_to_dense=same_loss,
               store_table_identical_to_dense=same_table, max_abs_loss_diff=float(max(abs(x - y) for x, y in zip(l1, l3))),
               store_stats=stats, seconds=time.time() - t0)
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
