"""T3b' (KANSAI_PROTOCOL.md 12.2, frozen): the method of "N-gram Is Back" (Li et al. 2022) with a hyperzip knowledge
file as the n-gram model. The model's logits are the core's logits plus alpha * log p_file(v | context) for every
vocabulary entry v; the core is trained by cross-entropy on that combined softmax and the combined model is evaluated
as it is. Everything else is gate1a_train.py's size-S recipe on split A, with the seed's initial weights and batches.

    python t3b2_logit_residual.py --work W --data D --seed 0 --alpha 0.5 --save W/lres0_a0.5.pt --out results/t3/lres_seed0_a0.5.json
    python t3b2_logit_residual.py --work W --data D --check          # the distribution against knowledge.features, then exit
"""
import argparse, json, math, os, queue, sys, threading, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory

MICRO = 8          # windows per micro-batch (4 micro-batches per step of 32, gradients accumulated)
FLOOR = 0.01       # p = 0.99 p_backoff + 0.01 p_unigram, so no token has probability 0


def file_tables(km, X):
    """CPU side: for each stored order k, which positions of the windows X (m, S) have their context stored, and that
    context's kept continuations (token, count / total), and its remaining mass. Each position sees only the context
    inside its own window, as in score_windows."""
    m, S = X.shape
    out = []
    for k in km.orders:
        t = km.tables[k]
        found = np.zeros((m, S), bool); jj = np.zeros((m, S), np.int64)
        if S >= k and len(t["keys"]):
            win = np.lib.stride_tricks.sliding_window_view(X, k, axis=1)
            f, j = km._lookup(np.ascontiguousarray(win.reshape(-1, k)), k)
            found[:, k - 1:] = f.reshape(m, -1); jj[:, k - 1:] = j.reshape(m, -1)
        found, jj = found.ravel(), jj.ravel()
        tot = np.where(found, t["totals"][jj], 1).astype(np.float64)
        lens = np.where(found, t["lens"][jj], 0)
        L = max(int(lens.max()), 1)
        idx = np.minimum(t["offsets"][jj][:, None] + np.arange(L)[None, :], max(len(t["tok"]) - 1, 0))
        valid = np.arange(L)[None, :] < lens[:, None]
        tok = np.where(valid, t["tok"][idx], 0).astype(np.int64)
        cnt = np.where(valid, t["cnt"][idx], 0).astype(np.float64)
        other = np.where(found, (tot - cnt.sum(1)) / tot, 1.0)
        out.append((found, tok, (cnt / tot[:, None]).astype(np.float32), valid, other.astype(np.float32)))
    return out


def log_p_file(tables, uni, dev, floor=FLOOR):
    """GPU side: log of the floored back-off distribution, (N, V)."""
    N = len(tables[0][0])
    P = uni.expand(N, -1).clone()
    for found, tok, val, valid, other in tables:
        f = torch.from_numpy(found).to(dev)
        P = torch.where(f[:, None], torch.from_numpy(other).to(dev)[:, None] * P, P)
        tk = torch.from_numpy(tok).to(dev)
        mask = torch.from_numpy(valid).to(dev) & f[:, None]
        delta = (torch.from_numpy(val).to(dev) - P.gather(1, tk)) * mask
        P.scatter_add_(1, tk, delta)
    return torch.log((1 - floor) * P + floor * uni)


def windows_of(data, starts):
    X = np.stack([data[q:q + SEQ] for q in starts]).astype(np.int64)
    Y = np.stack([data[q + 1:q + SEQ + 1] for q in starts]).astype(np.int64)
    return X, Y


@torch.no_grad()
def evaluate(model, km, data, uni, alpha, dev):
    model.eval()
    n = (len(data) - 1) // SEQ
    tot_c, tot_core, cnt = 0.0, 0.0, 0
    for i in range(0, n, MICRO):
        X, Y = windows_of(data, [s * SEQ for s in range(i, min(n, i + MICRO))])
        z = model(torch.from_numpy(X).to(dev)).float().view(-1, VOCAB)
        y = torch.from_numpy(Y).to(dev).view(-1)
        lp = log_p_file(file_tables(km, X), uni, dev)
        tot_c += F.cross_entropy(z + alpha * lp, y, reduction="sum").item()
        tot_core += F.cross_entropy(z, y, reduction="sum").item()
        cnt += y.numel()
    model.train()
    return tot_c / cnt, tot_core / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--save"); ap.add_argument("--out")
    ap.add_argument("--file", default="knowledge_x_m50K255.hzip")
    ap.add_argument("--tokens", type=float, default=3e7); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    dev = torch.device("mps")
    km = KnowledgeMemory.load(os.path.join(a.work, a.file), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
    uni_np = (km.unigram.astype(np.float64) + 1) / (km.unigram.sum() + VOCAB)
    uni = torch.from_numpy(uni_np.astype(np.float32)).to(dev)

    if a.check:  # the GPU distribution, before the floor, against knowledge.features(backoff=True) with the same unigram
        C = np.fromfile(os.path.join(a.work, "C.u16"), dtype=np.uint16)
        X, Y = windows_of(C, [0, 5000, 90000, 400000])
        tables = file_tables(km, X)
        p_backoff = log_p_file(tables, uni, dev, floor=0.0).exp().cpu().numpy().astype(np.float64)
        saved = km.unigram
        km.unigram = (saved.astype(np.float64) + 1) / (saved.sum() + VOCAB) * 1e12     # features() normalizes it again
        Kmax = max(km.orders)
        worst = 0.0
        for j in range(SEQ):
            lo = max(0, j - Kmax + 1)
            _, _, p_ref = km.features(X[:, lo:j + 1], Y[:, j], backoff=True)
            got = p_backoff.reshape(X.shape[0], SEQ, VOCAB)[np.arange(X.shape[0]), j, Y[:, j]]
            worst = max(worst, float(np.max(np.abs(got - p_ref) / np.maximum(p_ref, 1e-12))))
        km.unigram = saved
        sums = p_backoff.sum(1)
        print(f"check: p(target) matches knowledge.features(backoff=True) within relative {worst:.2e} at all {X.size} "
              f"positions; vocabulary sums of the back-off distribution in [{sums.min():.4f}, {sums.max():.4f}]")
        assert worst < 1e-4 and sums.max() <= 1 + 1e-4
        return

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    train = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.work, "dirA", "valid.u16"), dtype=np.uint16)
    test = np.fromfile(os.path.join(a.work, "test.u16"), dtype=np.uint16)
    cfg = SIZES["S"]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)            # same construction order: same init
    lr = 3e-3
    steps = int(a.tokens // (a.batch * SEQ))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    starts = [rng.integers(0, len(train) - SEQ - 1, a.batch) for _ in range(steps)]   # gate1a_train's batches

    # a worker thread prepares the knowledge-file lookups of upcoming micro-batches while the GPU trains
    q = queue.Queue(maxsize=8)
    def producer():
        for st in starts:
            for mb in range(a.batch // MICRO):
                X, Y = windows_of(train, st[mb * MICRO:(mb + 1) * MICRO])
                q.put((X, Y, file_tables(km, X)))
    threading.Thread(target=producer, daemon=True).start()

    name = f"lres_seed{a.seed}_a{a.alpha}"
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g_ in opt.param_groups:
            g_["lr"] = lr * warm * cosd
        opt.zero_grad(set_to_none=True)
        acc = a.batch // MICRO
        loss_val = core_val = 0.0
        for _ in range(acc):
            X, Y, tables = q.get()
            z = model(torch.from_numpy(X).to(dev)).float().view(-1, VOCAB)
            y = torch.from_numpy(Y).to(dev).view(-1)
            lp = log_p_file(tables, uni, dev)
            loss = F.cross_entropy(z + a.alpha * lp, y) / acc
            loss.backward()
            loss_val += loss.item()
            if step % 100 == 0 or step == steps - 1:
                core_val += F.cross_entropy(z.detach(), y).item() / acc
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            curve.append((step, loss_val, core_val))
            print(f"[{name}] step {step:5d}/{steps} combined loss {loss_val:.4f} core alone {core_val:.4f}  "
                  f"{(step + 1) * a.batch * SEQ / (time.time() - t0):8.0f} tok/s", flush=True)
        if not math.isfinite(loss_val):
            print(f"[{name}] DIVERGED at step {step}", flush=True)
            break
    train_s = time.time() - t0
    val_c, val_core = evaluate(model, km, valid, uni, a.alpha, dev)
    test_c, test_core = evaluate(model, km, test, uni, a.alpha, dev)
    res = dict(seed=a.seed, alpha=a.alpha, steps=steps, file=a.file, floor=FLOOR, val_combined=val_c, val_core_alone=val_core,
               test_combined=test_c, test_core_alone=test_core, train_seconds=train_s, curve=curve)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(model.state_dict(), a.save)
    print(f"[{name}] DONE validation combined {val_c:.4f} (core alone {val_core:.4f}); test combined {test_c:.4f} "
          f"(core alone {test_core:.4f}); {train_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
