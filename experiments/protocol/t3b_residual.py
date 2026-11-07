"""T3b (KANSAI_PROTOCOL.md 12.2, frozen): train the size-S core on the loss of its MIXTURE with a hyperzip knowledge
file, so the core learns what the file does not know ("N-gram Is Back", Li et al. 2022). Everything else is
gate1a_train.py's recipe, with the same seed -> the same initial weights and the same batches as the baseline core.

    python t3b_residual.py --work W --data D --seed 0 --save W/res0.pt --out results/t3/res_seed0.json
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
from p3_memory_eval import groups
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory

N_GROUPS = 40  # group ids are order * 8 + bucket (order <= 4), 0 = no stored context


def batch_features(km, X, Y):
    """Knowledge-file features of every position of a batch of windows, identical to km.score_windows(X, Y)
    (each position sees only the context inside its own window), in a few vectorized calls."""
    n, S = X.shape
    K = max(km.orders)
    O = np.zeros((n, S), np.int64); T = np.zeros((n, S), np.int64); P = np.zeros((n, S), np.float64)
    win = np.lib.stride_tricks.sliding_window_view(X, K, axis=1)
    o, t, p = km.features(win.reshape(-1, K), Y[:, K - 1:].reshape(-1))
    O[:, K - 1:], T[:, K - 1:], P[:, K - 1:] = o.reshape(n, -1), t.reshape(n, -1), p.reshape(n, -1)
    for j in range(K - 1):
        O[:, j], T[:, j], P[:, j] = km.features(X[:, :j + 1], Y[:, j])
    return groups(O, T).astype(np.uint8), P.astype(np.float32)


def mixture_loss(logits, y, g, p_file, theta):
    """-mean log((1 - w) p_core(y) + w p_file(y)), w = sigmoid(theta[g]), w = 0 where g == 0."""
    lp = F.log_softmax(logits.float(), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    th = theta[g.long()]
    has = g > 0
    log_w = torch.where(has, F.logsigmoid(th), torch.full_like(th, -math.inf))
    log_1mw = torch.where(has, F.logsigmoid(-th), torch.zeros_like(th))
    log_pf = torch.log(p_file)  # -inf where the file does not keep the target: logaddexp then takes the core alone
    return -torch.logaddexp(log_1mw + lp, log_w + log_pf).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--save", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--file", default="knowledge_x_m50K255.hzip")
    ap.add_argument("--tokens", type=float, default=3e7); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--theta-lr", type=float, default=1e-2)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("mps")
    train = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    valid = np.fromfile(os.path.join(a.work, "dirA", "valid.u16"), dtype=np.uint16)
    km = KnowledgeMemory.load(os.path.join(a.work, a.file), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
    cfg = SIZES["S"]
    model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)          # same construction order as gate1a_train: same init
    theta = torch.zeros(N_GROUPS, device=dev, requires_grad=True)         # no random numbers drawn: init unchanged
    lr = 3e-3
    steps = int(a.tokens // (a.batch * SEQ))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    opt_t = torch.optim.Adam([theta], lr=a.theta_lr)
    rng = np.random.default_rng(a.seed)

    # The batches, exactly as gate1a_train draws them, and their knowledge-file features, computed up front.
    t0 = time.time()
    starts = [rng.integers(0, len(train) - SEQ - 1, a.batch) for _ in range(steps)]
    feats = []
    for st in starts:
        X = np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)
        Y = np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)
        feats.append(batch_features(km, X, Y))
    feat_s = time.time() - t0
    hit = float(np.mean([(g > 0).mean() for g, _ in feats])); kept = float(np.mean([(p > 0).mean() for _, p in feats]))
    print(f"[t3b seed {a.seed}] {steps} steps; features for every batch in {feat_s:.0f}s "
          f"(context stored at {100 * hit:.1f} % of positions, target kept at {100 * kept:.1f} %)", flush=True)

    curve, t1 = [], time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cosd = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g_ in opt.param_groups:
            g_["lr"] = lr * warm * cosd
        st = starts[step]
        x = torch.from_numpy(np.stack([train[q:q + SEQ] for q in st]).astype(np.int64)).to(dev)
        y = torch.from_numpy(np.stack([train[q + 1:q + SEQ + 1] for q in st]).astype(np.int64)).to(dev)
        g = torch.from_numpy(feats[step][0]).to(dev); pf = torch.from_numpy(feats[step][1]).to(dev)
        opt.zero_grad(set_to_none=True); opt_t.zero_grad(set_to_none=True)
        logits = model(x)
        loss = mixture_loss(logits.view(-1, VOCAB), y.view(-1), g.view(-1), pf.view(-1), theta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt_t.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                core_alone = F.cross_entropy(logits.view(-1, VOCAB), y.view(-1)).item()
            curve.append((step, loss.item(), core_alone))
            print(f"[t3b seed {a.seed}] step {step:5d}/{steps} mixture loss {loss.item():.4f} core alone {core_alone:.4f}  "
                  f"{(step + 1) * a.batch * SEQ / (time.time() - t1):8.0f} tok/s", flush=True)
        if not math.isfinite(loss.item()):
            print(f"[t3b seed {a.seed}] DIVERGED at step {step}", flush=True)
            break
    val_core_alone = evaluate(model, valid, 1.0, False, dev)
    w = torch.sigmoid(theta).detach().cpu().numpy()
    used = sorted({int(x) for g, _ in feats for x in np.unique(g) if x > 0})
    res = dict(seed=a.seed, steps=steps, tokens=steps * a.batch * SEQ, file=a.file, theta_lr=a.theta_lr,
               val_loss_core_alone=val_core_alone, learned_w={str(k): float(w[k]) for k in used},
               feature_seconds=feat_s, train_seconds=time.time() - t1, curve=curve,
               context_stored_frac=hit, target_kept_frac=kept)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.save)
    print(f"[t3b seed {a.seed}] DONE validation loss of the core alone {val_core_alone:.4f}; learned w "
          + ", ".join(f"{k}:{v:.2f}" for k, v in res["learned_w"].items()), flush=True)


if __name__ == "__main__":
    main()
