"""VC4 (KANSAI_PROTOCOL.md, Track VC, frozen): do 4 modules trained with no communication beat one model trained on
everything, at the same compute? Clusters of 512-token chunks by spherical k-means on tf-idf; Dense, Branched (a shared
seed model, then 4 copies on their own clusters) and Separate (4 from scratch), 7,324 steps each in all; test windows
scored by the module nearest to the 512 tokens before them. MX1's dense model and recipe, on the GPU.
    python vc4_modules.py --data D --clusters F                     the clusters (once)
    python vc4_modules.py --data D --clusters F --seed S --out OUT  one seed's three arms
    --smoke: a few steps and windows, to check the script runs"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
import kansai
from kansai import _core as core
from kansai import optim
from kansai.verify import restore, snapshot
from x1_train import BATCH, LM, T, V
from dl1_train import LR, WARMUP, check, step

K, CHUNK, STEPS, SEED_STEPS = 4, 512, 7324, 1831


def features(chunks, idf):
    """tf-idf rows, log-scaled counts, unit length: one row per 512-token chunk."""
    b = len(chunks)
    counts = np.bincount((np.arange(b)[:, None] * V + chunks).ravel(), minlength=b * V).reshape(b, V).astype(np.float32)
    x = np.log1p(counts) * idf
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cluster(train, out, smoke):
    n = len(train) // CHUNK
    if smoke:
        n = min(n, 20000)
    chunks = lambda i, j: np.asarray(train[i * CHUNK:j * CHUNK], np.int64).reshape(-1, CHUNK)
    df = np.zeros(V)
    for i in range(0, n, 4096):
        c = chunks(i, min(n, i + 4096))
        present = np.zeros((len(c), V), bool)
        present[np.arange(len(c))[:, None], c] = True
        df += present.sum(0)
    idf = np.log((1 + n) / (1 + df)).astype(np.float32) + 1
    rng = np.random.default_rng(0)
    sample = features(np.concatenate([chunks(i, i + 1) for i in np.sort(rng.choice(n, min(n, 20000), replace=False))]), idf)
    cent = [sample[rng.integers(len(sample))]]  # k-means++ on the sample, by cosine distance
    for _ in range(K - 1):
        d = np.maximum(1 - np.max(sample @ np.stack(cent).T, axis=1), 0)
        cent.append(sample[rng.choice(len(sample), p=d / d.sum())])
    cent = np.stack(cent)
    for it in range(3 if smoke else 20):
        sums, assign = np.zeros((K, V), np.float64), np.zeros(n, np.int8)
        for i in range(0, n, 4096):
            x = features(chunks(i, min(n, i + 4096)), idf)
            a = np.argmax(x @ cent.T, axis=1)
            assign[i:i + len(x)] = a
            np.add.at(sums, a, x)
        cent = (sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        print(f"k-means iteration {it}: shares {np.round(np.bincount(assign, minlength=K) / n, 3).tolist()}", flush=True)
    np.savez(out, assign=assign, centroids=cent, idf=idf, shares=np.bincount(assign, minlength=K) / n)


def split(total, shares):
    """Steps per module, in proportion to the clusters' shares, summing to `total`."""
    s = np.floor(np.asarray(shares) * total).astype(int)
    s[np.argmax(shares)] += total - s.sum()
    return s.tolist()


def train_on(model, params, opt, train, chunk_ids, steps, lr_of, rng, tag, t0, curve):
    for s in range(steps):
        opt.lr = lr_of(s)
        ids = chunk_ids[rng.integers(0, len(chunk_ids), BATCH)]
        off = rng.integers(0, CHUNK - T, BATCH)  # a window of T + 1 tokens inside its chunk
        w = np.stack([train[c * CHUNK + o:c * CHUNK + o + T + 1] for c, o in zip(ids, off)]).astype(np.int64)
        loss = step(model, params, opt, w)
        if s % 500 == 0 or s == steps - 1:
            check(loss, s, t0, curve, tag)


def token_logprobs(model, test, starts):
    """log p(next token) at every position of each 256-token window, as an array (windows, T)."""
    model.eval()
    out = []
    with kansai.no_grad():
        for i in range(0, len(starts), BATCH):
            ps = starts[i:i + BATCH]
            x = [test[p:p + T].astype(np.int64).tolist() for p in ps]
            y = np.stack([test[p + 1:p + T + 1] for p in ps]).astype(np.int64)
            logits = model(x)
            core.gpu_sync()
            z = np.frombuffer(logits.tobytes(), np.float32).reshape(len(ps), T, V).astype(np.float64)
            z -= z.max(axis=2, keepdims=True)
            lse = np.log(np.exp(z).sum(axis=2))
            out.append(np.take_along_axis(z, y[:, :, None], axis=2)[:, :, 0] - lse)
    model.train()
    return np.concatenate(out)


def scores(lps, route):
    """Routed, averaged and per-cluster losses of 4 modules' log-probabilities over the same windows."""
    lps = np.stack(lps)  # (module, window, position)
    routed = -np.mean(lps[route, np.arange(len(route))])
    avg = -np.mean(np.log(np.mean(np.exp(lps), axis=0)))
    matrix = [[float(-np.mean(lps[m, route == c])) if np.any(route == c) else None for m in range(K)] for c in range(K)]
    return dict(routed=float(routed), average_of_4=float(avg), by_cluster_and_module=matrix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--clusters", required=True); ap.add_argument("--seed", type=int)
    ap.add_argument("--out"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train = np.memmap(os.path.join(a.data, "train.u16"), np.uint16, "r")
    if a.seed is None:
        cluster(train, a.clusters, a.smoke)
        return
    kansai.use_gpu(True)
    cl = np.load(a.clusters)
    assign, cent, idf, shares = cl["assign"], cl["centroids"], cl["idf"], cl["shares"]
    test = np.fromfile(os.path.join(a.data, "test.u16"), np.uint16)
    starts = np.arange(CHUNK, len(test) - T - 1, T)
    if a.smoke:
        starts = starts[:40]
    route = np.argmax(features(np.stack([test[p - CHUNK:p].astype(np.int64) for p in starts]), idf) @ cent.T, axis=1)
    members = [np.flatnonzero(assign == c) for c in range(K)]
    everything = np.arange(len(assign))
    steps, seed_steps = (40, 10) if a.smoke else (STEPS, SEED_STEPS)
    cos = lambda s, n: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / n))
    mx1 = lambda n: (lambda s: LR * min(1.0, (s + 1) / WARMUP) * cos(s, n))
    new = lambda init: (lambda m: (m, m.parameters(), optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)))(LM("dense", init))
    res, t0 = dict(test="VC4", seed=a.seed, shares=shares.tolist(), windows=len(starts),
                   routed_share=(np.bincount(route, minlength=K) / len(route)).tolist(), curves={}), time.time()

    # Dense: one model, all data.
    m, p, o = new(7000 + a.seed)
    res["curves"]["dense"] = []
    train_on(m, p, o, train, everything, steps, mx1(steps), np.random.default_rng([a.seed, 0]), "dense ", t0, res["curves"]["dense"])
    res["dense"] = float(-np.mean(token_logprobs(m, test, starts)))
    print(f"dense {res['dense']:.4f}", flush=True)

    # Branched: a seed model on all data, then 4 copies, weights and optimizer state, each on its own cluster.
    m, p, o = new(7000 + a.seed)
    res["curves"]["branched_seed"] = []
    train_on(m, p, o, train, everything, seed_steps, lambda s: LR * min(1.0, (s + 1) / WARMUP),
             np.random.default_rng([a.seed, 1]), "seed ", t0, res["curves"]["branched_seed"])
    base, lps, per = snapshot(p, o), [], split(steps - seed_steps, shares)
    for c in range(K):
        restore(p, o, base)
        res["curves"][f"branched_{c}"] = []
        train_on(m, p, o, train, members[c], per[c], lambda s, n=per[c]: LR * cos(s, n),
                 np.random.default_rng([a.seed, 2, c]), f"branch {c} ", t0, res["curves"][f"branched_{c}"])
        lps.append(token_logprobs(m, test, starts))
    res["branched"] = dict(scores(lps, route), steps=per, seed_steps=seed_steps)
    print(f"branched {res['branched']['routed']:.4f}", flush=True)

    # Separate: 4 modules from scratch, each only on its own cluster.
    lps, per = [], split(steps, shares)
    for c in range(K):
        m, p, o = new(7000 + a.seed + 100 * (c + 1))
        res["curves"][f"separate_{c}"] = []
        train_on(m, p, o, train, members[c], per[c], mx1(per[c]), np.random.default_rng([a.seed, 3, c]),
                 f"separate {c} ", t0, res["curves"][f"separate_{c}"])
        lps.append(token_logprobs(m, test, starts))
    res["separate"] = dict(scores(lps, route), steps=per)
    res["wall"] = time.time() - t0
    print(f"separate {res['separate']['routed']:.4f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] if not isinstance(res[k], dict) else res[k].get("routed") for k in ("seed", "dense", "branched", "separate", "wall")}), flush=True)


if __name__ == "__main__":
    main()
