"""V1 (KANSAI_PROTOCOL.md, Round 2, frozen): the coverage law. For orders 1-4 and ingest prefixes of B, the exact fraction of
validation positions whose order-k context, and whose (context, next token) pair, occurred in the prefix (64-bit hash keys,
no table, no eviction); then predict the count memory's gain from coverage alone.   python v1_coverage.py --work W"""
import argparse, itertools, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
M64 = np.uint64
def mix(x):
    with np.errstate(over="ignore"):
        x = x ^ (x >> M64(30)); x = x * M64(0xBF58476D1CE4E5B9); x = x ^ (x >> M64(27)); x = x * M64(0x94D049BB133111EB); return x ^ (x >> M64(31))
def keys(tok, k, start, end, pairs):
    """64-bit keys of the order-k context (and optionally of the context + next token) for positions i in [start, end)."""
    t = tok.astype(np.uint64)
    idx = np.arange(start, end)
    h = np.full(len(idx), 0x51ED270B + k, dtype=np.uint64)
    for m in range(k):
        h = mix(h ^ (t[idx - k + 1 + m] + M64(1)))
    if pairs:
        h = mix(h ^ ((t[idx + 1] + M64(1)) * M64(0x9E3779B97F4A7C15)))
    return h

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
B = np.fromfile(os.path.join(a.work, "B.u16"), dtype=np.uint16).astype(np.int64)
V = np.fromfile(os.path.join(a.work, "valid.u16"), dtype=np.uint16).astype(np.int64)
FR = [0.03, 0.1, 0.3, 0.6, 1.0]
SIZES = [int(len(B) * f) for f in FR]
cov = {}                                      # (kind, k) -> coverage at each size
t0 = time.time()
for k in (1, 2, 3, 4):
    pos_v = np.arange(k - 1, len(V) - 1)
    for pairs in (False, True):
        vk = keys(V, k, k - 1, len(V) - 1, pairs)
        uk, inv = np.unique(vk, return_inverse=True)
        first = np.full(len(uk), np.iinfo(np.int64).max, dtype=np.int64)
        BLOCK = 4_000_000
        for s0 in range(k - 1, len(B) - 1, BLOCK):
            e0 = min(s0 + BLOCK, len(B) - 1)
            bk = keys(B, k, s0, e0, pairs)
            j = np.minimum(np.searchsorted(uk, bk), len(uk) - 1)
            hit = uk[j] == bk
            if hit.any():
                np.minimum.at(first, j[hit], np.arange(s0, e0)[hit] + 1)     # tokens needed: position + 1 (the pair's target is at +1)
        f_pos = first[inv]
        cov[("pair" if pairs else "ctx", k)] = [float((f_pos <= S).mean()) for S in SIZES]
    print(f"order {k} done ({time.time() - t0:.0f}s)  ctx {[round(x, 3) for x in cov[('ctx', k)]]}  pair {[round(x, 3) for x in cov[('pair', k)]]}", flush=True)

meas = {}
for n, f in (("real_big_frac0.03", 0.03), ("real_big_frac0.1", 0.1), ("real_big_frac0.3", 0.3), ("real_big_frac0.6", 0.6), ("real_big", 1.0)):
    r = json.load(open(os.path.join(HERE, "results", "p3", n + ".json"))); meas[f] = 100 * np.mean([c["gain"] for c in r["cores"]])
y = np.array([meas[f] for f in FR])
X = np.array([[cov[("pair", k)][i] for k in (1, 2, 3, 4)] for i in range(len(FR))]) * 100
best = None
for r_ in (1, 2, 3):
    for cols in itertools.combinations(range(4), r_):
        c, *_ = np.linalg.lstsq(X[:3][:, cols], y[:3], rcond=None)
        if (c < 0).any(): continue
        sse = float(((X[:3][:, cols] @ c - y[:3]) ** 2).sum())
        if best is None or sse < best[0] - 1e-12: best = (sse, cols, c)
sse, cols, c = best
pred = X[:, cols] @ c
print(f"\nfit on 3/10/30 % of B using pair coverage of order(s) {[k + 1 for k in cols]} with coefficients {np.round(c, 4)} (non-negative least squares over subsets)")
print(f"{'ingest':>7} {'measured gain':>14} {'predicted':>10} {'error (points)':>15}")
for i, f in enumerate(FR):
    print(f"{100 * f:6.0f}% {y[i]:13.2f}% {pred[i]:9.2f}% {pred[i] - y[i]:+14.2f}")
ok = abs(pred[3] - y[3]) <= 1.0 and abs(pred[4] - y[4]) <= 1.0
cap = (pred[4] - y[4]) > 0.5
print(f"\nV1 verdict: {'PASS' if ok else 'FAIL'} (both held-out predictions within 1.0 point: {ok}); capacity check: predicted minus measured at 100 % = {pred[4] - y[4]:+.2f} points -> "
      + ("flattening attributed to table capacity (evictions)" if cap else "no sign that capacity explains the flattening"))
os.makedirs(os.path.join(HERE, "results", "v1"), exist_ok=True)
json.dump(dict(fractions=FR, coverage={f"{a_}_{b_}": v for (a_, b_), v in cov.items()}, measured=y.tolist(), predicted=pred.tolist(), orders_used=[k + 1 for k in cols], coef=c.tolist()),
          open(os.path.join(HERE, "results", "v1", "v1.json"), "w"), indent=1)
