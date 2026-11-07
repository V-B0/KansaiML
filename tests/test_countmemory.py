"""The hashed n-gram count memory (python/kansai/countmemory.py): counting is correct, independent of block size,
exactly reversible, deterministic, and gives no benefit when built from shuffled text."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.countmemory import CountMemory

SMALL = dict(pair_bits=20, total_bits=18)
ROOMY = dict(pair_bits=22, total_bits=22)      # large enough for a small stream to fit with no eviction
rng = np.random.default_rng(0)

# ---- counting is correct (against a plain dictionary)
V = 12
stream = rng.integers(0, V, 3000)
mem = CountMemory(orders=(1, 2, 3), seed=5, **SMALL)
mem.ingest(stream)
pair_d, tot_d = {}, {}
for k in (1, 2, 3):
    for i in range(k - 1, len(stream) - 1):
        ctx = tuple(stream[i - k + 1:i + 1]); y = int(stream[i + 1])
        pair_d[(k, ctx, y)] = pair_d.get((k, ctx, y), 0) + 1
        tot_d[(k, ctx)] = tot_d.get((k, ctx), 0) + 1
stored = sum(int(mem.pairs[k].cnt.sum()) + int(mem.totals[k].cnt.sum()) for k in (1, 2, 3))
assert stored + mem.evicted_mass == sum(2 * (len(stream) - k) for k in (1, 2, 3)), "stored plus evicted counts must equal everything ingested"
queries = [(int(rng.integers(1, 4)), tuple(int(x) for x in rng.integers(0, V, 3)), int(rng.integers(0, V))) for _ in range(400)]
agree = 0
for k, ctx3, y in queries:
    ctx = ctx3[-k:]
    o, t, p = mem.features(np.array([ctx3]), np.array([y]))
    # reference: the longest order (<= 3) whose context was seen
    ref_order, ref_p = 0, 0.0
    for kk in (1, 2, 3):
        c = ctx3[-kk:]
        if tot_d.get((kk, c), 0) > 0:
            ref_order, ref_p = kk, pair_d.get((kk, c, y), 0) / tot_d[(kk, c)]
    agree += (int(o[0]) == ref_order) and abs(p[0] - ref_p) < 1e-12
assert agree >= 0.985 * len(queries), agree      # the few misses are counts dropped by collisions in the 2^20/2^18 tables
print(f"counts match a dictionary reference on {agree}/{len(queries)} random queries; stored + evicted counts equal everything ingested: OK")

# ---- block size does not matter (while nothing is evicted); exact forgetting (while nothing is evicted)
# Eviction decisions depend on arrival order, so both guarantees are stated for runs with evicted_mass == 0; the test
# picks hash seeds for which a small stream fits without any eviction and asserts that it found one.
def clean(build, seeds=range(1, 40)):
    for sd in seeds:
        r = build(sd)
        if all(m.evicted_mass == 0 for m in r):
            return sd, r
    raise AssertionError("no hash seed gave an eviction-free run")

big = rng.integers(0, 50, 900)
sd, (a, b) = clean(lambda sd: (lambda x, y: (x.ingest(big) or x, y.ingest(big) or y))(
    CountMemory(orders=(1, 2, 3), block=1 << 22, seed=sd, **ROOMY), CountMemory(orders=(1, 2, 3), block=77, seed=sd, **ROOMY)))
assert a.snapshot_digest() == b.snapshot_digest()
c = CountMemory(orders=(1, 2, 3), block=77, seed=sd + 1000, **ROOMY); c.ingest(big)
assert c.snapshot_digest() != a.snapshot_digest()
print("tables are identical for any block size (eviction-free runs), and differ by hash seed: OK")

d1, d2 = rng.integers(0, 50, 700), rng.integers(0, 50, 500)
def forget(sd):
    only1 = CountMemory(orders=(1, 2, 3), seed=sd, **ROOMY); only1.ingest(d1)
    both = CountMemory(orders=(1, 2, 3), seed=sd, **ROOMY); both.ingest(d1); both.ingest(d2)
    return only1, both
sd, (only1, both) = clean(forget)
assert both.snapshot_digest() != only1.snapshot_digest()
both.ingest(d2, sign=-1)
assert both.saturated == 0 and both.evicted_mass == 0 and both.snapshot_digest() == only1.snapshot_digest()
assert both.tokens_ingested == only1.tokens_ingested
try:
    only1.ingest(rng.integers(0, 50, 300), sign=-1); raise SystemExit("removing text that was never added went unnoticed")
except ValueError:
    pass
print("removing a document restores the tables bit for bit (exact forgetting); removing what was never added is refused: OK")

# ---- an overloaded table drops rare keys instead of returning phantom counts (the bug of the first version)
over = CountMemory(orders=(1, 2, 3), seed=4, pair_bits=11, total_bits=10)          # 2048 / 1024 cells for ~15 000 keys
text = rng.integers(0, 60, 20000)
over.ingest(text)
assert over.evicted_mass > 0
ctxs = [text[i:i + 3] for i in rng.integers(0, len(text) - 4, 150)]
sums = over.audit_normalization(ctxs, vocab=60)
unseen = over.audit_normalization([rng.integers(0, 60, 3) for _ in range(150)], vocab=60)
assert sums.max() <= 1.0 + 1e-9 and unseen.max() <= 1.0 + 1e-9, (sums.max(), unseen.max())   # by construction, not by luck
# the pre-fix behaviour for contrast: probabilities of an unseen context's next tokens must not sum to ~hundreds
print(f"overloaded tables ({over.evicted_mass:,} counts evicted): next-token probabilities of {len(ctxs)} seen contexts sum to at most "
      f"{sums.max():.3f}, of unseen contexts at most {unseen.max():.3f} (a valid distribution is <= 1): OK")

# ---- saturation is reported, not silent
sat = CountMemory(orders=(1,), seed=0, pair_bits=10, total_bits=10)
sat.ingest(np.array([1, 2] * 70000))
assert sat.saturated > 0 and sat.pairs[1].cnt.max() == 65535
print("a cell pushed past 65,535 saturates and is counted in .saturated: OK")

# ---- the memory predicts held-out text of the same source, and not when built from shuffled text
V, N = 40, 200000
T = rng.dirichlet(np.full(V, 0.05), V)            # a low-entropy Markov source
def sample(n, seed):
    r = np.random.default_rng(seed); x = np.empty(n, dtype=np.int64); x[0] = 0
    cum = T.cumsum(1)
    u = r.random(n)
    for i in range(1, n):
        x[i] = min(int(np.searchsorted(cum[x[i - 1]], u[i])), V - 1)
    return x
train, held = sample(N, 1), sample(20000, 2)
shuf = train.copy(); np.random.default_rng(3).shuffle(shuf)
X = held[:-1][: 39 * 512].reshape(-1, 512); Y = held[1:][: 39 * 512].reshape(-1, 512)
res = {}
for name, src in (("real", train), ("shuffled", shuf)):
    m = CountMemory(orders=(1, 2, 3), seed=9, pair_bits=22, total_bits=20); m.ingest(src)
    o, t, p = m.score_windows(X, Y)
    res[name] = float(np.log(np.maximum(p, 1e-9)).mean())
    assert o.shape == X.shape and (o > 0).mean() > 0.99
uniform = float(np.log(1 / V))
true_ent = float(-(T * np.log(T + 1e-300)).sum(1).mean())
assert res["real"] > uniform + 0.8 and res["real"] > res["shuffled"] + 0.8, (res, uniform)
print(f"on a Markov source: mean log p(true next token) real memory {res['real']:.2f}, shuffled-text memory "
      f"{res['shuffled']:.2f}, uniform {uniform:.2f}: the gain comes from token order: OK")

print("\nCount memory test passed.")
