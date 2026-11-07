"""Knowledge files (python/kansai/knowledge.py): exact counts, pruning, a .hzip round trip through the budgeted reader,
refusal of foreign or corrupted files, valid probabilities, and a generator that reproduces its source's statistics."""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.hzip import HzipError
from kansai.knowledge import KnowledgeMemory

rng = np.random.default_rng(0)
tmp = tempfile.TemporaryDirectory()
P = lambda n: os.path.join(tmp.name, n)
H1, H2 = bytes(range(32)), bytes(range(2, 34))

# ---- exact counts against a dictionary (m = 1, every continuation kept)
V = 25
text = rng.integers(0, V, 6000).astype(np.uint16)
km = KnowledgeMemory.from_tokens(text, orders=(1, 2, 3), K=255, m=1, seed=4, vocab=V)
pair, tot = {}, {}
for k in (1, 2, 3):
    for i in range(k - 1, len(text) - 1):
        c = tuple(int(x) for x in text[i - k + 1:i + 1]); y = int(text[i + 1])
        pair[(k, c, y)] = pair.get((k, c, y), 0) + 1; tot[(k, c)] = tot.get((k, c), 0) + 1
bad = 0
for _ in range(500):
    ctx3 = tuple(int(x) for x in rng.integers(0, V, 3)); y = int(rng.integers(0, V))
    o, t, p = km.features(np.array([ctx3]), np.array([y]))
    ref_o, ref_p, ref_t = 0, 0.0, 0
    for k in (1, 2, 3):
        c = ctx3[-k:]
        if tot.get((k, c), 0):
            ref_o, ref_t, ref_p = k, tot[(k, c)], pair.get((k, c, y), 0) / tot[(k, c)]
    bad += not (int(o[0]) == ref_o and int(t[0]) == ref_t and abs(p[0] - ref_p) < 1e-12)
assert bad == 0, bad
print("exact counts: 500 random queries match a dictionary reference exactly (order used, total, probability): OK")

# ---- pruning: contexts below m are dropped, only the K most frequent continuations are kept
kp = KnowledgeMemory.from_tokens(text, orders=(1, 2), K=2, m=3, seed=4, vocab=V)
for (k, c), n in list(tot.items())[:400]:
    if k not in (1, 2):
        continue
    o, t, _ = kp.features(np.array([c]), np.array([0]))
    stored = int(o[0]) == k and int(t[0]) == n
    assert stored == (n >= 3), (k, c, n)
    if n >= 3:
        conts = sorted(((pair.get((k, c, y), 0), -y) for y in range(V) if pair.get((k, c, y), 0)), reverse=True)
        top = [-yy for _, yy in conts[:2]]
        for y in range(V):
            _, _, p = kp.features(np.array([c]), np.array([y]))
            expect = pair.get((k, c, y), 0) / n if y in top else 0.0
            assert abs(p[0] - expect) < 1e-12, (k, c, y, p[0], expect)
print("pruning: contexts seen fewer than m times are absent; exactly the K most frequent continuations are kept: OK")

# ---- a .hzip round trip, and refusals
km.tokenizer_hash = H1
km.save(P("k.hzip"))
kl = KnowledgeMemory.load(P("k.hzip"), expected_tokenizer=H1)
X = rng.integers(0, V, (2000, 3)); Y = rng.integers(0, V, 2000)
for a, b in zip(km.features(X, Y), kl.features(X, Y)):
    assert np.array_equal(a, b)
assert km.stats() == kl.stats() and np.array_equal(km.unigram, kl.unigram)
print(f"save -> load through the budgeted hyperzip reader gives identical answers ({os.path.getsize(P('k.hzip')):,} bytes): OK")
# many chunks per order (the real files have up to 56 chunks per order); a loader bug once corrupted every key after the
# first chunk, and this test, with one context per chunk at most 37, would have caught it
km.save(P("k_many.hzip"), contexts_per_chunk=37)
km_many = KnowledgeMemory.load(P("k_many.hzip"))
for k in km.orders:
    assert np.array_equal(km.tables[k]["keys"], km_many.tables[k]["keys"]), k
for a, b in zip(km.features(X, Y), km_many.features(X, Y)):
    assert np.array_equal(a, b)
print(f"a file split into many chunks per order (37 contexts each) loads back with identical keys and answers: OK")
try:
    KnowledgeMemory.load(P("k.hzip"), expected_tokenizer=H2); raise SystemExit("a file for another tokenizer was accepted")
except HzipError:
    pass
raw = bytearray(open(P("k.hzip"), "rb").read()); raw[len(raw) // 2] ^= 0x04
open(P("bad.hzip"), "wb").write(bytes(raw))
try:
    KnowledgeMemory.load(P("bad.hzip")); raise SystemExit("a corrupted knowledge file was accepted")
except HzipError:
    pass
print("a knowledge file for another tokenizer, and one with a flipped byte, are refused: OK")

# ---- probabilities are valid sub-distributions, with and without back-off
kb = KnowledgeMemory.from_tokens(text, orders=(1, 2, 3), K=3, m=2, seed=4, vocab=V)
ctxs = [text[i:i + 3] for i in rng.integers(0, len(text) - 4, 80)] + [rng.integers(0, V, 3) for _ in range(40)]
for back in (False, True):
    s = kb.audit_normalization(ctxs, V, backoff=back)
    assert s.max() <= 1 + 1e-12, (back, s.max())
print(f"vocabulary sums of p are at most 1 for 120 contexts, without back-off (max {kb.audit_normalization(ctxs, V).max():.3f}) "
      f"and with back-off (max {kb.audit_normalization(ctxs, V, backoff=True).max():.3f}): OK")

# ---- the generator: deterministic, budgeted, and faithful to its source
Vm = 20
T = rng.dirichlet(np.full(Vm, 0.3), Vm)
cum = T.cumsum(1)
src = np.empty(300000, np.int64); src[0] = 0; u = rng.random(len(src))
for i in range(1, len(src)):
    src[i] = min(int(np.searchsorted(cum[src[i - 1]], u[i])), Vm - 1)
kg = KnowledgeMemory.from_tokens(src.astype(np.uint16), orders=(1, 2, 3), K=Vm, m=1, seed=1, vocab=Vm)
g1 = kg.generate(200000, streams=500, seed=7)
g2 = kg.generate(200000, streams=500, seed=7)
assert np.array_equal(g1, g2) and not np.array_equal(g1, kg.generate(200000, streams=500, seed=8))
try:
    kg.generate(10_000, streams=10, max_tokens=5_000); raise SystemExit("the budget was not enforced")
except ValueError:
    pass
emp = np.zeros((Vm, Vm))
for row in g1:
    np.add.at(emp, (row[:-1].astype(np.int64), row[1:].astype(np.int64)), 1)
freq = emp.sum(1)
emp = emp / np.maximum(freq[:, None], 1)
dev = np.abs(emp - T)[freq > 2000].max()
assert dev < 0.05, dev
print(f"generator: identical for the same seed, refuses requests above its budget, and the sampled text's transition "
      f"probabilities match the source's within {dev:.3f}: OK")

# ---- the bounded-memory, on-disk builder gives exactly the in-RAM result
from kansai.hzip import write_pack
docs = [rng.integers(0, V, int(rng.integers(5, 900))).astype(np.uint16) for _ in range(40)]
write_pack(P("docs.hzip"), docs, H1)
ref = KnowledgeMemory.from_documents(docs, orders=(1, 2, 3, 4), K=4, m=2, seed=9, tokenizer_hash=H1, vocab=V)
ref.save(P("ref.hzip"))
for nb in (1, 16, 64):
    ext = KnowledgeMemory.from_hzip_pack(P("docs.hzip"), os.path.join(tmp.name, f"t{nb}"), expected_tokenizer=H1, orders=(1, 2, 3, 4),
                                         K=4, m=2, seed=9, vocab=V, buckets=nb, buffer_keys=1000)
    ext.save(P(f"ext{nb}.hzip"))
    assert open(P(f"ext{nb}.hzip"), "rb").read() == open(P("ref.hzip"), "rb").read(), nb
    assert not os.listdir(os.path.join(tmp.name, f"t{nb}")), "temporary bucket files were left behind"
for nb in (1, 8):
    st = KnowledgeMemory.from_hzip_pack(P("docs.hzip"), os.path.join(tmp.name, f"s{nb}"), expected_tokenizer=H1, out_path=P(f"str{nb}.hzip"),
                                        orders=(1, 2, 3, 4), K=4, m=2, seed=9, vocab=V, buckets=nb, buffer_keys=500, contexts_per_chunk=29)
    got = KnowledgeMemory.load(P(f"str{nb}.hzip"), expected_tokenizer=H1)
    for k in ref.orders:
        for f in ("keys", "totals", "lens", "tok", "cnt"):
            assert np.array_equal(ref.tables[k][f], got.tables[k][f]), (nb, k, f)
    assert np.array_equal(ref.unigram, got.unigram) and st["contexts"] == {k: len(ref.tables[k]["keys"]) for k in ref.orders}
from kansai.hzip import HzipReader
st = KnowledgeMemory.from_hzip_pack(P("docs.hzip"), os.path.join(tmp.name, "s_rows"), expected_tokenizer=H1, out_path=P("str_rows.hzip"),
                                    orders=(1, 2, 3, 4), K=4, m=2, seed=9, vocab=V, buckets=8, buffer_keys=500, contexts_per_chunk=29, rows_per_chunk=40)
ref.save(P("ref_rows.hzip"), contexts_per_chunk=29, rows_per_chunk=40)
with HzipReader(P("str_rows.hzip")) as r1, HzipReader(P("ref_rows.hzip")) as r2:
    assert r1.n_chunks == r2.n_chunks and all(r1.read_chunk(i) == r2.read_chunk(i) for i in range(1, r1.n_chunks))
    assert max(e.raw_size for e in r1.entries[2:]) <= 13 * 29 + 6 * 40 + 8
print("the streaming builder (output written bucket by bucket into the file, small chunks) loads back to exactly the in-RAM tables, "
      "and with a cap on continuations per chunk it writes exactly the same chunks as save(): OK")
one = KnowledgeMemory.from_documents([text], orders=(1, 2, 3), K=255, m=1, seed=4, vocab=V)
for a_, b_ in zip(one.features(X, Y), km.features(X, Y)):
    assert np.array_equal(a_, b_)
print("the on-disk bucketed builder (1, 16 and 64 buckets, a small buffer) writes a file byte-identical to the in-RAM build, "
      "cleans up its temporary files, and a one-document build equals the stream build: OK")

print("\nKnowledge file test passed.")
