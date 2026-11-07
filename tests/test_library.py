"""Libraries (python/kansai/library.py): exact text back, BM25 equal to a slow reference, many index groups, stable bytes,
and refusal of corrupted or foreign files."""

import collections
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.hzip import HzipError, HzipWriter
from kansai.library import B, K1, Library, build, split_passages, terms_of

rng = np.random.default_rng(0)
tmp = tempfile.TemporaryDirectory()
P = lambda n: os.path.join(tmp.name, n)
words = [f"w{i}" for i in range(4000)] + ["Ångström", "東京", "x_y", "Zebra"]
weights = 1 / np.arange(1, len(words) + 1)
weights /= weights.sum()


def text(n):
    seps = rng.choice([" ", "  ", "\n", " , "], n, p=[0.8, 0.05, 0.05, 0.1])
    return "".join(words[i] + s for i, s in zip(rng.choice(len(words), n, p=weights), seps))


docs = [(f"Title {i} w{i}", text(int(rng.integers(1, 900)))) for i in range(150)]
docs.append(("Empty", ""))

for t in ("", "  a  b\n", "one", "a " * 500):
    assert "".join(split_passages(t, 7)) == t

m = build(P("a.hzip"), docs, words=40, per_block=8, group_postings=500, group_terms=64)
assert m["passages"] == sum(len(split_passages(t, 40)) for _, t in docs)
assert len(m["heads"]) > 5, "the test should span several index groups"
with Library(P("a.hzip")) as lib:
    for d, (title, t) in enumerate(docs):
        assert lib.document(d) == t and lib.titles[d] == title

    # the same ranking from a slow reference
    passages = [(d, p) for d, (_, t) in enumerate(docs) for p in split_passages(t, 40)]
    counts = [collections.Counter(terms_of(p)) + collections.Counter(terms_of(docs[d][0])) for d, p in passages]
    lengths = [sum(c.values()) for c in counts]
    mean = sum(lengths) / len(lengths)
    df = collections.Counter(t for c in counts for t in c)
    assert m["terms"] == len(df) and m["postings"] == sum(len(c) for c in counts)

    def slow(query, k):
        out = []
        for i, c in enumerate(counts):
            s = 0.0
            for t in set(terms_of(query)):
                if t in c:
                    tf = min(c[t], 255)
                    idf = math.log(1 + (len(counts) - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths[i] / mean))
            if s > 0:
                out.append((s, i))
        return sorted(out, key=lambda a: (-a[0], a[1]))[:k]

    for q in ["w5 w77 Zebra", "ångström 東京", "x_y", "title 3", "w1", "w3999 w2 w9 w100"]:
        got, want = lib.search(q, 5), slow(q, 5)
        assert [h.passage for h in got] == [i for _, i in want], q
        assert all(abs(h.score - s) < 1e-3 * s for h, (s, _) in zip(got, want)), q
        for h in got:
            assert h.text == passages[h.passage][1] and h.title == docs[h.document][0]
    assert lib.search("nosuchterm", 5) == [] and lib.search("", 5) == []
    lib.reader.verify()

# the same input gives the same bytes
build(P("b.hzip"), docs, words=40, per_block=8, group_postings=500, group_terms=64)
assert open(P("a.hzip"), "rb").read() == open(P("b.hzip"), "rb").read()

# corruption is refused, and a plain .hzip isn't a library
raw = bytearray(open(P("a.hzip"), "rb").read())
raw[200] ^= 1
open(P("c.hzip"), "wb").write(raw)
with Library(P("c.hzip")) as lib:
    try:
        lib.passage(0)
        raise AssertionError("corrupted passage was read")
    except HzipError:
        pass
with HzipWriter(P("d.hzip"), kind="bytes") as w:
    w.add_chunk(b'{"format": "something else"}')
try:
    Library(P("d.hzip"))
    raise AssertionError("foreign file was accepted")
except HzipError:
    pass
print("test_library: OK")
