"""Knowledge packs (python/kansai/hzip.py write_pack + CountMemory.ingest_hzip): a pack is a .hzip whose chunks are
documents; the count memory ingests from it, removes one document exactly, composes packs exactly, and the loader
refuses a pack for another tokenizer or a corrupted one."""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai.countmemory import CountMemory
from kansai.hzip import HzipError, HzipReader, require_tokenizer, write_pack

ROOMY = dict(pair_bits=22, total_bits=22)
rng = np.random.default_rng(3)
tmp = tempfile.TemporaryDirectory()
P = lambda n: os.path.join(tmp.name, n)
H1, H2 = bytes(range(32)), bytes(range(1, 33))
docs_x = [rng.integers(0, 40, 300).astype(np.uint16) for _ in range(5)]
docs_y = [rng.integers(0, 40, 250).astype(np.uint16) for _ in range(4)]
write_pack(P("x.hzip"), docs_x, H1)
write_pack(P("y.hzip"), docs_y, H1)
write_pack(P("xy.hzip"), docs_x + docs_y, H1)


def clean(build, seeds=range(1, 40)):
    for sd in seeds:
        r = build(sd)
        if all(m.evicted_mass == 0 for m in r):
            return sd, r
    raise AssertionError("no hash seed gave an eviction-free run")


def mem(sd):
    return CountMemory(orders=(1, 2, 3), seed=sd, **ROOMY)


def build(sd):
    # 1. ingest from the pack == ingesting each document directly
    a = mem(sd)
    with HzipReader(P("x.hzip")) as r:
        assert a.ingest_hzip(r, expected_tokenizer=H1) == 5
    b = mem(sd)
    for d in docs_x:
        b.ingest(d.astype(np.int64))
    # 2. composing two packs == one pack with all the documents
    c = mem(sd)
    with HzipReader(P("x.hzip")) as r:
        c.ingest_hzip(r)
    with HzipReader(P("y.hzip")) as r:
        c.ingest_hzip(r)
    d = mem(sd)
    with HzipReader(P("xy.hzip")) as r:
        d.ingest_hzip(r)
    # 3. removing one document (chunk 2 of x) == building without it
    e = mem(sd)
    with HzipReader(P("x.hzip")) as r:
        e.ingest_hzip(r)
        e.ingest_hzip(r, chunks=[2], sign=-1)
    f = mem(sd)
    with HzipReader(P("x.hzip")) as r:
        f.ingest_hzip(r, chunks=[0, 1, 3, 4])
    return a, b, c, d, e, f


sd, (a, b, c, d, e, f) = clean(build)
assert a.snapshot_digest() == b.snapshot_digest()
print("ingesting from a .hzip pack is byte-identical to ingesting its documents directly: OK")
assert c.snapshot_digest() == d.snapshot_digest()
print("pack X + pack Y is byte-identical to the pack with all the documents: OK")
assert e.snapshot_digest() == f.snapshot_digest() and e.snapshot_digest() != a.snapshot_digest()
print("removing document 2 by re-reading its chunk gives exactly the memory built without it: OK")

# a pack for another tokenizer is refused; a corrupted pack is refused
with HzipReader(P("x.hzip")) as r:
    try:
        require_tokenizer(r, H2); raise SystemExit("a pack for another tokenizer was accepted")
    except HzipError:
        pass
    try:
        mem(1).ingest_hzip(r, expected_tokenizer=H2); raise SystemExit("ingest accepted the wrong tokenizer")
    except HzipError:
        pass
raw = bytearray(open(P("x.hzip"), "rb").read())
raw[len(raw) // 3] ^= 0x10
open(P("bad.hzip"), "wb").write(bytes(raw))
try:
    with HzipReader(P("bad.hzip")) as r:
        mem(1).ingest_hzip(r)
    raise SystemExit("a corrupted pack was ingested")
except HzipError:
    pass
print("a pack for another tokenizer and a pack with a flipped byte are both refused: OK")

# non-strict removal removes what is there and reports the rest
m = mem(5)
m.ingest(docs_x[0].astype(np.int64))
m.ingest(docs_y[0].astype(np.int64), sign=-1, strict=False)           # never added: removes nothing it cannot find
assert m.missing_mass > 0
print(f"non-strict removal of text that was not (fully) there reports {m.missing_mass} missing counts instead of failing: OK")

print("\nKnowledge pack test passed.")
