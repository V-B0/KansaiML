"""hyperzip (.hzip): round trips, selection, deterministic batches with exact resume, and the budgeted decoder
(bombs, lying tables, truncation, random corruption) -- the stage-1 pass conditions of KANSAI_PROTOCOL.md 8.5."""

import os
import random
import struct
import sys
import tempfile
import tracemalloc
import zlib
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import hzip
from kansai.hzip import (HzipCorruptError, HzipError, HzipLimitError, HzipReader, HzipWriter, Limits,
                         write_tokens)

tmp = tempfile.TemporaryDirectory()
P = lambda name: os.path.join(tmp.name, name)


def expect(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


# ---------------------------------------------------------------------------------------------- round trip
text = (b"The quick brown fox jumps over the lazy dog. " * 400) + bytes(random.Random(1).randrange(256) for _ in range(5000))
h = bytes(range(32))
for codec in ("raw", "zlib", "xz"):
    path = P(f"text_{codec}.hzip")
    with HzipWriter(path, "bytes", h, codec) as w:
        w.add_chunk(text[:9000], quality=0.25, cluster=7, difficulty=1.5)
        w.add_chunk(text[9000:], quality=0.75, cluster=0, difficulty=0.5)
        w.add_chunk(b"")
    with HzipReader(path) as r:
        assert r.n_chunks == 3 and r.kind == hzip.KIND_BYTES and r.tokenizer_hash == h
        assert r.read_chunk(0) + r.read_chunk(1) + r.read_chunk(2) == text
        e = r.entries
        assert (e[0].quality, e[0].cluster, e[0].difficulty) == (0.25, 7, 1.5)
        assert (e[1].quality, e[1].cluster, e[1].difficulty) == (0.75, 0, 0.5)
        assert r.verify() == (len(text), r.total_comp)
        if codec != "raw":
            assert r.total_comp < len(text)
print("bytes round trip with raw, zlib and xz, metadata and empty chunks kept: OK")

toks = array("H", [(i * 7919) % 5000 for i in range(20000)])
for codec in ("raw", "zlib", "xz"):
    path = P(f"tok_{codec}.hzip")
    write_tokens(path, toks, chunk_tokens=3000, codec=codec, tokenizer_hash=h)
    with HzipReader(path) as r:
        assert r.n_chunks == 7
        back = array("H")
        for i in range(r.n_chunks):
            back.extend(r.read_tokens(i))
        assert back == toks
print("uint16 token round trip, 7 chunks, every codec: identical: OK")

# a file that does not exist under its final name until close; a failed write leaves nothing behind
try:
    with HzipWriter(P("failed.hzip"), "bytes") as w:
        w.add_chunk(b"abc")
        assert not os.path.exists(P("failed.hzip"))
        raise RuntimeError("boom")
except RuntimeError:
    pass
assert not os.path.exists(P("failed.hzip")) and not os.path.exists(P("failed.hzip.tmp"))
print("a failed write leaves no file behind: OK")

# ---------------------------------------------------------------------------------------------- selection
meta_path = P("meta.hzip")
chunks = [array("H", [i] * 100) for i in range(10)]        # chunk i holds 100 copies of token i
quality = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.0]
cluster = [1, 1, 1, 2, 2, 0, 0, 3, 0, 0]
difficulty = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
with HzipWriter(meta_path, "tokens", codec="zlib") as w:
    for i in range(10):
        w.add_tokens(chunks[i], quality=quality[i], cluster=cluster[i], difficulty=difficulty[i])
with HzipReader(meta_path) as r:
    q = r.select({"top_quality": 0.3, "order": "stored"})
    assert q == [0, 2, 4], q
    c = r.select({"max_per_cluster": 1, "order": "stored"})     # cluster 0 is "none": never limited
    assert c == [0, 4, 5, 6, 7, 8, 9], c      # best of cluster 1 is chunk 0, of cluster 2 is chunk 4
    assert r.select({"order": "easy_to_hard"}) == [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    a, b = r.select(seed=5, epoch=0), r.select(seed=5, epoch=0)
    assert a == b and sorted(a) == list(range(10))
    assert r.select(seed=5, epoch=1) != a and r.select(seed=6, epoch=0) != a
    assert r.select({"top_quality": 0.0001}, seed=1) == [0]       # never empty
    expect(ValueError, r.select, {"top_quality": 0})
    expect(ValueError, r.select, {"bogus": 1})
    expect(ValueError, r.select, {"order": "sideways"})
print("selection recipes (top quality, cluster cap, ordering) are deterministic and validated: OK")

# ---------------------------------------------------------------------------------------------- batches
big = array("H", [(i * 31 + 7) % 60000 for i in range(6000)])
bp = P("batches.hzip")
write_tokens(bp, big, chunk_tokens=1000, codec="xz")
L, B = 64, 4
with HzipReader(bp, cache_chunks=2) as r:
    spe = r.steps_per_epoch(L, B, {"order": "stored"})
    assert spe == (6000 // L) // B == 23
    for step in range(spe):                                    # stored order == slicing the raw array
        got = r.batch(step, L, B, {"order": "stored"})
        for b in range(B):
            lo = (step * B + b) * L
            assert got[b] == big[lo:lo + L], (step, b)
    assert r.batch(spe, L, B, {"order": "stored"}) == r.batch(0, L, B, {"order": "stored"})
print("training batches from a .hzip are the same tokens as slicing the raw array: OK")

write_tokens(bp, big, chunk_tokens=1000, codec="zlib", quality=[0.1, 0.9, 0.5, 0.3, 0.7, 0.2])
recipe = {"top_quality": 0.5, "order": "shuffle"}
with HzipReader(bp, cache_chunks=2) as r:
    spe = r.steps_per_epoch(L, B, recipe, seed=3)
    assert spe == (3000 // L) // B == 11
    full = [r.batch(s, L, B, recipe, seed=3) for s in range(3 * spe)]          # three epochs
    assert full[:spe] != full[spe:2 * spe]                                      # the next epoch reshuffles
    for start in (0, 1, spe - 1, spe, spe + 5, 2 * spe + 3):                    # resume anywhere, even mid-epoch
        with HzipReader(bp, cache_chunks=1) as r2:
            it = r2.batches(L, B, recipe, seed=3, start_step=start)
            for s in range(start, min(start + 6, len(full))):
                step, bt = next(it)
                assert step == s and bt == full[s], (start, s)
    with HzipReader(bp) as r3:
        assert [r3.batch(s, L, B, recipe, seed=3) for s in range(3 * spe)] == full   # a second reader agrees
    assert r.batch(0, L, B, recipe, seed=4) != full[0]
    kept = {t for bt in (r.batch(s, L, B, {"top_quality": 0.5, "order": "stored"}) for s in range(spe)) for seq in bt for t in seq}
    expected = {t for c in (1, 4, 2) for t in big[c * 1000:(c + 1) * 1000]}      # the three best-quality chunks
    assert kept <= expected, "selected batches contain tokens from chunks the recipe dropped"
print("batches are a pure function of (file, recipe, seed, step): exact resume at any step, across epochs: OK")

# ---------------------------------------------------------------------------------------------- limits
bomb_path = P("bomb.hzip")
with HzipWriter(bomb_path, "bytes", codec="xz", max_ratio=0, max_chunk=64 << 20) as w:
    w.add_chunk(bytes(32 << 20))                                # 32 MiB of zeros -> a few KB
size = os.path.getsize(bomb_path)
assert size < 20000, size
expect(HzipLimitError, HzipReader, bomb_path)                   # default reader caps the ratio at 200:1
expect(HzipLimitError, HzipReader, bomb_path, Limits(max_ratio=0, max_chunk=1 << 20))
expect(HzipLimitError, HzipReader, bomb_path, Limits(max_ratio=0, max_output=1 << 20))
with HzipReader(bomb_path, Limits(max_ratio=0)) as r:           # explicit opt-in reads it fine
    assert r.read_chunk(0) == bytes(32 << 20)
expect(HzipLimitError, HzipWriter(P("w.hzip"), "bytes", codec="xz").add_chunk, bytes(32 << 20))
expect(HzipLimitError, HzipWriter(P("w2.hzip"), "bytes", max_chunk=100).add_chunk, bytes(101))
print(f"a 32 MiB bomb stored in {size} bytes ({(32 << 20) // size}:1) is refused at open by default; "
      "the writer refuses to create one: OK")

# a table that understates the size: decoding is cut off at the declared size and refused, memory stays small
for codec in ("zlib", "xz"):
    lie_path = P(f"lie_{codec}.hzip")
    w = HzipWriter(lie_path, "bytes", codec=codec, max_ratio=0)
    w.add_chunk(bytes(48 << 20))
    e = list(w._entries[0])
    e[2] = 100                                                   # claim 100 bytes
    w._entries[0] = tuple(e)
    w.close()
    tracemalloc.start()
    with HzipReader(lie_path, Limits(max_ratio=0)) as r:
        expect(HzipCorruptError, r.read_chunk, 0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 16 << 20, f"{codec}: peak {peak} bytes while refusing a 48 MiB expansion"   # xz's own 8 MiB dictionary
print("a table that lies about the size (48 MiB behind a claim of 100 bytes) is refused with bounded memory: OK")

# an xz stream that asks for more decoder memory than the cap is refused (a hostile stream can ask for ~1.5 GB)
mem_path = P("mem.hzip")
write_tokens(mem_path, array("H", range(2000)), codec="xz")
saved = hzip._XZ_MEMLIMIT
hzip._XZ_MEMLIMIT = 1 << 20          # preset 6 needs an 8 MiB dictionary
try:
    with HzipReader(mem_path) as r:
        expect(HzipLimitError, r.read_chunk, 0)
finally:
    hzip._XZ_MEMLIMIT = saved
with HzipReader(mem_path) as r:
    assert len(r.read_tokens(0)) == 2000
print("an xz stream demanding more decoder memory than the cap is refused: OK")

# a file with more output than max_output
many = P("many.hzip")
write_tokens(many, array("H", range(1000)) * 4, chunk_tokens=1000, codec="raw")
expect(HzipLimitError, HzipReader, many, Limits(max_output=7000))
HzipReader(many, Limits(max_output=8000)).close()
print("total-output cap refuses at open: OK")

# ---------------------------------------------------------------------------------------------- bad files
good = open(P("tok_xz.hzip"), "rb").read()
bad_magic = b"XXXX" + good[4:]
for name, blob in (("empty", b""), ("short", good[:50]), ("magic", bad_magic), ("truncated", good[:-1]),
                   ("appended", good + b"\0"), ("header-only", good[:72])):
    open(P("bad.hzip"), "wb").write(blob)
    expect(HzipError, HzipReader, P("bad.hzip"))
print("empty, short, wrong-magic, truncated and padded files are refused: OK")


def fuzz(path, trials, seed):
    base = open(path, "rb").read()
    with HzipReader(path) as r:
        originals = [r.read_chunk(i) for i in range(r.n_chunks)]
    open(P("fuzz.hzip"), "wb").write(base)             # control: the unmodified file must pass through the same path
    with HzipReader(P("fuzz.hzip"), Limits(max_output=1 << 24)) as r:
        assert [r.read_chunk(i) for i in range(r.n_chunks)] == originals
    rng = random.Random(seed)
    refused = identical = 0
    for t in range(trials):
        blob = bytearray(base)
        kind = rng.randrange(4)
        if kind == 0:
            for _ in range(rng.randrange(1, 4)):
                blob[rng.randrange(len(blob))] ^= 1 << rng.randrange(8)
        elif kind == 1:
            blob = blob[:rng.randrange(len(blob))]
        elif kind == 2:
            blob += bytes(rng.randrange(256) for _ in range(rng.randrange(1, 40)))
        else:
            at = rng.randrange(len(blob) - 4)
            blob[at:at + 4] = bytes(rng.randrange(256) for _ in range(4))
        open(P("fuzz.hzip"), "wb").write(bytes(blob))
        try:
            with HzipReader(P("fuzz.hzip"), Limits(max_output=1 << 24)) as r:
                got = [r.read_chunk(i) for i in range(r.n_chunks)]
        except HzipError:
            refused += 1
            continue
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"trial {t} (mutation {kind}): unexpected {type(e).__name__}: {e}")
        assert got == originals, f"trial {t} (mutation {kind}): decoded different data without an error"
        identical += 1
    return refused, identical


mix = bytes(random.Random(9).randrange(256) for _ in range(3000)) + b"abcabcabd" * 800
for codec in ("zlib", "xz", "raw"):
    fp = P(f"fz_{codec}.hzip")
    with HzipWriter(fp, "bytes", codec=codec) as w:
        w.add_chunk(mix[:3000], quality=0.5, cluster=3)
        w.add_chunk(mix[3000:], quality=0.1, cluster=4, difficulty=2.0)
    refused, identical = fuzz(fp, 700, seed=len(codec))
    print(f"fuzz {codec}: unmodified control passes; 700 mutated files -> {refused} refused, {identical} decoded to exactly "
          "the original (never different data, never another exception): OK")

# ---------------------------------------------------------------------------------------------- command line
src = P("src.bin")
open(src, "wb").write(text * 3)
hzip.main(["pack", src, P("cli.hzip"), "--codec", "zlib", "--chunk-mb", "0.01"])
hzip.main(["info", P("cli.hzip")])
hzip.main(["verify", P("cli.hzip")])
with HzipReader(P("cli.hzip")) as r:
    assert b"".join(r.read_chunk(i) for i in range(r.n_chunks)) == text * 3
print("command line pack / info / verify: OK")

print("\nhyperzip test passed.")
