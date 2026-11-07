"""hyperzip tools (python/kansai/hzip.py): unpack / cat / ls give the data back byte-identical; packing with N worker
threads gives a byte-identical file for every N; merge copies chunks without recompressing and never loosens a cap;
the digest depends on the content only and matches its documented layout; a multi-file dataset gives the same
recipes, batches, slices and digest as one file holding the same chunks; slicing by position decodes only the chunks
it touches; pack-text keeps documents whole. Every command that reads refuses a corrupted, lying or oversized input."""

import contextlib
import hashlib
import io
import json
import os
import random
import shutil
import struct
import sys
import tempfile
import time
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import hzip
from kansai.hzip import (HzipCorruptError, HzipDataset, HzipError, HzipLimitError, HzipReader, HzipWriter, Limits,
                         digest, iter_documents, merge, pack_text, unpack, write_tokens)

tmp = tempfile.TemporaryDirectory()
P = lambda *names: os.path.join(tmp.name, *names)


def expect(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


def cli(*argv):
    """hzip.main(argv) with stdout captured as bytes: (exit status, stdout, stderr)."""
    buf, err = io.BytesIO(), io.StringIO()
    out = io.TextIOWrapper(buf, write_through=True)
    saved, code = sys.stdout, 0
    sys.stdout = out
    try:
        with contextlib.redirect_stderr(err):
            hzip.main(list(argv))
    except SystemExit as e:
        code = e.code
    finally:
        sys.stdout = saved
    data = buf.getvalue()
    out.detach()
    return code, data, err.getvalue()


def flip_payload(path, chunk):
    """Flip one bit in the middle of a chunk's stored payload; header and table stay valid."""
    with HzipReader(path, Limits(max_ratio=0)) as r:
        e = r.entries[chunk]
    blob = bytearray(open(path, "rb").read())
    blob[e.offset + e.comp_size // 2] ^= 0x10
    open(path, "wb").write(bytes(blob))


def lying(path, kind="bytes", tokenizer_hash=b"\0" * 32):
    """A file whose table claims 100 bytes for a chunk that decodes to 1 MiB (readable at open, refused at decode)."""
    w = HzipWriter(path, kind, tokenizer_hash, codec="zlib", max_ratio=0)
    w.add_chunk(bytes(1 << 20))
    e = list(w._entries[0])
    e[2] = 100
    w._entries[0] = tuple(e)
    w.close()


def bomb(path, kind="bytes", tokenizer_hash=b"\0" * 32):
    """4 MiB of zeros in ~4 KB: above the default reader's 200:1, so refused at open."""
    with HzipWriter(path, kind, tokenizer_hash, codec="zlib", max_ratio=0) as w:
        w.add_chunk(bytes(4 << 20))


def gone(*paths):
    return not any(os.path.exists(p) or os.path.exists(p + ".tmp") for p in paths)


rng = random.Random(7)
words = [bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randrange(2, 9))) for _ in range(400)]
text = b" ".join(rng.choice(words) for _ in range(120000))       # ~650 KB of compressible text
noise = rng.randbytes(250000)                                    # incompressible: stored raw
H = bytes(range(32))

# ---------------------------------------------------------------------------------------------- unpack, cat, ls
data = text + noise + text[:5001]
open(P("src.bin"), "wb").write(data)
assert cli("pack", P("src.bin"), P("src.hzip"), "--codec", "xz", "--chunk-mb", "0.1", "--workers", "3")[0] == 0
with HzipReader(P("src.hzip")) as r:
    n_src = r.n_chunks
    assert "raw" in {hzip.CODEC_NAMES[e.codec] for e in r.entries}            # the noise went in plainly
code, out, _ = cli("unpack", P("src.hzip"), P("back.bin"))
assert code == 0 and open(P("back.bin"), "rb").read() == data
assert cli("cat", P("src.hzip"))[1] == data
assert cli("unpack", P("src.hzip"), "-")[1] == data
toks = array("H", [(i * 7919 + i // 13) % 50000 for i in range(30000)])
open(P("tok.bin"), "wb").write(hzip._token_bytes(toks))
cli("pack", P("tok.bin"), P("tok.hzip"), "--tokens", "--tokenizer-hash", H.hex(), "--chunk-mb", "0.01")
cli("unpack", P("tok.hzip"), P("tok_back.bin"))
assert open(P("tok_back.bin"), "rb").read() == open(P("tok.bin"), "rb").read()
open(P("empty.bin"), "wb").close()
cli("pack", P("empty.bin"), P("empty.hzip"))
cli("unpack", P("empty.hzip"), P("empty_back.bin"))
assert open(P("empty_back.bin"), "rb").read() == b""
print(f"pack -> unpack / cat / unpack - is byte-identical for bytes ({len(data):,} B, {n_src} chunks, xz + raw), "
      "uint16 tokens and an empty file: OK")

with HzipWriter(P("meta.hzip"), "bytes", codec="zlib") as w:
    w.add_chunk(text[:9000], quality=0.25, cluster=7, difficulty=1.5)
    w.add_chunk(noise[:500], quality=-2.0, cluster=0, difficulty=0.0)
code, out, _ = cli("ls", P("meta.hzip"))
lines = out.decode().splitlines()
with HzipReader(P("meta.hzip")) as r:
    e0, e1 = r.entries
assert code == 0 and len(lines) == 3 and lines[0].split() == ["chunk", "raw", "stored", "codec", "quality", "cluster", "difficulty"]
assert lines[1].split() == ["0", "9000", str(e0.comp_size), "zlib", "0.25", "7", "1.5"], lines[1]
assert lines[2].split() == ["1", "500", "500", "raw", "-2", "0", "0"], lines[2]
print("ls lists index, raw and stored size, codec, quality, cluster, difficulty per chunk: OK")

shutil.copy(P("src.hzip"), P("bad.hzip"))
flip_payload(P("bad.hzip"), 1)
expect(HzipCorruptError, unpack, P("bad.hzip"), P("out.bin"))
assert gone(P("out.bin")), "a refused unpack left an output file"
open(P("keep.bin"), "wb").write(b"old")
expect(HzipCorruptError, unpack, P("bad.hzip"), P("keep.bin"))
assert open(P("keep.bin"), "rb").read() == b"old"
code, out, err = cli("unpack", P("bad.hzip"), P("out.bin"))
assert code == 1 and ("checksum" in err or "codec" in err), err
assert gone(P("out.bin"))
code, out, err = cli("cat", P("bad.hzip"))
with HzipReader(P("src.hzip")) as r:
    first = r.read_chunk(0)
assert code == 1 and out == first, "cat must stop at the bad chunk, after writing only checked chunks"
lying(P("lie.hzip"))
expect(HzipCorruptError, unpack, P("lie.hzip"), P("out.bin"))
bomb(P("bomb.hzip"))
expect(HzipLimitError, unpack, P("bomb.hzip"), P("out.bin"))
assert gone(P("out.bin"))
assert cli("cat", P("bomb.hzip"))[:2] == (1, b"") and cli("cat", P("lie.hzip"))[:2] == (1, b"")
blob = bytearray(open(P("meta.hzip"), "rb").read())
blob[-10] ^= 1                                                       # inside the table
open(P("badtable.hzip"), "wb").write(bytes(blob))
assert cli("ls", P("badtable.hzip"))[0] == 1
print("unpack / cat / ls refuse a flipped payload byte, a lying table, a bomb and a bad table (exit status 1); a refused "
      "unpack leaves no file and keeps an existing one; cat writes only the checked chunks before the bad one: OK")

# ---------------------------------------------------------------------------------------------- parallel packing
items = [(text[i:i + 50000], {"quality": i / 1e6, "cluster": i % 7, "difficulty": -i / 1e5}) for i in range(0, len(text), 50000)]
items.insert(3, noise)                                               # stored raw
items.insert(5, b"")                                                 # empty
items.append((noise[:1000] + bytes(3000), {"codec": "zlib"}))        # a per-chunk codec
for codec in ("zlib", "xz"):
    with HzipWriter(P(f"serial_{codec}.hzip"), "bytes", H, codec) as w:   # the one-at-a-time path
        for it in items:
            data_, meta = it if isinstance(it, tuple) else (it, {})
            w.add_chunk(data_, **meta)
    ref = open(P(f"serial_{codec}.hzip"), "rb").read()
    for workers in (1, 2, 3, 8):
        with HzipWriter(P(f"par_{codec}.hzip"), "bytes", H, codec) as w:
            w.add_chunks(iter(items), workers=workers)
        assert open(P(f"par_{codec}.hzip"), "rb").read() == ref, (codec, workers)


def reused(n, size):
    buf = bytearray(size)                    # the caller overwrites one buffer for every chunk
    for k in range(n):
        buf[:] = text[k * size:(k + 1) * size]
        yield buf


for workers in (1, 4):
    with HzipWriter(P(f"reuse_{workers}.hzip"), "bytes", codec="zlib") as w:
        w.add_chunks(reused(12, 20000), workers=workers)
assert open(P("reuse_1.hzip"), "rb").read() == open(P("reuse_4.hzip"), "rb").read()
write_tokens(P("wt1.hzip"), toks, chunk_tokens=2000, codec="xz", quality=[k / 15 for k in range(15)])
write_tokens(P("wt3.hzip"), toks, chunk_tokens=2000, codec="xz", quality=[k / 15 for k in range(15)], workers=3)
assert open(P("wt1.hzip"), "rb").read() == open(P("wt3.hzip"), "rb").read()

big = (text * 4)[:2_500_000]
open(P("big.bin"), "wb").write(big)
times = {}
for workers in (1, 4):
    t0 = time.perf_counter()
    assert cli("pack", P("big.bin"), P(f"big_{workers}.hzip"), "--chunk-mb", "0.25", "--workers", str(workers))[0] == 0
    times[workers] = time.perf_counter() - t0
assert open(P("big_1.hzip"), "rb").read() == open(P("big_4.hzip"), "rb").read()
print(f"add_chunks with 1, 2, 3, 8 workers (zlib, xz, raw fallback, empty and per-codec chunks), a reused buffer, "
      f"write_tokens and the pack command: byte-identical files; xz pack of {len(big) / 1e6:.1f} MB in 10 chunks "
      f"{times[1]:.2f} s with 1 worker, {times[4]:.2f} s with 4: OK")

def pack_list(path, chunks, workers, **kw):
    with HzipWriter(path, "bytes", **kw) as w:
        w.add_chunks(chunks, workers=workers)


e = expect(HzipLimitError, pack_list, P("cap.hzip"), [text[:50000]] * 5 + [text[:70000]] + [text[:50000]] * 5, 4,
           max_chunk=60000)
assert "max_chunk" in str(e) and gone(P("cap.hzip"))
e = expect(HzipLimitError, pack_list, P("cap.hzip"), [text[:50000]] * 5 + [bytes(1 << 20)] + [text[:50000]] * 5, 4,
           codec="zlib")
assert "max_ratio" in str(e) and gone(P("cap.hzip"))
for workers in (1, 4):      # chunk 1 is a 1000:1 bomb (refused once compressed), chunk 2 too big (refused on sight)
    e = expect(HzipLimitError, pack_list, P("cap.hzip"), [text[:1000], bytes(1 << 20), (text * 5)[:3 << 20]], workers,
               codec="zlib", max_chunk=2 << 20)
    assert "max_ratio" in str(e) and gone(P("cap.hzip")), "the earlier chunk's error must come first, as in serial packing"
print("parallel packing refuses an oversized chunk and a bomb, reports the earliest error first and leaves no file: OK")

# ---------------------------------------------------------------------------------------------- merge and digest
N = 30
q = [round(rng.random(), 3) for _ in range(N)]
cl = [rng.randrange(1, 6) for _ in range(N)]
df = [rng.random() * 10 for _ in range(N)]
write_tokens(P("all.hzip"), toks, chunk_tokens=1000, codec="zlib", tokenizer_hash=H, quality=q, cluster=cl, difficulty=df)
cuts = [(0, 7), (7, 7), (7, 19), (19, 30)]                          # shard 1 is empty
codecs = ["xz", "raw", "zlib", "raw"]
caps = [{"max_ratio": 100}, {}, {"max_chunk": 1 << 20}, {"max_output": 10 << 20}]
os.makedirs(P("ds"))
shards = [P("ds", f"shard_{k:03d}.hzip") for k in range(len(cuts))]
for k, (a, b) in enumerate(cuts):
    write_tokens(shards[k], toks[a * 1000:b * 1000], chunk_tokens=1000, codec=codecs[k], tokenizer_hash=H,
                 quality=q[a:b], cluster=cl[a:b], difficulty=df[a:b], **caps[k])
open(P("ds", "notes.txt"), "w").write("not a shard")                # ignored by the directory reader

assert merge(shards, P("merged.hzip")) == N
with HzipReader(P("all.hzip")) as one, HzipReader(P("merged.hzip")) as mg:
    assert mg.tokenizer_hash == H and mg.kind == hzip.KIND_TOKENS
    assert [mg.read_chunk(i) for i in range(N)] == [one.read_chunk(i) for i in range(N)]
    meta = lambda r: [(e.raw_size, e.crc, e.quality, e.cluster, e.difficulty) for e in r.entries]
    assert meta(mg) == meta(one)
    stored = []
    for k, (a, b) in enumerate(cuts):
        with HzipReader(shards[k]) as s:
            raw = open(shards[k], "rb").read()
            stored += [(hzip.CODEC_NAMES[e.codec], raw[e.offset:e.offset + e.comp_size]) for e in s.entries]
    raw = open(P("merged.hzip"), "rb").read()
    assert [(hzip.CODEC_NAMES[e.codec], raw[e.offset:e.offset + e.comp_size]) for e in mg.entries] == stored
    head = hzip._HEADER_BODY.unpack(raw[:68])
    assert head[5:8] == (3 * (1 << 40) + (10 << 20), 100, 1 << 20), head[5:8]   # sum of totals, tightest ratio, chunk
print("merge copies every stored payload unchanged (xz, raw, zlib shards and an empty one), keeps metadata, takes the "
      "tightest ratio and chunk caps and the sum of the total caps: OK")

d_all = digest(P("all.hzip"))
assert digest(P("merged.hzip")) == d_all == digest(shards) == digest(P("ds"))
for codec in ("raw", "xz"):
    write_tokens(P(f"all_{codec}.hzip"), toks, chunk_tokens=1000, codec=codec, tokenizer_hash=H, quality=q, cluster=cl,
                 difficulty=df, max_ratio=1000, workers=2)
    assert digest(P(f"all_{codec}.hzip")) == d_all, codec


def reference_digest(kind, thash, chunks):
    """The digest exactly as documented in hzip.digest, computed independently."""
    h = hashlib.sha256(b"hzip-digest-1\0" + bytes([kind]) + thash)
    for raw_, qq, cc, dd in chunks:
        h.update(struct.pack("<QfIf", len(raw_), qq, cc, dd) + raw_)
    return h.hexdigest()


tb = hzip._token_bytes(toks)
assert d_all == reference_digest(1, H, [(tb[2000 * i:2000 * (i + 1)], q[i], cl[i], df[i]) for i in range(N)])
variants = {
    "chunked differently": lambda p: write_tokens(p, toks, chunk_tokens=1500, tokenizer_hash=H, codec="zlib"),
    "one quality changed": lambda p: write_tokens(p, toks, chunk_tokens=1000, tokenizer_hash=H, codec="zlib",
                                                  quality=[0.5] + q[1:], cluster=cl, difficulty=df),
    "other tokenizer": lambda p: write_tokens(p, toks, chunk_tokens=1000, codec="zlib", quality=q, cluster=cl, difficulty=df),
    "one token changed": lambda p: write_tokens(p, toks[:-1] + array("H", [toks[-1] ^ 1]), chunk_tokens=1000, codec="zlib",
                                                tokenizer_hash=H, quality=q, cluster=cl, difficulty=df),
}
seen = {d_all}
for name, make in variants.items():
    make(P("variant.hzip"))
    d = digest(P("variant.hzip"))
    assert d not in seen, name
    seen.add(d)
with HzipWriter(P("as_bytes.hzip"), "bytes", H, "zlib") as w:          # the same bytes, kind "bytes"
    for i in range(N):
        w.add_chunk(tb[2000 * i:2000 * (i + 1)], quality=q[i], cluster=cl[i], difficulty=df[i])
assert digest(P("as_bytes.hzip")) not in seen
assert digest(shards[::-1]) != d_all                                  # order is part of the content
code, out, _ = cli("digest", P("all.hzip"), P("ds"))
assert code == 0 and out.decode().splitlines() == [f"{d_all}  {P('all.hzip')}", f"{d_all}  {P('ds')}"]
assert cli("digest", "--as-one", *shards)[1].decode().split()[0] == d_all
print("digest: identical for zlib / xz / raw, other caps, parallel packing, a merge, shards and a directory; equals an "
      "independent computation of the documented layout; differs for other chunking, metadata, tokenizer, kind, "
      "order, or one token: OK")

# refusals: kinds, tokenizers, a chunk the tighter cap refuses, corruption, lies, bombs
e = expect(HzipError, merge, [P("all.hzip"), P("as_bytes.hzip")], P("m.hzip"))
assert "kind" in str(e)
write_tokens(P("other_tok.hzip"), toks[:2000], chunk_tokens=1000, codec="zlib")
e = expect(HzipError, merge, [P("all.hzip"), P("other_tok.hzip")], P("m.hzip"))
assert "tokenizer" in str(e)
with HzipWriter(P("small_chunks.hzip"), "bytes", codec="zlib", max_chunk=4000) as w:
    w.add_chunk(text[:4000])
with HzipWriter(P("large_chunk.hzip"), "bytes", codec="zlib") as w:
    w.add_chunk(text[:6000])
e = expect(HzipLimitError, merge, [P("small_chunks.hzip"), P("large_chunk.hzip")], P("m.hzip"))
assert "max_chunk" in str(e)
shutil.copytree(P("ds"), P("ds_bad"))
bad_shards = [P("ds_bad", os.path.basename(s)) for s in shards]
flip_payload(bad_shards[2], 3)
e = expect(HzipCorruptError, merge, bad_shards, P("m.hzip"))
assert bad_shards[2] in str(e), e
lying(P("lie_tok.hzip"), "tokens", H)
expect(HzipCorruptError, merge, [P("all.hzip"), P("lie_tok.hzip")], P("m.hzip"))
bomb(P("bomb_tok.hzip"), "tokens", H)
expect(HzipLimitError, merge, [P("all.hzip"), P("bomb_tok.hzip")], P("m.hzip"))
assert gone(P("m.hzip")), "a refused merge left an output file"
assert cli("merge", P("all.hzip"), bad_shards[2], "-o", P("m.hzip"))[0] == 1 and gone(P("m.hzip"))
assert cli("merge", *shards, "-o", P("m.hzip"))[0] == 0 and digest(P("m.hzip")) == d_all
expect(HzipCorruptError, digest, bad_shards)
expect(HzipCorruptError, digest, P("lie_tok.hzip"))
expect(HzipLimitError, digest, P("bomb_tok.hzip"))
assert cli("digest", bad_shards[2])[0] == 1 and cli("digest", P("ds_bad"))[0] == 1
print("merge refuses mixed kinds and tokenizers, a chunk above the tightest cap, a flipped byte (naming the file), a lying "
      "table and a bomb, leaving no output; digest refuses the same inputs; both commands exit with status 1: OK")

# ---------------------------------------------------------------------------------------------- datasets
L, B = 33, 5
recipes = [None, {"order": "stored"}, {"top_quality": 0.5, "order": "stored"}, {"max_per_cluster": 2, "order": "easy_to_hard"},
           {"top_quality": 0.7, "max_per_cluster": 3}]
with HzipReader(P("all.hzip")) as one, HzipDataset(shards) as ds, HzipDataset(P("ds"), max_open=1, cache_chunks=1) as dd:
    assert ds.paths == dd.paths == shards
    for src in (ds, dd):
        assert (src.n_chunks, src.total_raw, src.kind, src.tokenizer_hash) == (N, one.total_raw, one.kind, H)
        assert [e.index for e in src.entries] == list(range(N)) and meta(src) == meta(one)
    for recipe in recipes:
        for seed in (0, 9):
            spe = one.steps_per_epoch(L, B, recipe, seed)
            steps = range(2 * spe + 2 if recipe is None else spe + 2)          # across epoch boundaries
            want = [one.batch(s, L, B, recipe, seed) for s in steps]
            for src in (ds, dd):
                assert src.select(recipe, seed) == one.select(recipe, seed)
                assert src.steps_per_epoch(L, B, recipe, seed) == spe
                assert [src.batch(s, L, B, recipe, seed) for s in steps] == want, (recipe, seed)
    spe = one.steps_per_epoch(L, B, None, 9)
    with HzipDataset(P("ds"), max_open=1, cache_chunks=1) as fresh:              # resume mid-epoch, other reader
        it = fresh.batches(L, B, None, seed=9, start_step=spe - 2)
        for s in range(spe - 2, spe + 3):
            assert next(it) == (s, one.batch(s, L, B, None, 9))
    for a, b in [(0, 7000), (6990, 7010), (6999, 19001), (0, 30000), (18000, 18000), (29999, 30000)]:
        assert ds.tokens(a, b) == dd.tokens(a, b) == toks[a:b], (a, b)
    assert ds.read_range(13999, 38001) == tb[13999:38001]
    assert ds.digest() == d_all and ds.verify() == (one.total_raw, ds.total_comp)
print(f"a dataset of 4 shards (one empty; as a list and as a directory, with 1 file open at a time) gives the same "
      f"selection, steps per epoch and batches as one file for {len(recipes)} recipes x 2 seeds across epochs, resumes "
      "mid-epoch, and slices across shard boundaries identically: OK")

e = expect(HzipError, HzipDataset, [P("all.hzip"), P("as_bytes.hzip")])
assert "kind" in str(e)
e = expect(HzipError, HzipDataset, [P("all.hzip"), P("other_tok.hzip")])
assert "tokenizer" in str(e)
with HzipDataset(bad_shards) as bad:
    assert bad.tokens(0, 7000) == toks[:7000]                         # the good shards still read
    e = expect(HzipCorruptError, bad.read_chunk, 7 + 3)
    assert bad_shards[2] in str(e)
    expect(HzipCorruptError, lambda: [bad.batch(s, L, B, {"order": "stored"}) for s in range(bad.steps_per_epoch(L, B, {"order": "stored"}))])
    expect(HzipCorruptError, bad.verify)
blob = open(shards[3], "rb").read()
open(P("ds_bad", "shard_003.hzip"), "wb").write(blob[:-3])          # truncated
e = expect(HzipCorruptError, HzipDataset, P("ds_bad"))
assert "shard_003" in str(e)
with HzipDataset([P("all.hzip"), P("lie_tok.hzip")]) as lie_ds:
    expect(HzipCorruptError, lie_ds.read_chunk, N)                    # the lie is caught when the chunk is decoded
expect(HzipLimitError, HzipDataset, [P("all.hzip"), P("bomb_tok.hzip")])
total = os.path.getsize(P("tok.bin"))
HzipDataset(shards, Limits(max_output=total)).close()
e = expect(HzipLimitError, HzipDataset, shards, Limits(max_output=total - 2))   # each shard alone is under the cap
assert "total output" in str(e)
shutil.rmtree(P("ds_bad"))
shutil.copytree(P("ds"), P("ds_swap"))
swap = [P("ds_swap", os.path.basename(s)) for s in shards]
with HzipDataset(swap, max_open=1) as sw:
    assert sw.tokens(0, 10) == toks[:10]
    shutil.copy(P("all.hzip"), swap[2])                                # replaced by another valid file, same kind and hash
    assert sw.tokens(29000, 29010) == toks[29000:29010]               # shard 3, still unchanged
    e = expect(HzipCorruptError, sw.tokens, 8000, 8010)
    assert "changed since" in str(e)
os.makedirs(P("empty_dir"))
expect(HzipError, HzipDataset, P("empty_dir"))
expect(HzipError, HzipDataset, [])
print("the dataset reader refuses mixed kinds and tokenizers, a flipped byte (naming the shard; other shards still "
      "read), a truncated shard, a lying table, a bomb, a total above max_output when every shard is under it, a shard "
      "replaced after open, and an empty directory: OK")

# ---------------------------------------------------------------------------------------------- slicing by position
with HzipReader(P("all.hzip"), cache_chunks=2) as r:
    rs = random.Random(3)
    pairs = [(0, 0), (0, N * 1000), (999, 1001), (1000, 2000), (N * 1000, N * 1000)]
    pairs += [tuple(sorted((rs.randrange(N * 1000 + 1), rs.randrange(N * 1000 + 1)))) for _ in range(300)]
    for a, b in pairs:
        assert r.tokens(a, b) == toks[a:b], (a, b)
    loads, plain = [], r._load
    r._load = lambda i: (loads.append(i), plain(i))[1]
    r._cache.clear()
    r.tokens(1500, 2500)
    assert loads == [1, 2], loads
    r.tokens(1600, 2400)
    assert loads == [1, 2], "a cached chunk was decoded again"
    r.tokens(10000, 10010)
    assert loads == [1, 2, 10], loads
    for a, b in [(-1, 5), (5, 4), (0, N * 1000 + 1)]:
        expect(ValueError, r.tokens, a, b)
    expect(ValueError, r.read_range, 0, 2 * N * 1000 + 1)
pieces = [b"abc", b"", b"defg", b"", b"", b"h"]
with HzipWriter(P("gaps.hzip"), "bytes", codec="raw") as w:
    for piece in pieces:
        w.add_chunk(piece)
whole = b"".join(pieces)
with HzipReader(P("gaps.hzip")) as r:
    loads, plain = [], r._load
    r._load = lambda i: (loads.append(i), plain(i))[1]
    for a in range(len(whole) + 1):
        for b in range(a, len(whole) + 1):
            assert r.read_range(a, b) == whole[a:b], (a, b)
    assert set(loads) <= {0, 2, 5}, "an empty chunk was decoded"
    expect(HzipError, r.tokens, 0, 1)
with HzipReader(P("bad.hzip")) as r:
    size0 = r.entries[0].raw_size
    assert r.read_range(0, size0) == data[:size0]                     # does not touch the bad chunk
    expect(HzipCorruptError, r.read_range, size0 - 5, size0 + 5)
print("tokens(start, stop) / read_range equal slicing the raw data for 305 ranges and every range across empty chunks; "
      "only the chunks touched are decoded, cached ones are not decoded again; out-of-range is refused, not clipped; "
      "a range over a corrupted chunk is refused: OK")

# ---------------------------------------------------------------------------------------------- pack-text
docs_dir = P("docs")
files = {"a.txt": "first".encode(), os.path.join("b", "c", "z.txt"): b"deep " * 1000, os.path.join("b", "y.txt"): b"",
         "m.txt": "unicode: héllo wörld ✓\n\nwith a blank line\n".encode(), "skip.md": b"not a .txt"}
for name, body in files.items():
    os.makedirs(os.path.dirname(os.path.join(docs_dir, name)), exist_ok=True)
    open(os.path.join(docs_dir, name), "wb").write(body)
want_docs = [files[n] for n in sorted(n for n in files if n.endswith(".txt"))]
assert pack_text(docs_dir, P("docs.hzip"), chunk_bytes=3000) == (4, 3)
assert list(iter_documents(P("docs.hzip"))) == want_docs
with HzipReader(P("docs.hzip")) as r:
    sizes = [e.raw_size for e in r.entries]
    assert 5001 in sizes and all(r.read_chunk(i).endswith(b"\0") for i in range(r.n_chunks))   # a long one alone
lines = [json.dumps({"id": i, "text": f"doc {i} " + "éx" * (i % 37)}, ensure_ascii=i % 2 == 0) for i in range(200)]
lines.insert(50, "   ")
open(P("docs.jsonl"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
want_json = [json.loads(s)["text"].encode() for s in lines if s.strip()]
n_docs, n_chunks = pack_text(P("docs.jsonl"), P("json.hzip"), chunk_bytes=1000, codec="zlib")
assert n_docs == 200 and list(iter_documents(P("json.hzip"))) == want_json
with HzipReader(P("json.hzip")) as r:
    chunks = [r.read_chunk(i) for i in range(r.n_chunks)]
for c, nxt in zip(chunks, chunks[1:]):                                # full: the next document would not have fit
    assert len(c) <= 1000 and len(c) + nxt.index(b"\0") + 1 > 1000
pack_text(P("docs.jsonl"), P("json3.hzip"), chunk_bytes=1000, codec="zlib", workers=3)
assert open(P("json.hzip"), "rb").read() == open(P("json3.hzip"), "rb").read()
code, out, _ = cli("pack-text", docs_dir, P("docs_cli.hzip"), "--chunk-mb", "0.003")
assert code == 0 and cli("cat", P("docs_cli.hzip"))[1] == b"".join(d + b"\0" for d in want_docs)
print(f"pack-text: {len(want_docs)} .txt files (nested, unicode, empty, one longer than a chunk) and {n_docs} .jsonl "
      f"documents in {n_chunks} chunks come back exactly, each whole within a chunk, chunks filled; the same file "
      "with 3 workers and from the command line: OK")

for bad_line, msg in [('{"text": "a\\u0000b"}', "separator"), ('{"body": "x"}', "no string field"),
                      ('{"text": 5}', "no string field"), ("{not json", "not JSON"), ("[1, 2]", "no string field")]:
    open(P("bad.jsonl"), "w").write('{"text": "fine"}\n' + bad_line + "\n")
    e = expect(ValueError, pack_text, P("bad.jsonl"), P("bad_text.hzip"))
    assert msg in str(e) and "bad.jsonl:2" in str(e), (msg, e)
    assert gone(P("bad_text.hzip"))
expect(HzipLimitError, pack_text, docs_dir, P("bad_text.hzip"), max_chunk=4000)    # z.txt is 5000 bytes
expect(HzipLimitError, pack_text, P("docs.jsonl"), P("bad_text.hzip"), max_chunk=60)
assert gone(P("bad_text.hzip"))
assert cli("pack-text", docs_dir, P("bad_text.hzip"), "--sep", "10")[0] == 1                  # m.txt holds newlines
expect(HzipError, lambda: list(iter_documents(P("all.hzip"))))                    # tokens, not text
expect(HzipError, lambda: list(iter_documents(P("meta.hzip"))))                   # chunks not ended by the separator
shutil.copy(P("json.hzip"), P("json_bad.hzip"))
flip_payload(P("json_bad.hzip"), 2)
expect(HzipCorruptError, lambda: list(iter_documents(P("json_bad.hzip"))))
print("pack-text refuses a document holding the separator, a missing or non-string field, bad JSON (with the line "
      "number), a document above max_chunk, leaving no file; iter_documents refuses a token file, a file not made by "
      "pack-text and a flipped byte: OK")

print("\nhyperzip tools test passed.")
