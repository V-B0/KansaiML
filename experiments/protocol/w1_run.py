"""W1 (KANSAI_PROTOCOL.md 12.2, frozen): can hyperzip's codecs make K2's Q2_K expert weights arrive faster over the SSD?
    python w1_run.py --gguf K2_FILE_1 --out results/w1/w1.json"""
import argparse, json, lzma, math, mmap, os, struct, time, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

R, BLOCK, PER_CHUNK, CHUNKS, THREADS, Q2_K = 0.614e9, 84, 12483, 256, 4, 10
FIELDS = {"scales": (0, 16), "qs": (16, 80), "d": (80, 82), "dmin": (82, 84)}
ap = argparse.ArgumentParser(); ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fd = os.open(a.gguf, os.O_RDONLY); m = mmap.mmap(fd, 0, prot=mmap.PROT_READ); o = 0


def rd(f):
    global o
    v = struct.unpack_from("<" + f, m, o)[0]; o += struct.calcsize("<" + f); return v


def st():
    global o
    n = rd("Q"); s = bytes(m[o:o + n]).decode("utf8", "replace"); o += n; return s


F = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def val(t):
    global o
    if t == 8:
        return st()
    if t == 9:
        e, n = rd("I"), rd("Q")
        if e == 8:
            for _ in range(n):
                st()
        else:
            o += n * struct.calcsize("<" + F[e])
        return None
    return rd(F[t])


assert bytes(m[:4]) == b"GGUF"; o = 4; rd("I"); nt, nk = rd("Q"), rd("Q")
kv = {}
for _ in range(nk):
    k = st(); kv[k] = val(rd("I"))
tensors = []
for _ in range(nt):
    n = st(); dims = [rd("Q") for _ in range(rd("I"))]; ty = rd("I"); off = rd("Q"); tensors.append((n, dims, ty, off))
align = kv.get("general.alignment", 32); base = (o + align - 1) // align * align
kinds = {}
for n, dims, ty, off in tensors:
    if "_exps." in n:
        kinds[ty] = kinds.get(ty, 0) + 1
wanted = sorted((base + off, math.prod(dims) // 256 * BLOCK) for n, dims, ty, off in tensors if "_exps." in n and ty == Q2_K)
total = sum(s for _, s in wanted)
print(f"{len(tensors)} tensors; expert tensors by type {kinds}; Q2_K experts {total / 1e9:.1f} GB in this file", flush=True)
chunk = PER_CHUNK * BLOCK
chunks = []
for i in range(CHUNKS):
    at = i * (total - chunk) // (CHUNKS - 1)
    for off, size in wanted:
        if at < size:
            at = min(at // BLOCK * BLOCK, size - chunk)
            chunks.append(bytes(m[off + at:off + at + chunk])); break
        at -= size
raw = sum(len(c) for c in chunks)
assert len(chunks) == CHUNKS and all(len(c) == chunk for c in chunks)
pool = ThreadPoolExecutor(THREADS)


def split(c):
    x = np.frombuffer(c, np.uint8).reshape(-1, BLOCK)
    return [x[:, a:b].tobytes() for a, b in FIELDS.values()]


def H0(data):
    p = np.bincount(np.frombuffer(data, np.uint8), minlength=256) / len(data); p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / 8)


streams = [b"".join(c[i] for c in map(split, chunks)) for i in range(len(FIELDS))]
bound = {k: H0(s) for k, s in zip(FIELDS, streams)}
weights = {k: (b - a) / BLOCK for k, (a, b) in FIELDS.items()}
bound_r = sum(bound[k] * weights[k] for k in FIELDS)
print("order-0 size per byte by field:", {k: round(v, 4) for k, v in bound.items()}, f"overall bound r = {bound_r:.4f}", flush=True)
del streams
CODECS = {"zlib": (lambda d: zlib.compress(d, 9), zlib.decompress), "xz": (lambda d: lzma.compress(d, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=6), lzma.decompress)}
results = {}
for cname, (enc, dec) in CODECS.items():
    for layout in ("whole", "fields"):
        items = chunks if layout == "whole" else [s for c in chunks for s in split(c)]
        blobs = list(pool.map(enc, items))
        t0 = time.perf_counter(); list(pool.map(dec, blobs)); D = raw / (time.perf_counter() - t0)
        r = sum(map(len, blobs)) / raw
        eff = 1 / (r / R + 1 / D)
        results[f"{cname}/{layout}"] = dict(r=r, D=D, effective=eff, gain=eff / R)
        print(f"{cname}/{layout}: r {r:.4f}, decode {D / 1e9:.3f} GB/s on {THREADS} threads, delivered {eff / 1e9:.3f} GB/s, {eff / R:.3f}x raw", flush=True)
best = max(results, key=lambda k: results[k]["gain"])
out = dict(verdict="PASS" if results[best]["gain"] >= 1.25 else "FAIL", best=best, results=results, bound=bound, bound_r=bound_r, best_possible_gain=1 / bound_r, expert_types=kinds, q2k_gb=total / 1e9, sample_bytes=raw)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "best", "bound_r", "best_possible_gain")}, indent=1))
