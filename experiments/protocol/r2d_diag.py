"""R2d's diagnostics (reported, not judged; written after the verdict).   python r2d_diag.py --dir DIR --lite GGUF --out results/r2d/diag.json
1. Is K2's 0.73 s of compute real? Where it goes, one expert's kernel alone, and how fast V2-Lite goes once its pages are warm.
2. Why did reads slow down during the run? The same token's reads, cold, with no compute, 12 times; a 60 s rest; 3 more."""
import argparse, ctypes, glob, json, mmap, os, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
from kansai import _core as core
from kansai import llm

CHUNK, PAGE, EXPERTS = 1 << 26, 16384, 8
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--lite", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
libc = ctypes.CDLL(None); libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
shards = sorted(glob.glob(os.path.join(a.dir, "*.gguf")))
model = llm.load(shards[0]); g = model.gguf; cfg = model.cfg
path_of = {id(g._file): shards[0], **{id(m): p for m, p in zip(g._shards, shards[1:])}}
fds = {p: os.open(p, os.O_RDONLY) for p in shards}
maps = {p: mmap.mmap(fds[p], os.path.getsize(p), prot=mmap.PROT_READ, flags=mmap.MAP_SHARED) for p in shards}
base = {p: np.frombuffer(maps[p], np.uint8) for p in shards}


def rng(name, each=None):
    t = g.tensors[name]
    n = t.nbytes // t.shape[0] if each is not None else t.nbytes
    return path_of[id(t.file)], t.offset + (each or 0) * n, n


def layer(i):
    p = f"blk.{i}."
    out = [rng(p + s + ".weight") for s in ("attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b", "attn_v_b", "attn_output", "attn_norm", "ffn_norm")]
    if i < cfg.num_dense_layers:
        return out + [rng(p + s + ".weight") for s in ("ffn_gate", "ffn_up", "ffn_down")]
    return out + [rng(p + s + ".weight") for s in ("ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")] + [rng(p + s + ".weight", e) for s in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps") for e in range(EXPERTS)]


LAYERS = [layer(i) for i in range(cfg.num_hidden_layers)]; HEAD = [rng("output.weight"), rng("output_norm.weight")]; ALL = [r for L in LAYERS for r in L] + HEAD
buf = bytearray(CHUNK)


def read(ranges):
    for p, off, n in ranges:
        done = 0
        while done < n:
            done += os.preadv(fds[p], [memoryview(buf)[:min(CHUNK, n - done)]], off + done)


def evict(ranges):
    for p, off, n in ranges:
        s = off // PAGE * PAGE
        libc.msync(base[p].ctypes.data + s, off + n - s, 2)


out = {}
# -- where compute goes, with reads and evictions outside the clocks
parts = dict(attention=0.0, experts=0.0, read=0.0, evict=0.0)
for i, L in enumerate(model.layers):
    def enter(orig, i=i):
        def f(*args):
            t = time.perf_counter()
            if i:
                evict(LAYERS[i - 1])
            t1 = time.perf_counter(); read(LAYERS[i]); t2 = time.perf_counter()
            parts["evict"] += t1 - t; parts["read"] += t2 - t1
            r = orig(*args)
            parts["attention"] += time.perf_counter() - t2
            return r
        return f
    L.mla.forward = enter(L.mla.forward)
    if L.moe is not None:
        def forced(orig, scale=L.moe.scale):
            def picks(h, top):
                return [[(e, scale / EXPERTS) for e in range(EXPERTS)] for _ in orig(h, top)]
            return picks
        L.moe.picks = forced(L.moe.picks)
        def timed(orig):
            def f(*args):
                t = time.perf_counter(); r = orig(*args); parts["experts"] += time.perf_counter() - t
                return r
            return f
        L.moe.forward = timed(L.moe.forward)
evict(ALL)
c = model.new_cache(8)
rows = []
for k in range(5):
    for x in parts:
        parts[x] = 0.0
    read(HEAD)
    t0 = time.perf_counter()
    model.forward([1 + k], c)
    wall = time.perf_counter() - t0 - parts["read"] - parts["evict"]
    rows.append(dict(parts, compute=wall, rest=wall - parts["attention"] - parts["experts"]))
    evict(LAYERS[-1] + HEAD)
    print(f"token {k}: compute {wall:.3f}s: attention {parts['attention']:.3f}, experts {parts['experts']:.3f}, the rest (dense layer, head) {rows[-1]['rest']:.3f}", flush=True)
out["compute_parts"] = rows
# -- one expert's gate on its own: S = 1, with the same activations mode as a token
p = "blk.20.ffn_gate_exps.weight"
w = model.layers[20].moe.gate_up[0]
read([rng(p, 0), rng("blk.20.ffn_up_exps.weight", 0)])
x = core.from_bytes(np.random.default_rng(1).normal(size=(1, 7168)).astype(np.float32).tobytes(), "float32", [1, 7168])
ts = []
for _ in range(50):
    t = time.perf_counter(); w.matmul(x); ts.append(time.perf_counter() - t)
macs = w.shape[0] * w.shape[1]
out["one_expert"] = dict(seconds=statistics.median(ts), macs=macs, gmac_per_s=macs / statistics.median(ts) / 1e9)
print(f"one expert's gate and up ({macs / 1e6:.1f} M weights, Q2_K): {statistics.median(ts) * 1e3:.2f} ms, {out['one_expert']['gmac_per_s']:.1f} G weights/s", flush=True)
evict(ALL)
# -- sustained reads
B = sum(r[2] for r in ALL)
speeds = []
for k in range(12):
    t = time.perf_counter(); read(ALL); s = B / (time.perf_counter() - t); speeds.append(s); evict(ALL)
    print(f"read pass {k}: {s / 1e9:.2f} GB/s", flush=True)
time.sleep(60)
after = []
for k in range(3):
    t = time.perf_counter(); read(ALL); s = B / (time.perf_counter() - t); after.append(s); evict(ALL)
    print(f"after 60 s of rest, pass {k}: {s / 1e9:.2f} GB/s", flush=True)
out.update(read_passes=speeds, after_rest=after, bytes=B)
# -- V2-Lite with its pages warm: the same 16 tokens, three times
lite = llm.load(a.lite)
ids = [100 + 7 * i for i in range(16)]
out["lite_warm"] = []
for k in range(3):
    c = lite.new_cache(17)
    t = time.perf_counter()
    for tok in ids:
        lite.forward([tok], c)
    s = len(ids) / (time.perf_counter() - t); out["lite_warm"].append(s)
    print(f"V2-Lite, the same 16 tokens, pass {k}: {s:.2f} tokens/s", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
