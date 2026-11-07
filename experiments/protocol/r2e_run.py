"""R2e (KANSAI_PROTOCOL.md 12.2, frozen): the managed weight cache on K2's layout and on V2-Lite, and the cost model with sustained read speed.
    python r2e_run.py --dir DIR --lite GGUF --ids IDS.json --out results/r2e/r2e.json"""
import argparse, ctypes, gc, glob, json, mmap, os, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from kansai import llm
from r2a_run import footprint

SLOTS, PAGE = 8, 16384
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--lite", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
libc = ctypes.CDLL(None); libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def wired_gb():
    for line in subprocess.check_output(["vm_stat"], text=True).splitlines():
        if line.startswith("Pages wired down"):
            return int(line.split(":")[1].strip(" .")) * PAGE / 1e9


def invalid(why, **kw):
    json.dump(dict(verdict="INVALID", why=why, **kw), open(a.out, "w"), indent=1)
    raise SystemExit(f"INVALID: {why}")


def guard():
    used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    if used > 10000 or level >= 4:
        invalid(f"swap {used:.0f} MB, memory pressure level {level}")
    return used


def resident(f, off, n):
    """Share of a file range in the page cache, through a fresh shared mapping."""
    start = off // PAGE * PAGE
    fd = os.open(f.path, os.O_RDONLY)
    m = mmap.mmap(fd, off + n - start, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED, offset=start)
    os.close(fd)
    arr = np.frombuffer(m, np.uint8)
    pages = (off + n - start + PAGE - 1) // PAGE
    v = ctypes.create_string_buffer(pages)
    libc.mincore(arr.ctypes.data, off + n - start, v)
    share = sum(1 for b in v.raw if b & 1) / pages
    del arr; m.close()
    return share


wired = wired_gb()
if wired > 6:
    invalid(f"wired memory is {wired:.1f} GB at the start", wired_gb=wired)
swap0 = guard()
print(f"wired {wired:.1f} GB; swap {swap0:.0f} MB", flush=True)
shards = sorted(glob.glob(os.path.join(a.dir, "*.gguf")))
model = llm.load(shards[0]); cfg = model.cfg
turn = [0]
for L in model.layers:
    if L.moe is not None:
        def forced(orig, scale=L.moe.scale):
            def picks(h, top):
                base = 8 * (turn[0] % 2)
                return [[(base + e, scale / 8) for e in range(8)] for _ in orig(h, top)]
            return picks
        L.moe.picks = forced(L.moe.picks)
s = llm.WeightStream(model, SLOTS, threads=4)
moe = [i for i, L in enumerate(model.layers) if L.moe is not None]
SET = [[r for li in moe for e in range(base, base + 8) for r in s.expert_ranges(li, e)] for base in (0, 8)]
E = sum(r[2] for r in SET[0])
ALWAYS = s.always_ranges(); A = sum(r[2] for r in ALWAYS)
s.evict(SET[0]); s.evict(SET[1]); s.evict(ALWAYS)
print(f"one token: {E / 1e9:.2f} GB of experts, {A / 1e9:.2f} GB always read", flush=True)
# R_sust
passes = []
for k in range(12):
    r = SET[k % 2]
    dt = s.read(r); s.evict(r); passes.append(E / dt)
    print(f"read pass {k}: {passes[-1] / 1e9:.2f} GB/s", flush=True)
R = statistics.mean(passes[-4:])
print(f"R_sust {R / 1e9:.2f} GB/s", flush=True)
warm_s = s.warm()
print(f"always-read warmed in {warm_s:.2f}s; residency {statistics.mean(resident(*x) for x in ALWAYS[:200:20]):.3f}", flush=True)
c = model.new_cache(32)


def token(k):
    guard()
    turn[0] = k
    r0, e0 = s.read_seconds, s.evict_seconds
    t0 = time.perf_counter()
    lg = model.forward([1 + k], c)
    wall = time.perf_counter() - t0
    return dict(wall=wall, read=s.read_seconds - r0, evict=s.evict_seconds - e0, finite=bool(np.isfinite(np.array(lg.slice(2, 0, 8).tolist())).all()))


TC = [token(k) for k in range(6)]
for x in TC:
    print(f"T_c token: {x['wall'] - x['read'] - x['evict']:.2f}s (wall {x['wall']:.2f}, read {x['read']:.2f}, evict {x['evict']:.2f})", flush=True)
Tc = statistics.median(x["wall"] - x["read"] - x["evict"] for x in TC)
S = [token(k) for k in range(6, 18)]
for x in S:
    print(f"S token: wall {x['wall']:.2f}s (read {x['read']:.2f}, evict {x['evict']:.2f})", flush=True)
Ts = statistics.median(x["wall"] for x in S)
res_after = statistics.mean(resident(*x) for x in ALWAYS[:200:20])
print(f"always-read residency after the tokens {res_after:.3f}", flush=True)
s.detach()
U = [token(k) for k in range(18, 22)]
for x in U:
    print(f"U token: wall {x['wall']:.2f}s", flush=True)
Tu = statistics.median(x["wall"] for x in U[1:])
threads = {}
for n in (1, 8):
    t = llm.WeightStream(model, SLOTS, threads=n)
    speeds = []
    for k in range(4):
        t.evict(SET[k % 2]); speeds.append(E / t.read(SET[k % 2]))
    t.evict(SET[0]); t.evict(SET[1]); t.detach()
    threads[n] = speeds
    print(f"{n} read threads: {[round(x / 1e9, 2) for x in speeds]} GB/s", flush=True)
finite = all(x["finite"] for x in TC + S + U)
pred = Tc + E / R
s.evict(ALWAYS)
peak_k2 = footprint()[1]
print(f"K2: T_c {Tc:.2f}s, S {Ts:.2f}s against {pred:.2f}s predicted; U {Tu:.2f}s, U / S {Tu / Ts:.2f}", flush=True)
del model, c, s; gc.collect()

# -- V2-Lite: real weights, real router
lite = llm.load(a.lite)
ids = json.load(open(a.ids))
seq = ids["wikipedia"][:32]
c = lite.new_cache(33)
plain = [lite.forward([t], c).tobytes() for t in seq]
st = llm.WeightStream(lite, 12, threads=4)
st.clear(); st.warm()
c = lite.new_cache(33)
same = [lite.forward([t], c).tobytes() for t in seq] == plain
print(f"V2-Lite, 32 tokens with and without the cache: {'byte-identical' if same else 'DIFFERENT'}", flush=True)


def run_text(tokens):
    st.clear()
    for li in st.lru:                                    # cold, whatever the earlier run left behind
        for e in range(lite.cfg.num_experts):
            st.evict(st.expert_ranges(li, e))
    st.warm()
    st.hits = st.misses = 0
    c = lite.new_cache(len(tokens) + 1)
    rows = []
    for t in tokens:
        guard()
        r0, e0 = st.read_seconds, st.evict_seconds
        t0 = time.perf_counter()
        lite.forward([t], c)
        rows.append(dict(wall=time.perf_counter() - t0, read=st.read_seconds - r0, evict=st.evict_seconds - e0))
    return rows, st.hits / (st.hits + st.misses)


cal, h = run_text(ids["wikipedia"][:128])
Tcl = statistics.mean(x["wall"] - x["read"] - x["evict"] for x in cal)
El = sum(sum(r[2] for r in st.expert_ranges(li, 0)) for li in st.lru) * lite.cfg.num_experts_per_tok
held, h2 = run_text(ids["python"][:128])
Tl = statistics.mean(x["wall"] for x in held)
predl = Tcl + El * (1 - h) / R
print(f"V2-Lite: T_c {Tcl:.3f}s, hit rate {h:.3f} (held-out text {h2:.3f}), {El / 1e9:.2f} GB of experts per token; held-out {Tl:.3f}s against {predl:.3f}s predicted", flush=True)
st.detach()
peak = footprint()[1]
met = dict(a=same, b=abs(Ts - pred) / pred <= 0.3, c=abs(Tl - predl) / predl <= 0.3, d=Tu / Ts >= 1.5, e=finite and peak <= 6 * 10**9)
out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, wired_start_gb=wired, E=E, A=A, R_sust=R, passes=passes, warm_seconds=warm_s, always_residency_after=res_after, T_c=Tc, S=Ts, predicted=pred, U=Tu, U_over_S=Tu / Ts,
           TC=TC, S_tokens=S, U_tokens=U, threads={str(k): v for k, v in threads.items()}, lite=dict(T_c=Tcl, hit=h, hit_held_out=h2, E=El, T=Tl, predicted=predl, cal_read=statistics.mean(x["read"] for x in cal), held_read=statistics.mean(x["read"] for x in held)),
           peak_footprint=peak, swap_start_mb=swap0, swap_end_mb=guard())
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "met", "R_sust", "T_c", "S", "predicted", "U", "U_over_S", "peak_footprint", "swap_end_mb")}, indent=1))
