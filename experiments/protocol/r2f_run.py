"""R2f (KANSAI_PROTOCOL.md 12.2, frozen): the 2 TB SSD measured, and the cost model retried with each file's own read speed.
    python r2f_run.py --root DIR_ON_SSD --lite GGUF --ids IDS.json --out results/r2f/r2f.json"""
import argparse, ctypes, fcntl, gc, hashlib, json, mmap, os, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from kansai import llm
from kansai import _core as core
from r2a_run import footprint

PAGE, F_NOCACHE, CHUNK, BULK, E, COUNT, LINK = 16384, 48, 1 << 23, 64 * 10**9, 7792361472, 1440, 1.25e9
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--lite", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True); os.makedirs(a.root, exist_ok=True)
libc = ctypes.CDLL(None); libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def invalid(why, **kw):
    json.dump(dict(verdict="INVALID", why=why, **kw), open(a.out, "w"), indent=1)
    raise SystemExit(f"INVALID: {why}")


def guard():
    used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    if used > 10000 or level >= 4:
        invalid(f"swap {used:.0f} MB, memory pressure level {level}")
    return used


def wired_gb():
    for line in subprocess.check_output(["vm_stat"], text=True).splitlines():
        if line.startswith("Pages wired down"):
            return int(line.split(":")[1].strip(" .")) * PAGE / 1e9


def resident(path, off, n):
    start = off // PAGE * PAGE
    fd = os.open(path, os.O_RDONLY)
    m = mmap.mmap(fd, off + n - start, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED, offset=start)
    os.close(fd)
    arr = np.frombuffer(m, np.uint8)
    pages = (off + n - start + PAGE - 1) // PAGE
    v = ctypes.create_string_buffer(pages)
    libc.mincore(arr.ctypes.data, off + n - start, v)
    share = sum(1 for b in v.raw if b & 1) / pages
    del arr; m.close()
    return share


def sha(path):
    fd = os.open(path, os.O_RDONLY); fcntl.fcntl(fd, F_NOCACHE, 1)
    h = hashlib.sha256()
    while True:
        b = os.read(fd, CHUNK)
        if not b:
            break
        h.update(b)
    os.close(fd)
    return h.hexdigest()


wired = wired_gb()
if wired > 6:
    invalid(f"wired memory is {wired:.1f} GB at the start", wired_gb=wired)
swap0 = guard()
print(f"wired {wired:.1f} GB; swap {swap0:.0f} MB", flush=True)
# -- the copy
copy = os.path.join(a.root, os.path.basename(a.lite))
src = os.open(a.lite, os.O_RDONLY); fcntl.fcntl(src, F_NOCACHE, 1)
dst = os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644); fcntl.fcntl(dst, F_NOCACHE, 1)
t0 = time.perf_counter(); n = 0
while True:
    b = os.read(src, CHUNK)
    if not b:
        break
    os.write(dst, b); n += len(b)
os.fsync(dst); os.close(dst); os.close(src)
copy_speed = n / (time.perf_counter() - t0)
print(f"copied {n / 1e9:.2f} GB at {copy_speed / 1e9:.2f} GB/s", flush=True)
sha_src, sha_copy = sha(a.lite), sha(copy)
print(f"SHA-256 {'match' if sha_src == sha_copy else 'DIFFER'}: {sha_copy[:16]}", flush=True)
# -- sustained write
bulk = os.path.join(a.root, "bulk.bin")
pool = np.random.default_rng(2032).bytes(1 << 28)
fd = os.open(bulk, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644); fcntl.fcntl(fd, F_NOCACHE, 1)
writes, done, k = [], 0, 0
mark, tm = 0, time.perf_counter()
while done < BULK:
    os.write(fd, pool[(k * 4099 * PAGE) % ((1 << 28) - CHUNK):][:CHUNK]); done += CHUNK; k += 1
    if done - mark >= 4 * 10**9:
        now = time.perf_counter(); writes.append((done - mark) / (now - tm)); mark, tm = done, now
        print(f"write to {done / 1e9:.0f} GB: {writes[-1] / 1e9:.2f} GB/s", flush=True)
os.fsync(fd); os.close(fd)
del pool
# -- read passes
f = core.map_file(bulk)
each = E // COUNT
stride = BULK // COUNT


def ranges(shift):
    return [(i * stride + shift) // PAGE * PAGE for i in range(COUNT)]


def one_pass(pool, offs):
    t0 = time.perf_counter()
    list(pool.map(lambda o: f.prefetch(o, each), offs))
    dt = time.perf_counter() - t0
    speed = each * len(offs) / dt
    if speed > LINK:
        invalid(f"a read pass reached {speed / 1e9:.2f} GB/s, above the link's limit; eviction is not working")
    return speed


def drop(offs):
    for o in offs:
        f.evict(o, each)


SETS = [ranges(0), ranges(stride // 2)]
drop(SETS[0]); drop(SETS[1])
pool4 = ThreadPoolExecutor(4)
f.prefetch(SETS[0][0], each); got = resident(bulk, SETS[0][0], each)
f.evict(SETS[0][0], each); left = resident(bulk, SETS[0][0], each)
print(f"eviction check: {got:.3f} resident after a read, {left:.3f} after eviction", flush=True)
if left > 0.05:
    invalid(f"{left:.3f} of the pages stayed resident after eviction")
passes = []
for k in range(12):
    s = SETS[k % 2]
    passes.append(one_pass(pool4, s)); drop(s)
    print(f"read pass {k}: {passes[-1] / 1e9:.3f} GB/s", flush=True)
R_sust = statistics.mean(passes[-4:])
print(f"R_sust {R_sust / 1e9:.3f} GB/s", flush=True)
threads = {}
for n_t in (1, 8):
    p = ThreadPoolExecutor(n_t); sp = []
    for k in range(4):
        s = SETS[k % 2]
        sp.append(one_pass(p, s)); drop(s)
    p.shutdown(); threads[str(n_t)] = sp
    print(f"{n_t} read threads: {[round(x / 1e9, 3) for x in sp]} GB/s", flush=True)
longrun, t_end, k = [], time.perf_counter() + 300, 0
while time.perf_counter() < t_end:
    guard()
    s = ranges((k * 7 * PAGE * 64) % (stride - each))
    longrun.append(one_pass(pool4, s)); drop(s); k += 1
    print(f"5 minutes, pass {k}: {longrun[-1] / 1e9:.3f} GB/s", flush=True)
time.sleep(60)
rested = []
for k in range(3):
    s = SETS[k % 2]
    rested.append(one_pass(pool4, s)); drop(s)
print(f"after 60 s of rest: {[round(x / 1e9, 3) for x in rested]} GB/s", flush=True)
pool4.shutdown(); del f; gc.collect()
os.remove(bulk)
# -- V2-Lite
ids = json.load(open(a.ids))


def lite_run(path, identity):
    model = llm.load(path); cfg = model.cfg
    same = None
    if identity:
        seq = ids["wikipedia"][:32]
        c = model.new_cache(33)
        plain = [model.forward([t], c).tobytes() for t in seq]
    st = llm.WeightStream(model, 12, threads=4)
    if identity:
        st.clear(); st.warm()
        c = model.new_cache(33)
        same = [model.forward([t], c).tobytes() for t in seq] == plain

    def all_cold():
        st.clear()
        for li in st.lru:
            for e in range(cfg.num_experts):
                st.evict(st.expert_ranges(li, e))

    all_cold()
    SETS = [{li: [r for e in range(base, base + 6) for r in st.expert_ranges(li, e)] for li in st.lru} for base in (0, 6)]
    El = sum(r[2] for rs in SETS[0].values() for r in rs)
    rp = []
    for k in range(12):
        dt = sum(st.read(rs) for rs in SETS[k % 2].values())
        for rs in SETS[k % 2].values():
            st.evict(rs)
        rp.append(El / dt)
    R = statistics.mean(rp[-4:])
    print(f"{path}: R_file {R / 1e9:.3f} GB/s, passes {[round(x / 1e9, 2) for x in rp]}", flush=True)

    def run_text(tokens):
        all_cold(); st.warm()
        st.hits = st.misses = 0
        c = model.new_cache(len(tokens) + 1)
        rows = []
        for t in tokens:
            guard()
            r0, e0 = st.read_seconds, st.evict_seconds
            t0 = time.perf_counter()
            model.forward([t], c)
            rows.append(dict(wall=time.perf_counter() - t0, read=st.read_seconds - r0, evict=st.evict_seconds - e0))
        return rows, st.hits / (st.hits + st.misses)

    cal, h = run_text(ids["wikipedia"][:128])
    Tc = statistics.mean(x["wall"] - x["read"] - x["evict"] for x in cal)
    held, h2 = run_text(ids["python"][:128])
    T = statistics.mean(x["wall"] for x in held)
    pred = Tc + El * (1 - h) / R
    print(f"{path}: T_c {Tc:.3f}s, hit rate {h:.3f} (held-out {h2:.3f}), {El / 1e9:.2f} GB; held-out {T:.3f}s against {pred:.3f}s predicted ({100 * (T - pred) / pred:+.1f} %)", flush=True)
    st.clear(); st.detach()
    return dict(R_file=R, passes=rp, T_c=Tc, hit=h, hit_held_out=h2, E=El, T=T, predicted=pred, cal_read=statistics.mean(x["read"] for x in cal), held_read=statistics.mean(x["read"] for x in held), same=same)


ssd = lite_run(copy, True); gc.collect()
inside = lite_run(a.lite, False)
peak = footprint()[1]
met = dict(a=sha_src == sha_copy, b=abs(ssd["T"] - ssd["predicted"]) / ssd["predicted"] <= 0.3, c=ssd["same"] is True, d=peak <= 6 * 10**9)
out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, wired_start_gb=wired, copy_speed=copy_speed, sha=sha_copy, writes=writes, passes=passes, R_sust=R_sust, threads=threads, longrun=longrun, rested=rested,
           ssd=ssd, internal=inside, peak_footprint=peak, swap_start_mb=swap0, swap_end_mb=guard())
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "met", "copy_speed", "R_sust", "peak_footprint", "swap_end_mb")}, indent=1))
