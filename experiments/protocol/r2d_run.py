"""R2d (KANSAI_PROTOCOL.md 12.2, frozen): what a token of K2's real layout costs, cold, on this machine.   python r2d_run.py --dir DIR --out results/r2d/run.json"""
import argparse, ctypes, glob, json, mmap, os, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from kansai import llm
from r2a_run import footprint

CHUNK, PAGE, EXPERTS = 1 << 26, 16384, 8
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
libc = ctypes.CDLL(None, use_errno=True)
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def guard():
    """INVALID if the machine runs out of room: swap in use past 10 GB, or critical memory pressure."""
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    used = float(swap.split("used = ")[1].split("M")[0])
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    if used > 10000 or level >= 4:
        json.dump(dict(verdict="INVALID", swap_mb=used, pressure=level), open(a.out, "w"))
        raise SystemExit(f"INVALID: swap {used:.0f} MB, memory pressure level {level}")
    return used


shards = sorted(glob.glob(os.path.join(a.dir, "*.gguf")))
t0 = time.time()
model = llm.load(shards[0])
g = model.gguf; cfg = model.cfg
load_s = time.time() - t0
print(f"mapped {model.num_parameters() / 1e12:.4f} T parameters in {load_s:.1f}s; footprint {footprint()[0] / 2**30:.2f} GiB", flush=True)
path_of = {id(g._file): shards[0], **{id(m): p for m, p in zip(g._shards, shards[1:])}}
fds = {p: os.open(p, os.O_RDONLY) for p in shards}
maps = {p: mmap.mmap(fds[p], os.path.getsize(p), prot=mmap.PROT_READ, flags=mmap.MAP_SHARED) for p in shards}
base = {p: np.frombuffer(maps[p], np.uint8) for p in shards}


def range_of(name, each=None):
    """(path, offset, bytes) of a tensor, or of one slice of a 3-D tensor."""
    t = g.tensors[name]
    if each is None:
        return path_of[id(t.file)], t.offset, t.nbytes
    n = t.nbytes // t.shape[0]
    return path_of[id(t.file)], t.offset + each * n, n


def layer_ranges(i):
    p = f"blk.{i}."
    out = []
    for s in ("attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b", "attn_v_b", "attn_output", "attn_norm", "ffn_norm"):
        out.append(range_of(p + s + ".weight"))
    if i < cfg.num_dense_layers:
        out += [range_of(p + s + ".weight") for s in ("ffn_gate", "ffn_up", "ffn_down")]
    else:
        out += [range_of(p + s + ".weight") for s in ("ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")]
        out += [range_of(p + s + ".weight", e) for s in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps") for e in range(EXPERTS)]
    return out


LAYERS = [layer_ranges(i) for i in range(cfg.num_hidden_layers)]
HEAD = [range_of("output.weight"), range_of("output_norm.weight")]
B = sum(n for L in LAYERS + [HEAD] for _, _, n in L)
buf = bytearray(CHUNK)
clock = dict(read=0.0, evict=0.0)


def read(ranges):
    t = time.perf_counter()
    for p, off, n in ranges:
        done = 0
        while done < n:
            done += os.preadv(fds[p], [memoryview(buf)[:min(CHUNK, n - done)]], off + done)
    clock["read"] += time.perf_counter() - t


def evict(ranges):
    t = time.perf_counter()
    for p, off, n in ranges:
        start = off // PAGE * PAGE
        libc.msync(base[p].ctypes.data + start, off + n - start, 2)   # MS_INVALIDATE
    clock["evict"] += time.perf_counter() - t


def resident(p, off, n):
    start = off // PAGE * PAGE
    pages = (off + n - start + PAGE - 1) // PAGE
    v = ctypes.create_string_buffer(pages)
    libc.mincore(base[p].ctypes.data + start, off + n - start, v)
    return sum(1 for b in v.raw if b & 1) / pages


# the router still computes; its choice is replaced by experts 0-7 at equal weights
mode = dict(read_ahead=True)
for i, L in enumerate(model.layers):
    def enter(orig, i=i):
        def f(*args):
            if i:
                evict(LAYERS[i - 1])
            if mode["read_ahead"]:
                read(LAYERS[i])
            return orig(*args)
        return f
    L.mla.forward = enter(L.mla.forward)
    if L.moe is not None:
        def forced(orig, scale=L.moe.scale):
            def picks(h, top):
                r = orig(h, top)
                return [[(e, scale / EXPERTS) for e in range(EXPERTS)] for _ in r]
            return picks
        L.moe.picks = forced(L.moe.picks)


def cold_speeds():
    """Bulk and page-at-a-time reads of 4 GiB of filled experts in layers the sizes allow, median of 3 (separate from the token runs)."""
    regions, total = [], 0
    for i in range(10, cfg.num_hidden_layers):
        for s in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            for e in range(EXPERTS):
                r = range_of(f"blk.{i}.{s}.weight", e)
                if total < 4 << 30:
                    regions.append(r); total += r[2]
    bulk, fault, checks = [], [], []
    for _ in range(3):
        evict(regions); checks.append(resident(*regions[0]))
        t = time.perf_counter(); read(regions); bulk.append(total / (time.perf_counter() - t))
        checks.append(resident(*regions[0]))
        evict(regions)
        t = time.perf_counter()
        for p, off, n in regions:
            int(base[p][off:off + n:PAGE].sum())
        fault.append(total / (time.perf_counter() - t))
    evict(regions)
    return statistics.median(bulk), statistics.median(fault), bulk, fault, checks, total


def run(name, tokens, read_ahead, count_read):
    mode["read_ahead"] = read_ahead
    cache = model.new_cache(tokens + 1)
    rows = []
    for k in range(tokens):
        guard()
        evict(HEAD)
        clock.update(read=0.0, evict=0.0)
        t0 = time.perf_counter()
        if read_ahead:
            read(HEAD)
        logits = model.forward([1 + k], cache)
        evict(LAYERS[-1] + HEAD)
        wall = time.perf_counter() - t0
        finite = bool(np.isfinite(np.array(logits.slice(2, 0, 8).tolist())).all())
        sec = wall - clock["evict"] - (0.0 if count_read else clock["read"])
        rows.append(dict(seconds=sec, wall=wall, read=clock["read"], evict=clock["evict"], finite=finite))
        print(f"{name}, token {k}: {sec:.2f}s (read {clock['read']:.2f}s, evict {clock['evict']:.2f}s, finite {finite}); footprint peak {footprint()[1] / 2**30:.2f} GiB", flush=True)
    return rows


swap0 = guard()
R_bulk, R_fault, bulk, fault, checks, probe = cold_speeds()
print(f"cold reads over {probe / 2**30:.1f} GiB: bulk {R_bulk / 1e9:.2f} GB/s {[round(x / 1e9, 2) for x in bulk]}, page at a time {R_fault / 1e9:.2f} GB/s {[round(x / 1e9, 2) for x in fault]}; residency checks {[round(c, 3) for c in checks]}", flush=True)
evict([r for L in LAYERS for r in L] + HEAD)
C = run("C", 8, True, False)
P = run("P", 8, True, True)
F = run("F", 3, False, True)
evict([r for L in LAYERS for r in L] + HEAD)
med = lambda rows: statistics.median(r["seconds"] for r in rows)
Tc, Tp, Tf = med(C), med(P), med(F)
pred_p, pred_f = Tc + B / R_bulk, Tc + B / R_fault
peak = footprint()[1]
finite = all(r["finite"] for r in C + P + F)
met = dict(a=finite and peak <= 6 * 10**9, b=abs(Tf - pred_f) / pred_f <= 0.3, c=abs(Tp - pred_p) / pred_p <= 0.3)
out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, parameters=model.num_parameters(), load_seconds=load_s, bytes_per_token=B, R_bulk=R_bulk, R_fault=R_fault, T_compute=Tc, T_read_ahead=Tp, T_faults=Tf,
           predicted_read_ahead=pred_p, predicted_faults=pred_f, peak_footprint=peak, C=C, P=P, F=F, bulk=bulk, fault=fault, residency_checks=checks, swap_start_mb=swap0, swap_end_mb=guard())
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "met", "bytes_per_token", "R_bulk", "R_fault", "T_compute", "T_read_ahead", "predicted_read_ahead", "T_faults", "predicted_faults", "peak_footprint", "swap_end_mb")}, indent=1))
