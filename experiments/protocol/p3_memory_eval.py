"""P3-lite evaluation (protocol frozen in KANSAI_PROTOCOL.md section 7): build the count memory from the ingest corpus B
(or a shuffled copy, or a fraction of it), fit the mixing weights on the calibration set C only, and report the
validation loss of core alone versus core + memory.  CPU only (NumPy); the core's log-probabilities come from
p3_score_core.py.
    python p3_memory_eval.py --work W --tags core0 core1 core2 --out results/p3/real_27.json [--shuffle] [--frac 1.0]
                              [--pair-bits 27] [--total-bits 25]"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.countmemory import CountMemory
from p3_score_core import windows

GRID = np.round(np.arange(0.0, 0.96, 0.05), 2)

def bucket(total):
    return np.digitize(total, [2, 3, 5, 9])        # 1 | 2 | 3-4 | 5-8 | 9+  -> 0..4

def groups(order_used, total):
    return np.where(order_used > 0, order_used * 8 + bucket(total), 0)

def fit_weights(g, lpc, p):
    """Per group, the mixing weight on the grid that maximises the calibration log-likelihood."""
    pc = np.exp(lpc.astype(np.float64)); w = {}
    for gi in np.unique(g):
        if gi == 0:
            continue
        m = g == gi
        ll = [np.log((1 - x) * pc[m] + x * p[m]).sum() for x in GRID]
        w[int(gi)] = float(GRID[int(np.argmax(ll))])
    return w

def mixed_loss(g, lpc, p, w):
    pc = np.exp(lpc.astype(np.float64)); wv = np.zeros_like(pc)
    for gi, x in w.items():
        wv[g == gi] = x
    return float(-np.log((1 - wv) * pc + wv * p).mean())

def leak_fraction(valid, B, A=None):
    """Fraction of validation 16-grams (sampled 1 in 16 by content) that also occur in B."""
    def grams(t):
        t = t.astype(np.uint64); h = np.zeros(len(t) - 15, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for k in range(16):
                h = h * np.uint64(0x9E3779B97F4A7C15) + t[k:len(t) - 15 + k]
            h ^= h >> np.uint64(29); h *= np.uint64(0xBF58476D1CE4E5B9); h ^= h >> np.uint64(32)
        return h[(h & np.uint64(15)) == 0]
    gv = grams(valid); gb = np.unique(np.concatenate([grams(B[i:i + 8_000_000 + 15]) for i in range(0, len(B), 8_000_000)]))
    return float(np.isin(gv, gb).mean())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shuffle", action="store_true"); ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--pair-bits", type=int, default=26); ap.add_argument("--total-bits", type=int, default=25)
    ap.add_argument("--leak", action="store_true")
    ap.add_argument("--profile", choices=["uniform", "big"], default="uniform", help="big: per-order table sizes (2.6 GB) instead of one size for every order")
    ap.add_argument("--audit", type=int, default=2000, help="validation contexts for the normalisation audit (0 = skip)")
    a = ap.parse_args()
    B = np.fromfile(os.path.join(a.work, "B.u16"), dtype=np.uint16)
    B = B[:int(len(B) * a.frac)]
    if a.shuffle:
        B = B[np.random.default_rng(12345).permutation(len(B))]
    t0 = time.time()
    pb, tb = a.pair_bits, a.total_bits
    if a.profile == "big":
        pb, tb = {1: 20, 2: 24, 3: 26, 4: 27}, {1: 20, 2: 24, 3: 27, 4: 27}
    mem = CountMemory(orders=(1, 2, 3, 4), pair_bits=pb, total_bits=tb, seed=0)
    mem.ingest(B)
    ingest_s = time.time() - t0
    audit = None
    if a.audit:
        valid_tok = np.fromfile(os.path.join(a.work, "valid.u16"), dtype=np.uint16).astype(np.int64)
        pos = np.random.default_rng(777).integers(4, len(valid_tok) - 1, a.audit)
        sums = mem.audit_normalization([valid_tok[i - 3:i + 1] for i in pos], vocab=8192)
        audit = dict(n=int(a.audit), max=float(sums.max()), mean=float(sums.mean()), frac_over_1_001=float((sums > 1.001).mean()))
    feats = {}
    for name in ("C", "valid"):
        X, Y = windows(np.fromfile(os.path.join(a.work, f"{name}.u16"), dtype=np.uint16))
        O, T, P = mem.score_windows(X, Y)
        feats[name] = (groups(O, T).ravel(), P.ravel(), (O > 0).mean())
    res = dict(frac=a.frac, shuffled=a.shuffle, profile=a.profile, pair_bits=pb, total_bits=tb, ingest_tokens=int(len(B)),
               ingest_seconds=ingest_s, ingest_tokens_per_s=len(B) / ingest_s, memory_bytes=mem.nbytes(), saturated=mem.saturated,
               occupancy=mem.occupancy(), coverage_valid=float(feats["valid"][2]), evicted_mass=int(mem.evicted_mass), audit=audit, cores=[])
    for tag in a.tags:
        lc = np.load(os.path.join(a.work, f"logp_{tag}_C.npy")).ravel(); lv = np.load(os.path.join(a.work, f"logp_{tag}_valid.npy")).ravel()
        w = fit_weights(feats["C"][0], lc, feats["C"][1])
        core = float(-lv.mean()); mix = mixed_loss(feats["valid"][0], lv, feats["valid"][1], w)
        res["cores"].append(dict(tag=tag, core_loss=core, mixed_loss=mix, gain=(core - mix) / core, weights=w))
    if a.leak:
        valid = np.fromfile(os.path.join(a.work, "valid.u16"), dtype=np.uint16)
        res["leak_fraction_valid_16grams_in_B"] = leak_fraction(valid, np.fromfile(os.path.join(a.work, "B.u16"), dtype=np.uint16))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    g = [c["gain"] for c in res["cores"]]
    print(f"{os.path.basename(a.out)}: ingest {len(B):,} tokens in {ingest_s:.0f}s; gain over core alone "
          f"{100 * np.mean(g):.2f} % (cores: {', '.join(f'{100 * x:.2f}' for x in g)}); coverage {100 * res['coverage_valid']:.1f} %")
