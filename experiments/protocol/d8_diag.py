"""D8's diagnostic (reported, not judged; written after the verdict, validation split only): does the state add anything when
bytes are not the limit, and is that worth its bytes? D8-H's levels at m = 50 (so its token levels hold the reference's own
contexts), against token-only files with more contexts, compared by file size.
    python d8_diag.py --work W --data D"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory, _group, _prune, V_BITS, _U64
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss
from d8_lib import SCHEMES, K, level_hash, score

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True); ap.add_argument("--tmp", required=True)
a = ap.parse_args(); W = a.work
th = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
CORES = [f"tuned{s}" for s in range(4)]; SETS = ("C", "valid"); M = 50
B = np.fromfile(os.path.join(W, "B.u16"), dtype=np.uint16); uni = np.bincount(B.astype(np.int64), minlength=1 << V_BITS)
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in SETS}
logp = {c: {n: np.load(os.path.join(W, f"logp_{c}_{n}.npy")).ravel() for n in SETS} for c in CORES}


def gain(F, c):
    g = {n: groups(F[n][0], F[n][1]).ravel() for n in SETS}
    w = fit_weights(g["C"], logp[c]["C"], F["C"][2].ravel())
    core = float(-logp[c]["valid"].mean())
    return (core - mixed_loss(g["valid"], logp[c]["valid"], F["valid"][2].ravel(), w)) / core


def size(km):
    p = os.path.join(a.tmp, "d8_diag.hzip"); km.save(p); s = os.path.getsize(p); os.remove(p)
    return s


out = dict(tokens={}, hybrid={})
t = np.load(os.path.join(W, "d7_hard_m20.npz"))
for m in (20, 25, 50, 300):                                   # token-only files, from the same m = 20 table as D7
    tb = {}
    for k in (1, 2, 3, 4):
        lens = np.diff(t[f"offsets{k}"]); keep = t[f"totals{k}"] >= m; rows = np.repeat(keep, lens)
        tb[k] = KnowledgeMemory._table(t[f"keys{k}"][keep], t[f"totals{k}"][keep], lens[keep], t[f"tok{k}"][rows], t[f"cnt{k}"][rows])
    km = KnowledgeMemory((1, 2, 3, 4), K, m, 0, tb, uni, th)
    F = {n: km.score_windows(*data[n]) for n in SETS}
    gs = {c: gain(F, c) for c in CORES}
    out["tokens"][m] = dict(bytes=size(km), gains=gs, mean=float(np.mean(list(gs.values()))))
    print(f"tokens, m={m}: {out['tokens'][m]['bytes']} bytes, validation gain {100 * out['tokens'][m]['mean']:.2f} %", flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "d8", "diag.json"), "w"), indent=1)

levels = SCHEMES["H"]; target = B[1:]
for c in CORES:
    t0 = time.time()
    codes = np.load(os.path.join(W, f"d8_codes_{c}_B.npy"), mmap_mode="r")
    tb = {}
    for lv, spec in enumerate(levels, 1):
        first = max(spec[0] - 1, 0); last = len(codes) if spec[1] else len(B) - 1
        keys = np.empty(last - first, dtype=_U64)
        for s in range(0, last - first, 8_000_000):
            idx = np.arange(first + s, min(first + s + 8_000_000, last))
            keys[s:s + len(idx)] = (level_hash(B, codes, spec, lv, idx) << _U64(V_BITS)) | target[idx].astype(_U64)
        keys.sort()
        ctx, totals, gstart, tok, counts = _group(keys); del keys
        tb[lv] = KnowledgeMemory._table(*_prune(ctx, totals, gstart, tok, counts, M, K))
        del ctx, totals, gstart, tok, counts
    km = KnowledgeMemory(tuple(range(1, 9)), K, M, 0, tb, uni, th)
    F = {n: score(km, levels, *data[n], np.load(os.path.join(W, f"d8_codes_{c}_{n}.npy"))) for n in SETS}
    out["hybrid"][c] = dict(gain=gain(F, c), bytes=size(km))
    print(f"hybrid, {c}, m={M}: {out['hybrid'][c]['bytes']} bytes, validation gain {100 * out['hybrid'][c]['gain']:.2f} % "
          f"(tokens at m=50: {100 * out['tokens'][50]['gains'][c]:.2f} %); {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "d8", "diag.json"), "w"), indent=1)
