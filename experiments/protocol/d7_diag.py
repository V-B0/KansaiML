"""D7's diagnostic (reported, not judged; written after the verdict, validation split only): why did teacher counts lose?
All variants use the same contexts (m = 25, L's chosen file) without a size budget.
    python d7_diag.py --work W --data D"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss
from d7_files import build, ORDERS

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args(); W = a.work
th = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
SETS = ("C", "valid"); CORES = [f"tuned{s}" for s in range(4)]; M = 25; S = 4
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in SETS}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in SETS} for t in CORES}
t = np.load(os.path.join(W, "d7_hard_m20.npz")); uni = t["unigram"]
tab = {k: {x: t[f"{x}{k}"] for x in ("offsets", "tok", "cnt", "totals")} for k in ORDERS}
soft_L = np.load(os.path.join(W, "d7_soft_L.npz")); soft_L = {k: soft_L[f"soft{k}"].astype(np.float64) for k in ORDERS}


def row_ctx(k):
    return np.repeat(np.arange(len(tab[k]["totals"])), np.diff(tab[k]["offsets"]))


mass = {}
for k in ORDERS:                                              # the share of each context's occurrences that lands on its stored tokens
    g = row_ctx(k); keep = tab[k]["totals"] >= M
    mass[k] = dict(hard=float(tab[k]["cnt"][keep[g]].sum() / tab[k]["totals"][keep].sum()), teacher=float(soft_L[k][keep[g]].sum() / tab[k]["totals"][keep].sum()))
    print(f"order {k}: stored tokens hold {100 * mass[k]['hard']:.1f} % of the mass with hard counts, {100 * mass[k]['teacher']:.1f} % with L's counts", flush=True)


def renorm(k):
    g = row_ctx(k)
    s = np.bincount(g, weights=soft_L[k], minlength=len(tab[k]["totals"]))
    return soft_L[k] * (tab[k]["cnt"].astype(np.float64).sum() and (np.bincount(g, weights=tab[k]["cnt"].astype(np.float64), minlength=len(s)) / np.maximum(s, 1e-12)))[g]


VARIANTS = {
    "hard": ({f"soft{k}": tab[k]["cnt"].astype(np.float64) for k in ORDERS}, 1),
    "teacher (as judged)": ({f"soft{k}": soft_L[k] for k in ORDERS}, S),
    "teacher, stored mass scaled up to the hard file's": ({f"soft{k}": renorm(k) for k in ORDERS}, S),
    "half hard, half teacher": ({f"soft{k}": 0.5 * tab[k]["cnt"] + 0.5 * soft_L[k] for k in ORDERS}, S),
}
out = dict(m=M, stored_mass=mass, variants={})
for name, (soft, sc) in VARIANTS.items():
    km = build(t, soft, uni, sc, M, th)
    F = {n: km.score_windows(*data[n]) for n in SETS}
    g = {n: groups(F[n][0], F[n][1]).ravel() for n in SETS}
    gains = {}
    for c in CORES:
        w = fit_weights(g["C"], logp[c]["C"], F["C"][2].ravel())
        core = float(-logp[c]["valid"].mean())
        gains[c] = (core - mixed_loss(g["valid"], logp[c]["valid"], F["valid"][2].ravel(), w)) / core
    alone = km.score_windows(*data["valid"], backoff=True)[2].ravel()
    out["variants"][name] = dict(gains=gains, mean=float(np.mean(list(gains.values()))), alone_loss=float(-np.log(np.maximum(alone, 1e-12)).mean()))
    print(f"{name}: validation gain {100 * out['variants'][name]['mean']:.2f} %; the file alone (back-off) {out['variants'][name]['alone_loss']:.4f}", flush=True)
json.dump(out, open(os.path.join(HERE, "results", "d7", "diag.json"), "w"), indent=1)
