"""D3c verdict (KANSAI_PROTOCOL.md 12.2, frozen): hid4 and pq64 against the fidelity law's predictions.
    python d3c_analyze.py"""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
L = lambda rel: json.load(open(os.path.join(R, rel + ".json")))["test_loss"]
SEEDS = (1, 2, 3, 4)
BASE = {1: "d1/base_seed1", 2: "c1/base_seed2", 3: "c1/base_seed3", 4: "d2/base_seed4"}
base = {s: L(BASE[s]) for s in SEEDS}
bmean = float(np.mean(list(base.values())))
hid8 = float(np.mean([L(f"d3/hid8_seed{s}") for s in SEEDS]))
need = bmean - 0.8 * (bmean - hid8)
kl = {r["format"]: r["kl"] for r in json.load(open(os.path.join(R, "d3", "rate.json")))["rows"]}
out = dict(baseline_mean=bmean, hid8_mean=hid8, threshold=need, formats={})
for f in ("hid4", "pq64"):
    t = {s: L(f"d3/{f}_seed{s}") for s in SEEDS}
    m = float(np.mean(list(t.values()))); share = (bmean - m) / (bmean - hid8)
    pred = math.exp(-kl[f] / 0.41)
    wins = sum(t[s] < base[s] for s in SEEDS)
    out["formats"][f] = dict(test=t, mean=m, share=share, predicted=pred, kl=kl[f], wins=wins,
                             verdict="PASS" if m <= need and wins >= 3 else "FAIL", within_12_points=abs(share - pred) <= 0.12)
    print(f"{f} (KL {kl[f]:.4f}): " + ", ".join(f"seed {s} {t[s]:.4f}" for s in SEEDS) +
          f" | mean {m:.4f} = {100 * share:.0f} % of the gain (predicted {100 * pred:.0f} %), beats the baseline in {wins} of 4 "
          f"-> {out['formats'][f]['verdict']}")
out["law_credited"] = all(v["within_12_points"] for v in out["formats"].values())
print(f"\nthe fidelity law {'is credited' if out['law_credited'] else 'is NOT credited'} (both shares within 12 points of the prediction)")
json.dump(out, open(os.path.join(R, "d3", "d3c.json"), "w"), indent=1)
