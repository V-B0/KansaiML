"""D4 verdict (KANSAI_PROTOCOL.md 12.2, frozen): selective packs at pq32's budget.
    python d4_analyze.py"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
L = lambda rel: json.load(open(os.path.join(R, rel + ".json")))["test_loss"]
SEEDS = (1, 2, 3, 4)
BASE = {1: "d1/base_seed1", 2: "c1/base_seed2", 3: "c1/base_seed3", 4: "d2/base_seed4"}
base = {s: L(BASE[s]) for s in SEEDS}
bmean = float(np.mean(list(base.values())))
hid8 = float(np.mean([L(f"d3/hid8_seed{s}") for s in SEEDS]))
pq32 = float(np.mean([L(f"d3/pq32_seed{s}") for s in SEEDS]))
need = bmean - 0.8 * (bmean - hid8)
share = lambda m: (bmean - m) / (bmean - hid8)
out = dict(baseline_mean=bmean, hid8_mean=hid8, pq32_mean=pq32, threshold=need, arms={})
print(f"baselines {bmean:.4f}; hid8 (all positions, rebuilt teacher) {hid8:.4f}; pq32 (D3b, same budget) {pq32:.4f} = "
      f"{100 * share(pq32):.0f} % of the gain; the bar needs <= {need:.4f}")
for arm in ("chosen", "random"):
    t = {s: L(f"d4/{arm}_seed{s}") for s in SEEDS}
    m = float(np.mean(list(t.values())))
    pk = json.load(open(os.path.join(R, "d4", f"pack_{arm}.json")))
    out["arms"][arm] = dict(test=t, mean=m, share=share(m), wins_vs_baseline=sum(t[s] < base[s] for s in SEEDS), pack=pk)
    print(f"{arm}: {pk['bytes_per_token']:.2f} B/token ({pk['pack_bytes'] / 1e6:.0f} MB, {100 * pk['kept_fraction']:.1f} % of positions): "
          + ", ".join(f"seed {s} {t[s]:.4f}" for s in SEEDS) + f" | mean {m:.4f} = {100 * share(m):.0f} % of the gain, "
          f"beats the baseline in {out['arms'][arm]['wins_vs_baseline']} of 4"
          + (f"; the kept positions hold {100 * pk['kl_share_kept']:.0f} % of the teacher-vs-reference KL" if arm == "chosen" else ""))
c, r = out["arms"]["chosen"], out["arms"]["random"]
beats_random = sum(c["test"][s] < r["test"][s] for s in SEEDS)
out["chosen_beats_random"] = beats_random
out["verdict"] = "PASS" if c["mean"] <= need and c["wins_vs_baseline"] >= 3 else "FAIL"
out["selection_credited"] = bool(out["verdict"] == "PASS" and beats_random >= 3) if out["verdict"] == "PASS" else beats_random >= 3
print(f"chosen beats random in {beats_random} of 4 seeds")
print(f"\nD4-chosen verdict: {out['verdict']} (>= 80 % of hid8's gain at pq32's budget, >= 3 of 4 seeds); "
      f"selection {'credited' if beats_random >= 3 else 'not credited'} (chosen must beat random in >= 3 of 4)")
json.dump(out, open(os.path.join(R, "d4", "d4.json"), "w"), indent=1)
