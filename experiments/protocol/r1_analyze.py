"""R1 verdict (KANSAI_PROTOCOL.md, Round 2, frozen): does training the core only on count-selected tokens improve core + memory?"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
mix = {c["tag"]: c for c in json.load(open(os.path.join(HERE, "results", "r1", "mixed.json")))["cores"]}
arms = ("all", "resid", "excess")
print(f"{'arm':8} {'core alone (mean ± sd)':>24} {'core + counts (mean ± sd)':>27}   per seed (core + counts)")
M = {}
for a in arms:
    c = [mix[f"r1{a}_{s}"]["core_loss"] for s in range(3)]; m = [mix[f"r1{a}_{s}"]["mixed_loss"] for s in range(3)]
    M[a] = np.array(m)
    print(f"{a:8} {np.mean(c):12.4f} ± {np.std(c):.4f} {np.mean(m):15.4f} ± {np.std(m):.4f}   " + ", ".join(f"{x:.4f}" for x in m))
print()
best = None
for a in ("resid", "excess"):
    d = (M["all"] - M[a]) / M["all"]                    # positive = better than the baseline, paired by seed
    ok = d.mean() >= 0.01 and (d >= 0.005).all()
    print(f"{a} vs all: {100 * d.mean():+.2f} % (per seed {', '.join(f'{100 * x:+.2f}' for x in d)})  -> {'meets the bar' if ok else 'does not meet the bar'}")
    best = best or (a if ok else None)
print(f"\nR1 verdict: {'PASS (' + best + ')' if best else 'FAIL'}")
