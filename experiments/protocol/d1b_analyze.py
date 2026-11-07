"""D1' verdict (KANSAI_PROTOCOL.md 12.2, frozen): full-distribution students (2/3 of the steps) against C1's tuned cores
of the same seed (all the steps), on the test split.
    python d1b_analyze.py"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "d1b")
base = {0: "c1/base_seed0.json", 1: "d1/base_seed1.json", 2: "c1/base_seed2.json", 3: "c1/base_seed3.json"}
out = dict(pairs=[])
for s, bp in base.items():
    b = json.load(open(os.path.join(HERE, "results", bp)))["test_loss"]
    st = json.load(open(os.path.join(R, f"student_seed{s}_b0.6667.json")))["test_loss"]
    out["pairs"].append(dict(seed=s, baseline_test=b, student_test=st, diff=st - b, student_wins=bool(st <= b)))
    print(f"seed {s}: tuned baseline (1,831 steps) {b:.4f} | full-distribution student (1,220 steps) {st:.4f} | {st - b:+.4f}")
d = np.array([p["diff"] for p in out["pairs"]]); wins = int(sum(p["student_wins"] for p in out["pairs"]))
full = os.path.join(R, "student_seed0_b1.0.json")
if os.path.exists(full):
    out["full_length_seed0_test"] = json.load(open(full))["test_loss"]
    print(f"full-length full-distribution student (seed 0): {out['full_length_seed0_test']:.4f}")
d1 = json.load(open(os.path.join(HERE, "results", "d1", "d1.json")))
print("D1's top-8 pack students (2/3 of the steps): " + ", ".join(f"seed {p['seed']} {p['student_test']:.4f}" for p in d1["pairs"]))
out.update(wins=wins, mean_diff=float(d.mean()))
out["verdict"] = "PASS" if wins >= 3 and d.mean() <= 0 else "FAIL"
json.dump(out, open(os.path.join(R, "d1b.json"), "w"), indent=1)
print(f"\nD1' verdict: {out['verdict']} (student wins in {wins} of 4 seeds, mean difference {d.mean():+.4f}; needs >= 3 wins and mean <= 0)")
