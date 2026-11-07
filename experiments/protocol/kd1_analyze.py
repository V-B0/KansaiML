"""KD1's verdict (KANSAI_PROTOCOL.md 12.2, frozen): do students from D5-M's pq64 pack on half the steps reach plain
training's test loss at all the steps?"""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda rel: json.load(open(os.path.join(HERE, "results", rel + ".json")))["test_loss"]
SEEDS = (1, 2, 3, 4)
BASE = {1: "d1/base_seed1", 2: "c1/base_seed2", 3: "c1/base_seed3", 4: "d2/base_seed4"}  # as in D3-D5
base = {s: L(BASE[s]) for s in SEEDS}
bmean = sum(base.values()) / 4
BUDGETS = ("0.5", "0.3333", "0.25")
full = {s: L(f"d5/M_pq64_seed{s}") for s in SEEDS}  # D5-M: the same students on every step
students = {b: {s: L(f"kd1/pq64M_b{b}_seed{s}") for s in SEEDS} for b in BUDGETS}
mean = {b: sum(v.values()) / 4 for b, v in students.items()}
half = students["0.5"]
wins = sum(half[s] <= base[s] for s in SEEDS)
verdict = "PASS" if mean["0.5"] <= bmean and wins >= 3 else "FAIL"
curve = [(1.0, sum(full.values()) / 4)] + [(float(b), mean[b]) for b in BUDGETS]
cross = None
for (b1, m1), (b2, m2) in zip(curve, curve[1:]):   # budgets fall; find where the mean rises past the baseline
    if m1 <= bmean < m2:
        t = (bmean - m1) / (m2 - m1)
        cross = math.exp(math.log(b1) + t * (math.log(b2) - math.log(b1)))
out = dict(verdict=verdict, baseline=base, baseline_mean=bmean, students=students, means=mean, full_budget_mean=curve[0][1],
           half_wins=wins, crossing_budget=cross, saving=None if cross is None else 1 / cross)
json.dump(out, open(os.path.join(HERE, "results", "kd1", "kd1.json"), "w"), indent=1)
for b in BUDGETS:
    print(f"budget {b}: " + ", ".join(f"{students[b][s]:.4f}" for s in SEEDS) + f"; mean {mean[b]:.4f} against plain training's {bmean:.4f}")
print(f"at half the steps: {wins} of 4 seeds at or below their own baseline -> {verdict}")
print("crossing: " + (f"budget {cross:.3f}, so about {1 / cross:.2f}x less student training" if cross else "not between the measured budgets"))
