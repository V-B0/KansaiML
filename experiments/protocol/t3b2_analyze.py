"""T3b' verdict (KANSAI_PROTOCOL.md 12.2, frozen): the logit-space combined model's test loss against the baseline twin's
HZ1b mixed test loss (a normally trained core, probability-mixed with the same file afterwards).
    python t3b2_analyze.py ALPHA"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "t3")
alpha = sys.argv[1]
base = {r["tag"]: r for r in json.load(open(os.path.join(HERE, "results", "hz", "hz1b.json")))["x_m50K255"]}
sweep = {a: json.load(open(os.path.join(R, f"lres_seed0_a{a}.json")))["val_combined"] for a in ("0.5", "1.0")}
out = dict(alpha=float(alpha), alpha_sweep_val=sweep, pairs=[])
for seed in (0, 1):
    r = json.load(open(os.path.join(R, f"lres_seed{seed}_a{alpha}.json")))
    b = base[f"core{seed}"]
    rel = (b["mixed"] - r["test_combined"]) / b["mixed"]
    out["pairs"].append(dict(seed=seed, combined_test=r["test_combined"], core_alone_test=r["test_core_alone"],
                             baseline_mixed_test=b["mixed"], baseline_core_alone_test=b["core"], improvement=rel,
                             passes=bool(r["test_combined"] <= 0.99 * b["mixed"])))
    print(f"seed {seed} (alpha {alpha}): logit-space model {r['test_combined']:.4f} (its core alone {r['test_core_alone']:.4f}) | "
          f"baseline mixed afterwards {b['mixed']:.4f} (core alone {b['core']:.4f}) | {100 * rel:+.2f} % (bar: >= +1.00 %)")
out["verdict"] = "PASS" if all(p["passes"] for p in out["pairs"]) else "FAIL"
json.dump(out, open(os.path.join(R, "t3b2.json"), "w"), indent=1)
print(f"alpha chosen on seed-0 validation: {sweep}")
print(f"\nT3b' verdict: {out['verdict']}")
