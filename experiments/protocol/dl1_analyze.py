"""DL1's verdict from results/dl1, against MX1's single-machine dense runs (results/x1, lr 0.004, 30 M tokens)."""
import json, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
R, X = os.path.join(HERE, "results", "dl1"), os.path.join(HERE, "results", "x1")
SEEDS = (0, 1, 2, 3)
load = lambda d, name: json.load(open(os.path.join(d, name)))
base = [load(X, f"dense_lr0.004_seed{s}.json")["val"] for s in SEEDS]
dil = [load(R, f"diloco_h100_seed{s}.json")["val"] for s in SEEDS]
gap = statistics.mean(dil) / statistics.mean(base) - 1
out = dict(verdict="PASS" if gap <= 0.02 else "FAIL", gap=gap, single=base, diloco_h100=dil, mean_single=statistics.mean(base), mean_diloco=statistics.mean(dil))
for name, pattern, seeds in (("dp_batch64", "dp_seed{}.json", SEEDS), ("diloco_h500", "diloco_h500_seed{}.json", (0, 1))):
    try:
        v = [load(R, pattern.format(s))["val"] for s in seeds]
        out[name] = dict(val=v, gap=statistics.mean(v) / statistics.mean([base[s] for s in seeds]) - 1)
    except FileNotFoundError:
        pass
out["syncs"] = load(R, "diloco_h100_seed0.json")["syncs"]
out["single_machine_syncs_equivalent"] = load(X, "dense_lr0.004_seed0.json")["steps"]
json.dump(out, open(os.path.join(R, "dl1_verdict.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
