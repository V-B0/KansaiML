"""X1's learning-rate choice (--pick ARM) and verdict from results/x1."""
import json, os, statistics, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "x1")
LRS, ARMS, SEEDS = (0.004, 0.008), ("dense", "moe16", "moe64", "shared16"), (0, 1, 2, 3)
load = lambda arm, lr, seed, tag="": json.load(open(os.path.join(R, f"{arm}_lr{lr}_seed{seed}{tag}.json")))
best = lambda arm: min(LRS, key=lambda lr: load(arm, lr, 0)["val"])
if len(sys.argv) > 2 and sys.argv[1] == "--pick":
    print(best(sys.argv[2]))
    raise SystemExit
v = {arm: [load(arm, best(arm), s)["val"] for s in SEEDS] for arm in ARMS}
mean = {arm: statistics.mean(x) for arm, x in v.items()}
gain = {arm: (mean["dense"] - mean[arm]) / mean["dense"] for arm in ARMS}
every = {arm: all(a < b for a, b in zip(v[arm], v["dense"])) for arm in ARMS}
a = any(gain[arm] >= 0.01 and every[arm] for arm in ("moe16", "moe64"))
b = gain["shared16"] >= -0.005
sample = {arm: load(arm, best(arm), 0) for arm in ARMS}
out = dict(verdict="PASS" if a and b else "PARTIAL" if a or b else "FAIL", a=a, b=b, lr={arm: best(arm) for arm in ARMS}, val=v, mean=mean, gain=gain, every_seed=every,
           math={arm: sample[arm]["math"] / sample["dense"]["math"] for arm in ARMS}, stored={arm: sample[arm]["stored"] for arm in ARMS}, wall={arm: statistics.mean(load(arm, best(arm), s)["wall"] for s in SEEDS) for arm in ARMS},
           loads={arm: sample[arm]["loads"] for arm in ARMS})
long = {}
for arm in ("dense", "moe64"):
    try:
        long[arm] = [load(arm, best(arm), s, "_120M")["val"] for s in (0, 1)]
    except FileNotFoundError:
        pass
out["tokens_120M"] = long
json.dump(out, open(os.path.join(R, "x1_verdict.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
