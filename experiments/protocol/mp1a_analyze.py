"""MP1a's verdict from results/mp1a (KANSAI_PROTOCOL.md): speed, memory and quality bars on the judged bf16 arms."""
import glob, json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mp1a")
ARMS = {"kansai": "kansai_bf16_s{}", "mlx": "mlx_bf16_compiled_s{}", "torch": "torch_bf16_s{}"}
runs = {a: [json.load(open(f"{D}/{p.format(s)}.json")) for s in (1, 2, 3) if os.path.exists(f"{D}/{p.format(s)}.json")]
        for a, p in ARMS.items()}
summary = {}
for a, rs in runs.items():
    if len(rs) < 3:
        summary[a] = dict(runs=len(rs), missing=True)
        continue
    summary[a] = dict(runs=3, step_s=float(np.median([r["median_step_s"] for r in rs])),
                      tokens_per_s=float(np.median([r["tokens_per_s"] for r in rs])),
                      peak_live_gb=float(max(r["peak_live_bytes"] for r in rs)) / 2**30,
                      valid_loss=float(np.mean([r["valid_loss"] for r in rs])),
                      valid_by_seed=[r["valid_loss"] for r in rs],
                      final_train_loss=float(np.mean([np.mean(r["losses"][-20:]) for r in rs])),
                      finite=all(np.isfinite(r["losses"]).all() for r in rs),
                      footprint_gb=float(max(r["phys_footprint_peak_bytes"] for r in rs)) / 2**30)
others = [a for a in ("mlx", "torch") if not summary[a].get("missing")]
verdict = dict(summary=summary)
if not summary["kansai"].get("missing") and others:
    k = summary["kansai"]
    fastest = min(summary[a]["step_s"] for a in others)
    lowest = min(summary[a]["peak_live_gb"] for a in others)
    best = min(summary[a]["valid_loss"] for a in others)
    bars = dict(speed=dict(ratio_vs_fastest=k["step_s"] / fastest, bar="<= 1.25", passed=k["step_s"] <= 1.25 * fastest),
                memory=dict(ratio_vs_lowest=k["peak_live_gb"] / lowest, bar="<= 0.8", passed=k["peak_live_gb"] <= 0.8 * lowest),
                quality=dict(ratio_vs_best=k["valid_loss"] / best, bar="<= 1.01", passed=k["valid_loss"] <= 1.01 * best),
                finite=dict(passed=all(summary[a]["finite"] for a in summary if not summary[a].get("missing"))))
    verdict["bars"] = bars
    verdict["verdict"] = "PASS" if all(b["passed"] for b in bars.values()) and len(others) == 2 else "FAIL"
reported = {}
for f in sorted(glob.glob(f"{D}/*_s1.json")):
    name = os.path.basename(f)[:-5]
    if any(name == p.format(1) for p in ARMS.values()):
        continue
    r = json.load(open(f))
    reported[name] = dict(step_s=r["median_step_s"], peak_live_gb=r["peak_live_bytes"] / 2**30, label=r["label"])
verdict["reported"] = reported
voids = open(f"{D}/void.log").read() if os.path.exists(f"{D}/void.log") else ""
verdict["voids"] = voids.strip().splitlines()
json.dump(verdict, open(f"{D}/mp1a_verdict.json", "w"), indent=1)
print(json.dumps(verdict, indent=1))
