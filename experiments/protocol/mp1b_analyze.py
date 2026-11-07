"""MP1b's verdict from results/mp1b (KANSAI_PROTOCOL.md): speed, memory, quality and correctness bars."""
import json, os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mp1b")
def load(fw):
    out = []
    for s in (1, 2, 3):
        f = f"{D}/{fw}_s{s}.json"
        if os.path.exists(f):
            out.append(json.load(open(f)))
    return out
summary = {}
for fw in ("kansai", "mlx", "torch"):
    rs = load(fw)
    if len(rs) < 3:
        summary[fw] = dict(runs=len(rs), fits=False)
        continue
    summary[fw] = dict(runs=3, fits=True, step_s=float(np.median([r["median_step_s"] for r in rs])),
                       tokens_per_s=float(np.median([r["tokens_per_s"] for r in rs])),
                       peak_live_gb=float(max(r["peak_live_bytes"] for r in rs)) / 2**30,
                       valid_before=float(np.mean([r["valid_before"] for r in rs])),
                       valid_after=float(np.mean([r["valid_after"] for r in rs])),
                       valid_after_by_seed=[r["valid_after"] for r in rs],
                       finite=all(np.isfinite(r["losses"]).all() for r in rs),
                       footprint_gb=float(max(r["phys_footprint_peak_bytes"] for r in rs)) / 2**30, label=rs[0]["label"])
others = [fw for fw in ("mlx", "torch") if summary[fw]["fits"]]
verdict = dict(summary=summary, compared_with=others)
k = summary["kansai"]
if k["fits"] and others:
    fastest = min(summary[f]["step_s"] for f in others)
    lowest = min(summary[f]["peak_live_gb"] for f in others)
    best = min(summary[f]["valid_after"] for f in others)
    bars = dict(speed=dict(ratio=k["step_s"] / fastest, bar="<= 1.25", passed=k["step_s"] <= 1.25 * fastest),
                memory=dict(ratio=k["peak_live_gb"] / lowest, bar="<= 0.8", passed=k["peak_live_gb"] <= 0.8 * lowest),
                quality=dict(ratio=k["valid_after"] / best, bar="<= 1.01", passed=k["valid_after"] <= 1.01 * best),
                finite=dict(passed=all(summary[f]["finite"] for f in ["kansai"] + others)))
    if summary["torch"]["fits"]:
        rel = abs(k["valid_before"] - summary["torch"]["valid_before"]) / summary["torch"]["valid_before"]
        bars["correctness"] = dict(rel_diff_vs_transformers=rel, bar="<= 0.005", passed=rel <= 0.005)
    else:
        bars["correctness"] = dict(passed=False, note="PyTorch's arm did not fit: no reference")
    verdict["bars"] = bars
    verdict["verdict"] = "PASS" if all(b["passed"] for b in bars.values()) else "FAIL"
else:
    verdict["verdict"] = "FAIL (Kansai's arm missing)" if not k["fits"] else "FAIL (no other arm fit)"
verdict["voids"] = open(f"{D}/void.log").read().strip().splitlines() if os.path.exists(f"{D}/void.log") else []
json.dump(verdict, open(f"{D}/mp1b_verdict.json", "w"), indent=1)
print(json.dumps(verdict, indent=1))
