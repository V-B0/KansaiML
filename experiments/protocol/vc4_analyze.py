"""VC4's verdict (KANSAI_PROTOCOL.md, Track VC, frozen): for Branched and for Separate, PASS if the mean routed test loss
over seeds 1-3 is below Dense's and lower in all 3 seeds, PARTIAL if only the mean is lower, otherwise FAIL.
    python vc4_analyze.py [results/vc]"""
import json, os, sys

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "vc")
runs = [json.load(open(os.path.join(d, f"vc4_seed{s}.json"))) for s in (1, 2, 3)]
dense = [r["dense"] for r in runs]
mean = lambda xs: sum(xs) / len(xs)
out = dict(dense=dense, dense_mean=mean(dense), shares=runs[0]["shares"], routed_share=runs[0]["routed_share"])
for arm in ("branched", "separate"):
    xs = [r[arm]["routed"] for r in runs]
    wins = sum(x < y for x, y in zip(xs, dense))
    lower = mean(xs) < mean(dense)
    out[arm] = dict(routed=xs, mean=mean(xs), seeds_lower=wins, vs_dense=(mean(xs) - mean(dense)) / mean(dense),
                    average_of_4=[r[arm]["average_of_4"] for r in runs],
                    verdict="PASS" if lower and wins == 3 else "PARTIAL" if lower else "FAIL")
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(d, "vc4_verdict.json"), "w"), indent=1)
