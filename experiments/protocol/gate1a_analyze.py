"""Gate 1(a) verdict from results/gate1a/*.json, against the thresholds frozen in KANSAI_PROTOCOL.md."""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", "gate1a", "*.json")))]
if not runs:
    sys.exit("no results yet")
def sel(size, s, ste=False):
    return [r for r in runs if r["size"] == size and abs(r["sparsity"] - s) < 1e-9 and r["ste"] == ste]
print(f"{'size':>4} {'sparsity':>9} {'mode':>7} {'seeds':>5} {'val loss (mean ± sd)':>22} {'ppl':>8} {'gap vs dense':>13}")
gaps = {}
for size in ("S", "M", "L"):
    dense = sel(size, 0.0)
    if not dense:
        continue
    d = np.mean([r["val_loss"] for r in dense])
    for s, ste in ((0.0, False), (0.5, False), (0.9, False), (0.99, False), (0.9, True)):
        rs = sel(size, s, ste)
        if not rs:
            continue
        L = [r["val_loss"] for r in rs]
        gap = (np.mean(L) - d) / d
        if not ste and s in (0.9, 0.99):
            gaps[(size, s)] = (gap, any(r["diverged"] for r in rs), len(rs))
        print(f"{size:>4} {s:>9.2f} {'ste' if ste else 'masked':>7} {len(rs):>5} {np.mean(L):>12.4f} ± {np.std(L):5.4f} {math.exp(np.mean(L)):>8.2f} {100 * gap:>11.2f} %")
print()
verdict = []
for s, lim in ((0.9, 0.02), (0.99, 0.05)):
    for size in ("S", "M", "L"):
        if (size, s) in gaps:
            g, div, n = gaps[(size, s)]
            ok = (g <= lim) and not div
            verdict.append((s, size, ok))
            print(f"s={s:4.2f} size {size}: gap {100 * g:6.2f} % vs limit {100 * lim:.0f} %  ({n} seed(s)){'  DIVERGED' if div else ''}  -> {'PASS' if ok else 'FAIL'}")
trend = True
for s in (0.9, 0.99):
    for a, b in (("S", "M"), ("M", "L")):
        if (a, s) in gaps and (b, s) in gaps:
            ga, gb = gaps[(a, s)][0], gaps[(b, s)][0]
            ok = gb <= ga + 0.005
            trend &= ok
            print(f"trend s={s:4.2f}: gap({b}) {100 * gb:6.2f} % <= gap({a}) {100 * ga:6.2f} % + 0.5 pp ?  -> {'PASS' if ok else 'FAIL'}")
p90 = all(ok for s, _, ok in verdict if s == 0.9) and any(s == 0.9 for s, _, _ in verdict)
p99 = all(ok for s, _, ok in verdict if s == 0.99) and any(s == 0.99 for s, _, _ in verdict)
print("\nOVERALL (on the runs finished so far):", "PASS" if p90 and p99 and trend else "PARTIAL" if p90 and trend else "FAIL")
