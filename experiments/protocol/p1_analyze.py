"""P1-lite verdict from results/p1/*.json, against the thresholds frozen in KANSAI_PROTOCOL.md (section 7)."""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", "p1", "P1_*.json")))]
if not runs:
    sys.exit("no results yet")
by = {}
for r in runs:
    by.setdefault(r["slots"], []).append(r)
ref = [r["val_loss"] for r in by.get(0, [])]
print(f"{'slots':>9} {'seeds':>5} {'val loss (mean ± sd)':>22} {'ppl':>8} {'vs no-memory':>13} {'fill>=1':>8} {'fill>=10':>9} {'acc/slot':>9}")
means = {}
for n in sorted(by):
    L = [r["val_loss"] for r in by[n]]
    means[n] = float(np.mean(L))
    d = f"{100 * (np.mean(L) - np.mean(ref)) / np.mean(ref):+.2f} %" if ref and n else ""
    f1 = np.mean([r["fill_ge1"] for r in by[n]]) if n else None
    f10 = np.mean([r["fill_ge10"] for r in by[n]]) if n else None
    acc = np.mean([r["mean_accesses_per_slot"] for r in by[n]]) if n else None
    print(f"{n:>9,} {len(L):>5} {np.mean(L):>12.4f} ± {np.std(L):5.4f} {math.exp(np.mean(L)):>8.2f} {d:>13} "
          + (f"{100 * f1:7.1f}% {100 * f10:8.1f}% {acc:9.0f}" if n else "        -         -         -"))
grid = [n for n in sorted(means) if n]
print()
if len(grid) >= 2:
    steps_ok = True
    for a, b in zip(grid, grid[1:]):
        rise = (means[b] - means[a]) / means[a]
        ok = rise <= 0.0025
        steps_ok &= ok
        print(f"N {a:>9,} -> {b:>9,}: change {100 * (means[b] - means[a]) / means[a]:+.2f} %  {'ok' if ok else 'RISE > 0.25 %'}")
    total = (means[grid[0]] - means[grid[-1]]) / means[grid[0]]
    print(f"\ntotal improvement N={grid[0]:,} -> N={grid[-1]:,}: {100 * total:.2f} %  (seeds: {[len(by[n]) for n in grid]})")
    verdict = "PASS" if steps_ok and total >= 0.05 else "PARTIAL" if 0.02 <= total < 0.05 and steps_ok else "FAIL"
    complete = all(len(by[n]) >= 3 for n in grid) and len(grid) == 6
    print(f"P1-lite verdict: {verdict}" + ("" if complete else "  (INCOMPLETE grid or fewer than 3 seeds: provisional)"))
