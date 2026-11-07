"""HZ4 verdict: test-split gain at a 50 MB file for D1 and D10 (interpolated in log size), frozen bar +0.5 points."""
import glob, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results", "hz4")
R = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, "D*_m*.json")) if "direct" not in f]
def at50(size, split="test"):
    pts = sorted((r["file_bytes"] / 1e6, r[f"gain_{split}"]) for r in R if r["size"] == size)
    for (s0, g0), (s1, g1) in zip(pts, pts[1:]):
        if s0 <= 50 <= s1:
            return g0 + (g1 - g0) * (math.log(50) - math.log(s0)) / (math.log(s1) - math.log(s0)), False
    near = min(pts, key=lambda p: abs(math.log(p[0] / 50)))
    return near[1], True
print(f"{'size':>4} {'tokens':>14} {'m':>5} {'file MB':>8} {'valid':>7} {'test':>7}")
for r in sorted(R, key=lambda r: (r["tokens"], -r["m"])):
    print(f"{r['size']:>4} {r['tokens']:14,} {r['m']:5d} {r['file_bytes'] / 1e6:8.1f} {r['gain_valid']:6.2f}% {r['gain_test']:6.2f}%")
print()
res = {}
for size in ("D1", "D3", "D10"):
    if any(r["size"] == size for r in R):
        g, flag = at50(size); res[size] = g
        print(f"{size}: test gain at a 50 MB file {g:.2f} %" + ("  (FLAG: 50 MB not bracketed; nearest point used)" if flag else ""))
print("WikiText-B knowledge file of 46.8 MB (HZ1b): 6.69 % on test")
if "D1" in res and "D10" in res:
    d = res["D10"] - res["D1"]
    print(f"\nD10 - D1 at 50 MB: {d:+.2f} points (bar +0.50)  ->  HZ4 verdict: {'PASS' if d >= 0.5 else 'FAIL'}")
lk = os.path.join(OUT, "leak.json")
if os.path.exists(lk):
    l = json.load(open(lk)); print(f"leak check: {100 * l['valid']:.1f} % of validation and {100 * l['test']:.1f} % of test 16-grams occur in D10 (B: 3.8 % on validation; flag above 7.6 %)")
