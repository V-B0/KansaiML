"""P3-lite verdict from results/p3/*.json against the thresholds frozen in KANSAI_PROTOCOL.md (section 7)."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def load(n):
    p = os.path.join(HERE, "results", "p3", n + ".json")
    return json.load(open(p)) if os.path.exists(p) else None
def gains(r): return [100 * c["gain"] for c in r["cores"]]
real, shuf = load("real_big"), load("shuffled_big")
if real is None:
    raise SystemExit("no results yet")
core_losses = [c["core_loss"] for c in real["cores"]]
print(f"core alone (A only, 3 seeds): {np.mean(core_losses):.4f} ± {np.std(core_losses):.4f}")
if "leak_fraction_valid_16grams_in_B" in real:
    print(f"leak check: {100 * real['leak_fraction_valid_16grams_in_B']:.1f} % of sampled validation 16-grams occur in B")
print(f"\n{'arm':32} {'mixed loss':>10} {'gain':>8}   per core")
def row(name, r):
    m = np.mean([c["mixed_loss"] for c in r["cores"]]); g = gains(r)
    print(f"{name:32} {m:10.4f} {np.mean(g):7.2f} %   " + ", ".join(f"{x:.2f}" for x in g))
    return np.mean(g)
g_real = row("real, full B, big tables (2.6 GB)", real)
g_shuf = row("CONTROL shuffled B", shuf) if shuf else None
for n, label in (("real_20", "real, 2^20 cells"), ("real_23", "real, 2^23 cells")):
    r = load(n)
    if r: row(label, r)
for f in ("0.03", "0.1", "0.3", "0.6"):
    r = load(f"real_big_frac{f}")
    if r: row(f"real, {float(f) * 100:g} % of B", r)
ab = load("coreAB_seed0")
if ab:
    ref = ab["val_loss"]; c0 = real["cores"][0]["core_loss"]; m0 = real["cores"][0]["mixed_loss"]
    print(f"\nreference (seed 0): core trained on A+B by gradient {ref:.4f}; core alone {c0:.4f}; core + free counts {m0:.4f}"
          f" -> counts capture {100 * (c0 - m0) / (c0 - ref):.0f} % of the gradient gain")
print()
invalid = []
for name, r in (("real_big", real), ("shuffled_big", shuf), ("real_20", load("real_20")), ("real_23", load("real_23"))):
    if r and r.get("audit"):
        au = r["audit"]
        print(f"validity audit {name}: {au['n']} validation contexts, sum of p_mem over the vocabulary: max {au['max']:.3f}, mean {au['mean']:.3f}, "
              f"{100 * au['frac_over_1_001']:.2f} % above 1.001   (evicted counts {r.get('evicted_mass', 0):,})")
        if au["frac_over_1_001"] > 0.01:
            invalid.append(name)
if invalid:
    raise SystemExit(f"INVALID: the normalisation audit failed for {invalid}; gains are not reported (frozen amendment 1)")
if g_shuf is not None:
    verdict = "FAIL" if (g_real < 2 or g_shuf >= 1) else "PASS" if g_real >= 5 else "PARTIAL"
    print(f"primary gain {g_real:.2f} % (pass >= 5 %), control gain {g_shuf:.2f} % (must be < 1 %)  ->  P3-lite verdict: {verdict}")
else:
    print(f"primary gain {g_real:.2f} %; control not run yet")
