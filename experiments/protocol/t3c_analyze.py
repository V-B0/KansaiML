"""T3c verdict (KANSAI_PROTOCOL.md 12.2, frozen).   python t3c_analyze.py [best S|M]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
FS = (0.2, 0.4, 0.6)
BASE = {"S": "adamw_S_lr0.012_seed{}", "M": "adamw_M_lr0.008_seed{}"}
g = lambda z, f, s: json.load(open(os.path.join(R, "t3c", f"{z}_f{f}_seed{s}.json")))
base = lambda z, s: json.load(open(os.path.join(R, "t3", BASE[z].format(s) + ".json")))["val_loss"]
best = lambda z: min(FS, key=lambda f: g(z, f, 0)["val_loss"])
if len(sys.argv) > 2:
    print(best(sys.argv[2])); sys.exit(0)
out = dict(sizes={})
wins = {}
for z in ("S", "M"):
    b = best(z)
    print(f"{z}: sweep on seed 0 (baseline {base(z, 0):.4f}): " + ", ".join(f"f={f} {g(z, f, 0)['val_loss']:.4f}" for f in FS) + f"; best f = {b}")
    pairs = {}
    for s in (0, 1):
        r = g(z, b, s)
        pairs[s] = dict(growth=r["val_loss"], baseline=base(z, s), flops_ratio=r["flops_ratio"], half_steps=r["half_steps"], full_steps=r["full_steps"], after_stacking=r["loss_right_after_stacking"], seconds=r["seconds"])
        print(f"  seed {s}: growth {r['val_loss']:.4f} vs baseline {base(z, s):.4f} ({100 * (r['val_loss'] / base(z, s) - 1):+.2f} %), {r['flops_ratio']:.3f} x FLOPs, {r['half_steps']} + {r['full_steps']} steps")
    wins[z] = all(p["growth"] <= p["baseline"] for p in pairs.values())
    out["sizes"][z] = dict(best_f=b, sweep={f: g(z, f, 0)["val_loss"] for f in FS}, pairs=pairs, passes=wins[z])
v = "PASS" if all(wins.values()) else "PARTIAL" if any(wins.values()) else "FAIL"
out["verdict"] = v
json.dump(out, open(os.path.join(R, "t3c", "t3c.json"), "w"), indent=1)
print(f"\nT3c verdict: {v} (growth <= baseline at 0.83 x FLOPs: S {wins['S']}, M {wins['M']})")
