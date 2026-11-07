"""E1b (KANSAI_PROTOCOL.md 12.2, frozen; amendment 1).
    python e1b_analyze.py sweep S    -> the selection sweep's GPU-window counts for config S (rule - 2 .. batch - 1)
    python e1b_analyze.py pick S     -> the fastest split of the sweep
    python e1b_analyze.py verdict"""
import json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, os.environ.get("E1B_DIR", os.path.join("results", "e1b")))
sys.path.insert(0, HERE)
from t0_train_bench import CONFIGS
load = lambda f: json.load(open(os.path.join(R, f)))
med = lambda c, m: st.median(load(f"{c}_{m}_run{r}.json")["s_per_step"] for r in (1, 2, 3))


def rule(c):
    vc, vg = 1 / med(c, "cpu"), 1 / med(c, "gpu")
    return int(round(CONFIGS[c]["batch"] * vg / (vc + vg)))


def sweep(c):
    return list(range(max(1, rule(c) - 2), CONFIGS[c]["batch"]))


if sys.argv[1] == "sweep":
    print(" ".join(str(g) for g in sweep(sys.argv[2])))
elif sys.argv[1] == "pick":
    c = sys.argv[2]
    print(min(sweep(c), key=lambda g: load(f"{c}_sweep_g{g}.json")["s_per_step"]))
else:
    out = dict(configs={})
    for c in ("S", "M"):
        tc, tg, tb = med(c, "cpu"), med(c, "gpu"), med(c, "both")
        g = load(f"{c}_both_run1.json")["gpu_windows"]
        sw = {gw: load(f"{c}_sweep_g{gw}.json")["s_per_step"] for gw in sweep(c)}
        out["configs"][c] = dict(cpu_s=tc, gpu_s=tg, both_s=tb, rule=rule(c), gpu_windows=g, sweep=sw,
                                 speedup=tg / tb, ceiling=1 + tg / tc, both_runs=[load(f"{c}_both_run{r}.json")["s_per_step"] for r in (1, 2, 3)])
        print(f"{c}: CPU alone {tc:.3f} s/step | GPU alone {tg:.3f} s | both (GPU {g} of {CONFIGS[c]['batch']} windows; rule {rule(c)}) "
              f"{tb:.3f} s | {tg / tb:.3f}x the GPU alone (ceiling {1 + tg / tc:.2f}x)")
        print(f"   sweep: " + ", ".join(f"{gw}: {v:.3f}" for gw, v in sw.items()))
    chk = load("check_S.json")
    out.update(check_max_abs_diff=chk["max_abs_diff"], check_passes=chk["passes"], check_gpu_windows=chk["gpu_windows"])
    print(f"correctness (S, GPU {chk['gpu_windows']} windows): largest absolute loss difference over 20 steps "
          f"{chk['max_abs_diff']:.2e} (bar <= 1e-3)")
    sp = [out["configs"][c]["speedup"] for c in ("S", "M")]
    if not chk["passes"]:
        v = "FAIL"
    elif all(x >= 1.15 for x in sp):
        v = "PASS"
    elif all(x >= 1.05 for x in sp) or any(x >= 1.15 for x in sp):
        v = "PARTIAL"
    else:
        v = "FAIL"
    e1 = ("PASS" if all(x >= 1.5 for x in sp) else "PARTIAL" if all(x >= 1.2 for x in sp) else "FAIL") if chk["passes"] else "FAIL"
    out.update(verdict=v, e1_original_grade=e1)
    json.dump(out, open(os.path.join(R, "e1b.json"), "w"), indent=1)
    print(f"\nE1b verdict: {v} (>= 1.15x on both to pass; >= 1.05x on both or >= 1.15x on one for a partial)")
    print(f"against E1's original grades (1.5x / 1.2x): {e1}")
