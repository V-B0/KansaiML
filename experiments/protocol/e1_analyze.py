"""E1 (KANSAI_PROTOCOL.md 12.2, frozen).
    python e1_analyze.py split     -> GPU windows for config S from the single-engine medians
    python e1_analyze.py verdict"""
import json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "e1")
med = lambda m: st.median(json.load(open(os.path.join(R, f"S_{m}_run{r}.json")))["s_per_step"] for r in (1, 2, 3))
if sys.argv[1] == "split":
    vc, vg = 1 / med("cpu"), 1 / med("gpu")
    print(int(round(32 * vg / (vc + vg))))
else:
    tc, tg, tb = med("cpu"), med("gpu"), med("both")
    chk = json.load(open(os.path.join(R, "check_S.json")))
    speedup = tg / tb                       # tokens/s of both together over the faster single engine (the GPU)
    split = json.load(open(os.path.join(R, "S_both_run1.json")))["gpu_windows"]
    out = dict(cpu_s=tc, gpu_s=tg, both_s=tb, gpu_windows=split, speedup_over_gpu=speedup, speedup_over_cpu=tc / tb,
               check_max_abs_diff=chk["max_abs_diff"], check_passes=chk["passes"])
    print(f"config S: CPU alone {tc:.3f} s/step | GPU alone {tg:.3f} s | both together (GPU {split} of 32 windows) {tb:.3f} s | "
          f"{speedup:.2f}x the GPU alone, {tc / tb:.2f}x the CPU alone")
    print(f"correctness: largest absolute loss difference over 20 steps {chk['max_abs_diff']:.2e} (bar <= 1e-3)")
    out["verdict"] = ("PASS" if speedup >= 1.5 else "PARTIAL" if speedup >= 1.2 else "FAIL") if chk["passes"] else "FAIL"
    json.dump(out, open(os.path.join(R, "e1.json"), "w"), indent=1)
    print(f"\nE1 verdict: {out['verdict']} (>= 1.5x the faster engine to pass, >= 1.2x for a partial; correctness required)")
