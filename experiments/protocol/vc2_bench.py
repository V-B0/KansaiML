"""VC2 (KANSAI_PROTOCOL.md, Track VC, frozen): what does exactness on every chip cost? MX1's dense training step on the
CPU in the portable build (Kansai's own loops) against the normal build (Accelerate), in 5 alternating runs, each after 3
warm-up steps; median step times. The portable build takes 3 timed steps per run, the normal one 20. Added 2026-11-03:
the fixed-order mode (--fixed-pkg, KANSAI_FIXED_ORDER=1), 20 steps, judged against VC2's bar, and the same with its
NEON kernel forced (KANSAI_FIXED_SME=0), reported.
    python vc2_bench.py --all --pkg PORTABLE_DIR [--fixed-pkg FIXED_DIR] --tokens F --out OUT
    python vc2_bench.py --steps N [--pkg DIR] --tokens F   one run's step times, printed as JSON"""
import argparse, json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if "--pkg" in sys.argv and "--all" not in sys.argv:
    sys.path.insert(0, os.path.abspath(sys.argv[sys.argv.index("--pkg") + 1]))
else:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np


def one_run(steps, tokens_file):
    import kansai
    from kansai import optim
    sys.path.insert(0, HERE)
    from x1_train import BATCH, LM, T
    from dl1_train import step
    kansai.use_gpu(False)
    tokens = np.fromfile(tokens_file, np.uint16)
    model = LM("dense", 7000)
    params = model.parameters()
    opt = optim.AdamW(params, lr=0.004, betas=(0.9, 0.95), weight_decay=0.1)
    times = []
    for k in range(3 + steps):
        at = np.random.default_rng([7000, k]).integers(0, len(tokens) - T - 1, BATCH)
        w = np.stack([tokens[i:i + T + 1] for i in at]).astype(np.int64)
        t = time.perf_counter()
        step(model, params, opt, w)
        if k >= 3:
            times.append(time.perf_counter() - t)
    fixed = getattr(kansai._core, "fixed_order", lambda: False)()
    return dict(core=kansai._core.__file__, times=times, fixed_order=fixed, sme=fixed and kansai._core.fixed_sme())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true"); ap.add_argument("--pkg"); ap.add_argument("--tokens", required=True)
    ap.add_argument("--steps", type=int); ap.add_argument("--out"); ap.add_argument("--fixed-pkg")
    a = ap.parse_args()
    if not a.all:
        print(json.dumps(one_run(a.steps, a.tokens)))
        return
    arms = [("normal", 20, None, {}), ("portable", 3, a.pkg, {})]
    if a.fixed_pkg:
        arms += [("fixed", 20, a.fixed_pkg, {"KANSAI_FIXED_ORDER": "1"}),
                 ("fixed-neon", 20, a.fixed_pkg, {"KANSAI_FIXED_ORDER": "1", "KANSAI_FIXED_SME": "0"})]
    runs = {name: [] for name, *_ in arms}
    for i in range(5):
        for build, steps, pkg, env in arms:
            cmd = [sys.executable, __file__, "--steps", str(steps), "--tokens", a.tokens] + (["--pkg", pkg] if pkg else [])
            r = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True, env=dict(os.environ, **env)).stdout.strip().splitlines()[-1])
            runs[build].append(r)
            print(f"run {i} {build}: median {statistics.median(r['times']):.3f}s ({r['core']})", flush=True)
    med = {b: statistics.median([statistics.median(r["times"]) for r in rs]) for b, rs in runs.items()}
    res = dict(test="VC2", median_step=med, ratio=med["portable"] / med["normal"], runs=runs)
    if a.fixed_pkg:
        res.update(fixed_ratio=med["fixed"] / med["normal"], fixed_neon_ratio=med["fixed-neon"] / med["normal"])
        res["verdict_time"] = "PASS" if res["fixed_ratio"] <= 1.6 else "FAIL"  # bit-identity comes from VC1's fixed runs
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
