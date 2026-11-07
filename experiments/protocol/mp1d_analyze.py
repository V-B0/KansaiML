"""MP1d's verdict from results/mp1d/*.json against MP1b's frozen Kansai runs (bars in KANSAI_PROTOCOL.md, MP1d).

    python3 mp1d_analyze.py      # writes results/mp1d/mp1d_verdict.json and prints it"""

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "mp1d")
MP1B = os.path.join(HERE, "results", "mp1b")
GB = 2**30


def load(fw, seed, base=None):
    p = os.path.join(base or OUT, f"{fw}_s{seed}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    runs = {fw: [load(fw, s) for s in (1, 2, 3)] for fw in ("kansai", "mlx")}
    complete = all(r is not None for rs in runs.values() for r in rs)
    bars = {}
    if not complete:
        missing = [f"{fw}_s{i + 1}" for fw, rs in runs.items() for i, r in enumerate(rs) if r is None]
        verdict = dict(test="MP1d", verdict="FAIL", reason="runs missing (void twice or failed)", missing=missing)
        json.dump(verdict, open(os.path.join(OUT, "mp1d_verdict.json"), "w"), indent=1)
        print(json.dumps(verdict, indent=1))
        return
    step = {fw: float(np.median([r["median_step_s"] for r in rs])) for fw, rs in runs.items()}
    peak = {fw: max(r["peak_live_bytes"] for r in rs) for fw, rs in runs.items()}
    ratio = step["kansai"] / step["mlx"]
    bars["1_speed"] = dict(passed=ratio <= 1.00, kansai_step_s=step["kansai"], mlx_step_s=step["mlx"],
                           kansai_over_mlx=ratio, kansai_speed_vs_mlx=1 / ratio)
    same = {}
    for seed, r in zip((1, 2, 3), runs["kansai"]):
        ref = load("kansai", seed, MP1B)
        same[seed] = dict(losses=r["losses"] == ref["losses"], valid_before=r["valid_before"] == ref["valid_before"],
                          valid_after=r["valid_after"] == ref["valid_after"], steps=len(r["losses"]))
    bars["2_same_bits_as_mp1b"] = dict(passed=all(all(v for k, v in d.items() if k != "steps") for d in same.values()),
                                       seeds=same)
    mem = peak["kansai"] / peak["mlx"]
    bars["3_memory"] = dict(passed=mem <= 0.8, kansai_peak_gb=peak["kansai"] / GB, mlx_peak_gb=peak["mlx"] / GB,
                            ratio=mem)
    finite = all(math.isfinite(x) for rs in runs.values() for r in rs
                 for x in r["losses"] + [r["valid_before"], r["valid_after"]])
    bars["4_finite"] = dict(passed=finite)
    mp1b_step = {fw: float(np.median([load(fw, s, MP1B)["median_step_s"] for s in (1, 2, 3)])) for fw in ("kansai", "mlx")}
    reported = dict(
        by_seed={fw: [dict(seed=r["seed"], median_step_s=r["median_step_s"], tokens_per_s=r["tokens_per_s"],
                           peak_live_gb=r["peak_live_bytes"] / GB, valid_after=r["valid_after"],
                           swap_growth_mb=r["swap_mb_after"] - r["swap_mb_before"],
                           available_mb_start=r.get("available_mb_start")) for r in rs] for fw, rs in runs.items()},
        mp1b_step_s=mp1b_step, change_since_mp1b={fw: step[fw] / mp1b_step[fw] for fw in step},
        mlx_losses_equal_mp1b=[r["losses"] == load("mlx", s, MP1B)["losses"] for s, r in zip((1, 2, 3), runs["mlx"])],
        valid_after_mean={fw: float(np.mean([r["valid_after"] for r in rs])) for fw, rs in runs.items()})
    verdict = dict(test="MP1d", verdict="PASS" if all(b["passed"] for b in bars.values()) else "FAIL", bars=bars,
                   reported=reported)
    json.dump(verdict, open(os.path.join(OUT, "mp1d_verdict.json"), "w"), indent=1)
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
