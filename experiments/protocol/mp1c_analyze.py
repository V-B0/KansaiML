"""MP1c's verdict from results/mp1c/runs.json and the runs' JSON files (bars in KANSAI_PROTOCOL.md, MP1c).

    python3 mp1c_analyze.py      # writes results/mp1c/mp1c_verdict.json and prints it"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "mp1c")
GB = 2**30


def main():
    runs = json.load(open(os.path.join(OUT, "runs.json")))
    arms = {}
    for r in runs:
        arms.setdefault(r["arm"], []).append(r)
    fits = {a: any(r["outcome"] == "ok" for r in rs) for a, rs in arms.items()}
    res = {a: json.load(open(os.path.join(OUT, f"{a}.json"))) for a, ok in fits.items() if ok}

    def checkpoint_loss(arm):
        if arm in res:
            return res[arm]["valid_before"]
        return next((r["valid_before"] for r in arms.get(arm, []) if r["valid_before"] is not None), None)

    bars = {}
    bars["1_kansai_fits"] = dict(passed=fits.get("kansai", False),
                                 attempts=[r["outcome"] for r in arms.get("kansai", [])])
    others = {a: dict(fits=fits.get(a, False), attempts=[(r["outcome"], r["steps_done"]) for r in arms.get(a, [])])
              for a in ("mlx", "torch")}
    bars["2_others_standard_do_not_fit"] = dict(passed=not any(o["fits"] for o in others.values()), arms=others)

    k0 = res["kansai"]["valid_before"] if "kansai" in res else None
    t0 = checkpoint_loss("torch")
    t0_from = "torch"
    if t0 is None:
        t0, t0_from = checkpoint_loss("torch_ckpt"), "torch_ckpt"
    rel = abs(k0 - t0) / t0 if k0 is not None and t0 is not None else None
    bars["3_correctness"] = dict(passed=rel is not None and rel <= 0.005, kansai=k0, pytorch=t0, pytorch_from=t0_from,
                                 relative=rel)

    refs = {a: res[a]["valid_after"] for a in ("mlx_ckpt", "torch_ckpt", "mlx", "torch") if a in res}
    if "kansai" not in res:
        bars["4_quality"] = dict(passed=False, reason="Kansai's arm did not complete")
    elif refs:
        best = min(refs, key=refs.get)
        ratio = res["kansai"]["valid_after"] / refs[best]
        bars["4_quality"] = dict(passed=ratio <= 1.01, kansai=res["kansai"]["valid_after"], best_other=best,
                                 best_other_loss=refs[best], ratio=ratio, others=refs)
    else:
        k = res["kansai"]
        bars["4_quality"] = dict(passed=k["valid_after"] < k["valid_before"], reason="no other arm completed: "
                                 "Kansai's validation loss must fall", before=k["valid_before"], after=k["valid_after"])

    finite = all(math.isfinite(x) for r in res.values() for x in r["losses"] + [r["valid_before"], r["valid_after"]])
    bars["5_finite"] = dict(passed=bool(res) and finite)

    table = {a: dict(median_step_s=r["median_step_s"], tokens_per_s=r["tokens_per_s"],
                     peak_live_gb=r["peak_live_bytes"] / GB, footprint_gb=r["phys_footprint_peak_bytes"] / GB,
                     valid_before=r["valid_before"], valid_after=r["valid_after"],
                     swap_growth_mb=r["swap_mb_after"] - r["swap_mb_before"], label=r["label"]) for a, r in res.items()}
    speed = {}
    if "kansai" in res:
        for a in ("mlx_ckpt", "torch_ckpt", "mlx", "torch"):
            if a in res:
                speed[a] = res["kansai"]["median_step_s"] / res[a]["median_step_s"]
    verdict = dict(test="MP1c", verdict="PASS" if all(b["passed"] for b in bars.values()) else "FAIL", bars=bars,
                   reported=dict(arms=table, kansai_step_over_other_step=speed,
                                 not_fitting={a: arms[a] for a in arms if not fits[a]}))
    json.dump(verdict, open(os.path.join(OUT, "mp1c_verdict.json"), "w"), indent=1)
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
