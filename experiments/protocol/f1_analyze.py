"""F1 and F2's verdicts from results/f1. Prints the frameworks' medians; with --pick, only the framework F2's quality run should use, or nothing."""
import glob, json, os, statistics, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "f1")


def med(pat):
    v = []
    for f in sorted(glob.glob(os.path.join(R, pat))):
        d = json.load(open(f))
        v.append(d["kansai"]["s_per_step"] if "kansai" in d else d["s_per_step"])
    assert len(v) == 3, (pat, v)
    return statistics.median(v)


t = {(fw, dt, dev, c): med(f"{fw}_{dt}_{dev}_{c}_run*.json") for c in "SM" for fw, dt, dev in (("kansai", "float32", "gpu"), ("mlx", "float32", "gpu"), ("mlx", "float16", "gpu"), ("torch", "float32", "gpu"), ("torch", "float16", "gpu"), ("kansai", "float32", "cpu"), ("mlx", "float32", "cpu"), ("torch", "float32", "cpu"))}
gain = {fw: min(t[fw, "float32", "gpu", c] / t[fw, "float16", "gpu", c] for c in "SM") for fw in ("mlx", "torch")}
best = max(gain, key=gain.get)
if "--pick" in sys.argv:
    print(best if gain[best] >= 1.5 else "")
    raise SystemExit
versus = {c: t["mlx", "float32", "gpu", c] / t["kansai", "float32", "gpu", c] for c in "SM"}
out = dict(s_per_step={"/".join(k): v for k, v in t.items()}, kansai_vs_mlx=versus, F1="PASS" if min(versus.values()) >= 0.8 else "FAIL", float16_gain=gain, kansai_vs_torch={c: t["torch", "float32", "gpu", c] / t["kansai", "float32", "gpu", c] for c in "SM"})
quality = {}
if gain[best] >= 1.5:
    for c in "SM":
        v = {dt: [json.load(open(os.path.join(R, f"train_{best}_{dt}_{c}_seed{s}.json"))) for s in (1, 2)] for dt in ("float32", "float16")}
        a, b = (statistics.mean(r["val"] for r in v[dt]) for dt in ("float32", "float16"))
        quality[c] = dict(float32=a, float16=b, off=abs(b - a) / a, finite=all(r["finite"] for rs in v.values() for r in rs), wall={dt: statistics.mean(r["wall"] for r in v[dt]) for dt in v})
    out["quality"] = quality
    out["F2"] = "PASS" if all(q["off"] <= 0.01 and q["finite"] for q in quality.values()) else "FAIL"
else:
    out["F2"] = "FAIL"
json.dump(out, open(os.path.join(R, "f1_verdict.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
