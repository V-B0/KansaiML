"""C7 verdict from results/c7/*.json against the thresholds frozen in KANSAI_PROTOCOL.md (section 9.4)."""
import glob, json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def load(pat):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, pat)))]
arms = {k: [r["val_loss"] for r in load(f"results/c7/{k}_seed*.json")] for k in ("R", "E", "M")}
full30 = [r["val_loss"] for r in load("results/gate1a/S_masked_s0_seed*.json")]
cal = {15e6: load("results/c7/cal_15M.json"), 60e6: load("results/c7/cal_60M.json")}
print(f"{'arm':28} {'seeds':>5} {'val loss (mean ± sd)':>22} {'ppl':>8} {'vs random':>10}")
mean = {k: float(np.mean(v)) for k, v in arms.items() if v}
sd = {k: float(np.std(v)) for k, v in arms.items() if v}
names = {"R": "R random 20 %", "E": "E lowest ref. loss 20 %", "M": "M median band 20 % (expl.)"}
for k in ("R", "E", "M"):
    if k in mean:
        d = f"{100 * (mean[k] - mean['R']) / mean['R']:+.2f} %" if 'R' in mean else ""
        print(f"{names[k]:28} {len(arms[k]):>5} {mean[k]:>12.4f} ± {sd[k]:5.4f} {math.exp(mean[k]):>8.2f} {d:>10}")
line = []
if cal[15e6]: line.append((15e6, cal[15e6][0]["val_loss"]))
if full30: line.append((30e6, float(np.mean(full30))))
if cal[60e6]: line.append((60e6, cal[60e6][0]["val_loss"]))
if full30:
    print(f"{'full corpus, 30 M tokens':28} {len(full30):>5} {np.mean(full30):>12.4f} ± {np.std(full30):5.4f} {math.exp(np.mean(full30)):>8.2f}   (Gate 1(a) S dense)")
for t, r in ((15e6, cal[15e6]), (60e6, cal[60e6])):
    if r: print(f"{'full corpus, %d M tokens' % (t / 1e6):28} {1:>5} {r[0]['val_loss']:>12.4f}   (seed 0 only)")
print()
if "R" in mean and "E" in mean:
    gain = (mean["R"] - mean["E"]) / mean["R"]
    sig = (mean["R"] - mean["E"]) > 2 * max(sd["R"], sd["E"])
    verdict = "PASS" if gain >= 0.05 and sig else "PARTIAL" if 0.02 <= gain < 0.05 and sig else "FAIL"
    print(f"E vs R: gain {100 * gain:+.2f} %  (needs >= 5 % and > 2 sd; sd R {sd['R']:.4f}, E {sd['E']:.4f}; seeds R {len(arms['R'])}, E {len(arms['E'])})")
    print(f"C7 verdict: {verdict}" + ("" if min(len(arms['R']), len(arms['E'])) >= 3 else "  (provisional: fewer than 3 seeds)"))
if len(line) >= 2:
    ts = np.log([t for t, _ in line]); ls = np.array([l for _, l in line])
    print("\nloss-vs-tokens line (full corpus): " + ", ".join(f"{t / 1e6:.0f} M -> {l:.4f}" for t, l in line))
    for k in ("R", "E", "M"):
        if k in mean:
            # piecewise-linear in log(tokens); extrapolate with the end segments
            lt = np.interp(mean[k], ls[::-1], ts[::-1]) if mean[k] <= ls[0] and mean[k] >= ls[-1] else (
                 ts[0] + (mean[k] - ls[0]) * (ts[1] - ts[0]) / (ls[1] - ls[0]) if mean[k] > ls[0] else
                 ts[-1] + (mean[k] - ls[-1]) * (ts[-1] - ts[-2]) / (ls[-1] - ls[-2]))
            print(f"  {names[k]:28} behaves like {math.exp(lt) / 1e6:6.1f} M tokens of the full corpus -> {math.exp(lt) / 30e6:.2f}x of the 30 M it was given"
                  + ("  (extrapolated)" if not (ls[-1] <= mean[k] <= ls[0]) else ""))
