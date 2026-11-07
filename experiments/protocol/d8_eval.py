"""D8 verdict (frozen): state-keyed files against the hard-count file, C1's recipe. Shuffled controls first; test judges.
    python d8_eval.py --work W --data D [--no-test]"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss
from d8_lib import SCHEMES, score

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--no-test", action="store_true"); ap.add_argument("--results", default=os.path.join(HERE, "results", "d8"))
a = ap.parse_args(); W = a.work; R = a.results
CORES = [f"tuned{s}" for s in range(4)]
SETS = ("C", "valid") if a.no_test else ("C", "valid", "test")
TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in SETS}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in SETS} for t in CORES}


def gains(path, scheme, core, on):
    km = KnowledgeMemory.load(path, expected_tokenizer=TH)
    F = {n: score(km, SCHEMES[scheme], *data[n], np.load(os.path.join(W, f"d8_codes_{core}_{n}.npy"))) for n in sorted({"C", *on})}
    g = {n: groups(F[n][0], F[n][1]) for n in F}
    w = fit_weights(g["C"], logp[core]["C"], F["C"][2])
    out = {}
    for n in on:
        c = float(-logp[core][n].mean()); m = mixed_loss(g[n], logp[core][n], F[n][2], w)
        out[n] = dict(core=c, mixed=m, gain=(c - m) / c, coverage={int(lv): float((F[n][0] == lv).mean()) for lv in range(1, len(SCHEMES[scheme]) + 1)})
    return out


d7 = json.load(open(os.path.join(HERE, "results", "d7", "d7.json")))
ref = {c: d7["hard"][c]["gain"] for c in CORES}; ref_v = {c: d7["hard_valid"][c]["gain"] for c in CORES}
ref_mean = float(np.mean(list(ref.values())))
print(f"reference: test gain " + ", ".join(f"{100 * ref[c]:.2f}" for c in CORES) + f" | mean {100 * ref_mean:.2f} %; validation {100 * np.mean(list(ref_v.values())):.2f} %", flush=True)
res = dict(reference=ref, reference_valid=ref_v, schemes={})
ok = True
for sch in ("S", "H"):
    p = os.path.join(W, f"d8_shuffled_{sch}_tuned0.hzip")
    g = gains(p, sch, "tuned0", ["valid"])["valid"]["gain"]
    res[f"shuffled_{sch}"] = g
    print(f"shuffled control, {sch}: validation gain {100 * g:.3f} %", flush=True)
    ok &= g < 0.005
if not ok:
    json.dump(res, open(os.path.join(R, "d8.json"), "w"), indent=1)
    raise SystemExit("INVALID: a shuffled control gained 0.50 % or more")
for sch in ("S", "H"):
    per = {}
    for c in CORES:
        f = json.load(open(os.path.join(R, f"file_{sch}_{c}.json")))
        per[c] = dict(m=f["m"], bytes=f["bytes"], **gains(f["path"], sch, c, [n for n in SETS if n != "C"]))
    vm = float(np.mean([per[c]["valid"]["gain"] for c in CORES]))
    line = f"D8-{sch}: m " + ", ".join(str(per[c]["m"]) for c in CORES) + "; bytes " + ", ".join(str(per[c]["bytes"]) for c in CORES) + f"; validation gain {100 * vm:.2f} %"
    entry = dict(per_core=per, valid_mean=vm)
    if not a.no_test:
        tm = float(np.mean([per[c]["test"]["gain"] for c in CORES]))
        wins = sum(per[c]["test"]["gain"] > ref[c] for c in CORES)
        v = "PASS" if tm - ref_mean >= 0.005 and wins == 4 else "FAIL"
        entry.update(test_mean=tm, diff_points=100 * (tm - ref_mean), wins=wins, verdict=v)
        line += "; test gain " + ", ".join(f"{100 * per[c]['test']['gain']:.2f}" for c in CORES) + f" | mean {100 * tm:.2f} % ({100 * (tm - ref_mean):+.2f} points), higher in {wins} of 4 -> {v}"
    res["schemes"][sch] = entry
    print(line, flush=True)
json.dump(res, open(os.path.join(R, "d8.json"), "w"), indent=1)
if not a.no_test:
    print(f"\nD8 verdict: D8-S {res['schemes']['S']['verdict']}, D8-H {res['schemes']['H']['verdict']} (>= +0.50 points and higher in all 4 cores)")
