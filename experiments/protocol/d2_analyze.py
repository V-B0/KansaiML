"""D2 verdicts (KANSAI_PROTOCOL.md 12.2, frozen): D2a (on-the-fly full-distribution distillation at equal compute) and D2b
(tail8 and hid8 packs), seeds 1-4, test split; plus, with no bar, the knowledge file mixed onto the D2a students and the
baselines (HZ1b recipe).
    python d2_analyze.py --work W --data D"""
import argparse, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args(); W = a.work
R = os.path.join(HERE, "results")
SEEDS = (1, 2, 3, 4)
BASE = {1: "d1/base_seed1", 2: "c1/base_seed2", 3: "c1/base_seed3", 4: "d2/base_seed4"}
L = lambda rel: json.load(open(os.path.join(R, rel + ".json")))["test_loss"]
out = dict(seeds=SEEDS)
base = {s: L(BASE[s]) for s in SEEDS}
on = {s: L(f"d2/online_seed{s}") for s in SEEDS}
imp = {s: (base[s] - on[s]) / base[s] for s in SEEDS}
wins = sum(on[s] < base[s] for s in SEEDS)
out["D2a"] = dict(baseline=base, online=on, improvement=imp, wins=wins, mean_improvement=float(np.mean(list(imp.values()))),
                  verdict="PASS" if wins >= 3 and np.mean(list(imp.values())) >= 0.01 else "FAIL")
print("D2a, full-distribution student vs baseline, all 1,831 steps (test):")
for s in SEEDS:
    print(f"  seed {s}: baseline {base[s]:.4f} | student {on[s]:.4f} | {100 * imp[s]:+.2f} %")
print(f"  wins {wins} of 4, mean improvement {100 * out['D2a']['mean_improvement']:+.2f} %  ->  D2a: {out['D2a']['verdict']}")
mean_on = float(np.mean(list(on.values())))
for fmt in ("tail8", "hid8"):
    pk = {s: L(f"d2/{fmt}_seed{s}") for s in SEEDS}
    pw = sum(pk[s] < base[s] for s in SEEDS)
    m = float(np.mean(list(pk.values())))
    size = json.load(open(os.path.join(R, "d2", f"pack_{fmt}.json")))["pack_bytes"]
    v = "PASS" if m <= mean_on + 0.005 and pw >= 3 else "FAIL"
    out[fmt] = dict(test=pk, wins=pw, mean=m, pack_bytes=size, verdict=v)
    print(f"D2b {fmt} ({size / 1e9:.2f} GB): " + ", ".join(f"seed {s} {pk[s]:.4f}" for s in SEEDS) +
          f" | mean {m:.4f} vs on-the-fly {mean_on:.4f} (bar <= +0.005) | beats baseline in {pw} of 4  ->  {v}")

# no bar: does the knowledge file add on top of distillation?
km = KnowledgeMemory.load(os.path.join(W, "knowledge_x_m50K255.hzip"), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "test")}
Fz = {n: km.score_windows(*data[n]) for n in data}
g = {n: groups(Fz[n][0], Fz[n][1]).ravel() for n in data}
def with_file(tag, weights):
    if not os.path.exists(os.path.join(W, f"logp_{tag}_test.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "p3_score_core.py"), "--work", W, "--weights", weights, "--tag", tag,
                        "--sets", "C", "test"], check=True, stdout=subprocess.DEVNULL)
    lp = {n: np.load(os.path.join(W, f"logp_{tag}_{n}.npy")).ravel() for n in data}
    return float(-lp["test"].mean()), mixed_loss(g["test"], lp["test"], Fz["test"][2].ravel(), fit_weights(g["C"], lp["C"], Fz["C"][2].ravel()))
stack = {}
print("with the 46.8 MB knowledge file mixed in (no bar):")
for s in SEEDS:
    b_alone, b_mix = with_file(f"tuned{s}" if s != 4 else "tuned4", os.path.join(R, BASE[s] + ".pt"))
    o_alone, o_mix = with_file(f"online{s}", os.path.join(R, f"d2/online_seed{s}.pt"))
    stack[s] = dict(baseline_alone=b_alone, baseline_with_file=b_mix, student_alone=o_alone, student_with_file=o_mix)
    print(f"  seed {s}: baseline {b_alone:.4f} -> {b_mix:.4f} with the file | student {o_alone:.4f} -> {o_mix:.4f} with the file")
out["knowledge_file_on_top"] = stack
json.dump(out, open(os.path.join(R, "d2", "d2.json"), "w"), indent=1)
