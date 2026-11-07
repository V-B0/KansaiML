"""D7 verdict (frozen): soft-count knowledge files against the hard-count file, C1's recipe. Validation picks each teacher's
scale; the test split judges.   python d7_eval.py --work W --data D"""
import argparse, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args(); W = a.work; R = os.path.join(HERE, "results")
CORES = {f"tuned{s}": p for s, p in {0: "c1/base_seed0.pt", 1: "d1/base_seed1.pt", 2: "c1/base_seed2.pt", 3: "c1/base_seed3.pt"}.items()}
STUDENTS = {f"d5M{s}": f"d5/M_pq64_seed{s}.pt" for s in (1, 2, 3, 4)}
SETS = ("C", "valid", "test")
for tag, p in {**CORES, **STUDENTS}.items():
    missing = [n for n in SETS if not os.path.exists(os.path.join(W, f"logp_{tag}_{n}.npy"))]
    if missing:
        subprocess.run([sys.executable, os.path.join(HERE, "p3_score_core.py"), "--work", W, "--weights", os.path.join(R, p), "--tag", tag, "--sets", *missing], check=True)
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in SETS}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in SETS} for t in {**CORES, **STUDENTS}}
TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))


def gains(path, tags, on):
    km = KnowledgeMemory.load(path, expected_tokenizer=TH)
    F = {n: km.score_windows(*data[n]) for n in ("C", on)}
    g = {n: groups(F[n][0], F[n][1]).ravel() for n in F}
    out = {}
    for t in tags:
        w = fit_weights(g["C"], logp[t]["C"], F["C"][2].ravel())
        core = float(-logp[t][on].mean()); mix = mixed_loss(g[on], logp[t][on], F[on][2].ravel(), w)
        out[t] = dict(core=core, mixed=mix, gain=(core - mix) / core)
    return out


hard_path = os.path.join(W, "knowledge_x_m50K255.hzip")
hard = gains(hard_path, CORES, "test"); hard_s = gains(hard_path, STUDENTS, "test"); hard_v = gains(hard_path, CORES, "valid")
mean = lambda d: float(np.mean([v["gain"] for v in d.values()]))
res = dict(hard=hard, hard_students=hard_s, hard_valid=hard_v, hard_bytes=os.path.getsize(hard_path), teachers={})
print(f"hard-count file: {res['hard_bytes']} bytes; test gain " + ", ".join(f"{100 * v['gain']:.2f}" for v in hard.values()) + f" | mean {100 * mean(hard):.2f} %; "
      f"validation {100 * mean(hard_v):.2f} %; with D5-M's students: mixed {np.mean([v['mixed'] for v in hard_s.values()]):.4f}")
for z in ("L", "M"):
    files = json.load(open(os.path.join(R, "d7", f"files_{z}.json")))
    val = {S: gains(f["path"], CORES, "valid") for S, f in files.items()}
    for S, f in files.items():
        print(f"{z} S={S}: m={f['m']}, {f['bytes']} bytes; validation gain {100 * mean(val[S]):.2f} %")
    S = max(val, key=lambda s: mean(val[s]))
    p = files[S]["path"]
    test = gains(p, CORES, "test"); stu = gains(p, STUDENTS, "test")
    wins = sum(test[t]["gain"] > hard[t]["gain"] for t in CORES)
    diff = mean(test) - mean(hard)
    v = "PASS" if diff >= 0.005 and wins == 4 else "FAIL"
    tl = float(np.load(os.path.join(W, f"d7_soft_{z}.npz"))["teacher_loss_on_B"])
    res["teachers"][z] = dict(scale=int(S), m=files[S]["m"], bytes=files[S]["bytes"], validation=val, test=test, students=stu, diff_points=100 * diff, wins=wins, verdict=v, teacher_loss_on_B=tl)
    print(f"D7-{z}: S={S}, m={files[S]['m']}, {files[S]['bytes']} bytes; teacher's loss on B {tl:.4f}; test gain " + ", ".join(f"{100 * test[t]['gain']:.2f}" for t in CORES) +
          f" | mean {100 * mean(test):.2f} % ({100 * diff:+.2f} points), higher in {wins} of 4 -> {v}; with D5-M's students: mixed {np.mean([x['mixed'] for x in stu.values()]):.4f}")
json.dump(res, open(os.path.join(R, "d7", "d7.json"), "w"), indent=1)
print(f"\nD7 verdict: D7-L {res['teachers']['L']['verdict']}, D7-M {res['teachers']['M']['verdict']} (>= +0.50 points and higher in all 4 cores)")
