"""C1 (KANSAI_PROTOCOL.md 12.2, frozen): the 46.8 MB knowledge file's gain on four well-tuned size-S cores, by the HZ1b
recipe unchanged (score the core alone on C and test, fit the grid mixing weights on C, mixed test loss).
    python c1_eval.py --work W --data D"""
import argparse, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args(); W = a.work
R = os.path.join(HERE, "results", "c1")
CORES = {0: os.path.join(R, "base_seed0.pt"), 1: os.path.join(HERE, "results", "d1", "base_seed1.pt"),
         2: os.path.join(R, "base_seed2.pt"), 3: os.path.join(R, "base_seed3.pt")}
for s, wpath in CORES.items():
    if not os.path.exists(os.path.join(W, f"logp_tuned{s}_test.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "p3_score_core.py"), "--work", W, "--weights", wpath, "--tag", f"tuned{s}",
                        "--sets", "C", "test"], check=True)
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "test")}
km = KnowledgeMemory.load(os.path.join(W, "knowledge_x_m50K255.hzip"), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
F = {n: km.score_windows(*data[n]) for n in data}
g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}
old = json.load(open(os.path.join(HERE, "results", "hz", "hz1b.json")))["x_m50K255"]
res = dict(cores=[], under_tuned=old)
for s in CORES:
    lp = {n: np.load(os.path.join(W, f"logp_tuned{s}_{n}.npy")).ravel() for n in data}
    w = fit_weights(g["C"], lp["C"], F["C"][2].ravel())
    core = float(-lp["test"].mean()); mix = mixed_loss(g["test"], lp["test"], F["test"][2].ravel(), w)
    res["cores"].append(dict(seed=s, core=core, mixed=mix, gain=(core - mix) / core, weights=w))
    print(f"tuned core seed {s}: alone {core:.4f}, with the knowledge file {mix:.4f}, gain {100 * (core - mix) / core:.2f} %")
gains = np.array([c["gain"] for c in res["cores"]])
old_g = np.array([c["gain"] for c in old])
print(f"under-tuned cores (HZ1b): alone {np.mean([c['core'] for c in old]):.4f}, with the file {np.mean([c['mixed'] for c in old]):.4f}, "
      f"gain {100 * old_g.mean():.2f} %")
print(f"tuned cores: alone {np.mean([c['core'] for c in res['cores']]):.4f}, with the file {np.mean([c['mixed'] for c in res['cores']]):.4f}, "
      f"gain {100 * gains.mean():.2f} % (min {100 * gains.min():.2f} %)")
res["verdict"] = "PASS" if gains.mean() >= 0.05 and gains.min() >= 0.04 else ("PARTIAL" if gains.mean() >= 0.025 else "FAIL")
os.makedirs(R, exist_ok=True)
json.dump(res, open(os.path.join(R, "c1.json"), "w"), indent=1)
print(f"\nC1 verdict: {res['verdict']} (mean gain >= 5.0 % and every core >= 4.0 % to pass; mean >= 2.5 % for a partial)")
