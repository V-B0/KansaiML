"""HZ1b (KANSAI_PROTOCOL.md, frozen): confirm the knowledge-file design on the untouched WikiText-103 test split.
    python hz1b_confirm.py --data D --work W"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.countmemory import CountMemory
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--work", required=True); a = ap.parse_args(); W = a.work
TAGS = ["core0", "core1", "core2"]
shutil.copy(os.path.join(a.data, "test.u16"), os.path.join(W, "test.u16"))
for t in TAGS:
    if not os.path.exists(os.path.join(W, f"logp_{t}_test.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "p3_score_core.py"), "--work", W, "--weights", os.path.join(W, f"{t}.pt"), "--tag", t, "--sets", "test"], check=True)
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "test")}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in data} for t in TAGS}
def gains(mem):
    F = {n: mem.score_windows(*data[n]) for n in data}; g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}; out = []
    for t in TAGS:
        w = fit_weights(g["C"], logp[t]["C"], F["C"][2].ravel())
        core = float(-logp[t]["test"].mean()); mix = mixed_loss(g["test"], logp[t]["test"], F["test"][2].ravel(), w)
        out.append(dict(tag=t, core=core, mixed=mix, gain=(core - mix) / core))
    return out
res = {}
t0 = time.time()
ref = CountMemory(orders=(1, 2, 3, 4), pair_bits={1: 20, 2: 24, 3: 26, 4: 27}, total_bits={1: 20, 2: 24, 3: 27, 4: 27}, seed=0)
ref.ingest(np.fromfile(os.path.join(W, "B.u16"), dtype=np.uint16))
res["reference_count_memory"] = gains(ref); del ref
TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
for name in ("x_m50K255", "x_m20K255"):
    km = KnowledgeMemory.load(os.path.join(W, f"knowledge_{name}.hzip"), expected_tokenizer=TH)
    res[name] = gains(km); res[name + "_file_bytes"] = os.path.getsize(os.path.join(W, f"knowledge_{name}.hzip")); del km
os.makedirs(os.path.join(HERE, "results", "hz"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "hz", "hz1b.json"), "w"), indent=1)
r = np.array([c["gain"] for c in res["reference_count_memory"]])
print(f"core alone on test: {np.mean([c['core'] for c in res['reference_count_memory']]):.4f}; reference count memory gain {100 * r.mean():.2f} % (per core {', '.join(f'{100 * x:.2f}' for x in r)})")
for name, label in (("x_m50K255", "PRIMARY m=50"), ("x_m20K255", "secondary m=20")):
    g = np.array([c["gain"] for c in res[name]]); share = g / r
    print(f"{label}: {res[name + '_file_bytes'] / 1e6:.1f} MB, gain {100 * g.mean():.2f} % = {100 * g.mean() / r.mean():.1f} % of the reference (per core {', '.join(f'{100 * x:.1f} %' for x in share)})")
g = np.array([c["gain"] for c in res["x_m50K255"]])
ok = g.mean() >= 0.8 * r.mean() and (g / r >= 0.75).all()
print(f"\nHZ1b verdict: {'PASS' if ok else 'FAIL'} (primary needs >= 80 % of the reference gain on average and >= 75 % in every core)")
