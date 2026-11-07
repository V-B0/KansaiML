"""T3b evaluation (KANSAI_PROTOCOL.md 12.2, frozen): the HZ1b recipe, unchanged, for the residual cores res0/res1 next
to their baseline twins core0/core1: score each core alone on C and test, fit the grid mixing weights on C, report the
mixed test loss with the same 46.8 MB knowledge file. Then the verdict.
    python t3b_eval.py --work W --data D"""
import argparse, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args(); W = a.work
PAIRS = [(0, "res0", "core0"), (1, "res1", "core1")]
for _, t, _ in PAIRS:
    if not os.path.exists(os.path.join(W, f"logp_{t}_test.npy")):
        subprocess.run([sys.executable, os.path.join(HERE, "p3_score_core.py"), "--work", W, "--weights", os.path.join(W, f"{t}.pt"),
                        "--tag", t, "--sets", "C", "test"], check=True)
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "test")}
km = KnowledgeMemory.load(os.path.join(W, "knowledge_x_m50K255.hzip"), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
F = {n: km.score_windows(*data[n]) for n in data}
g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}
res = dict(file_bytes=os.path.getsize(os.path.join(W, "knowledge_x_m50K255.hzip")), pairs=[])
baseline = {r["tag"]: r for r in json.load(open(os.path.join(HERE, "results", "hz", "hz1b.json")))["x_m50K255"]}
for seed, t, b in PAIRS:
    out = {}
    for tag in (t, b):
        lp = {n: np.load(os.path.join(W, f"logp_{tag}_{n}.npy")).ravel() for n in data}
        w = fit_weights(g["C"], lp["C"], F["C"][2].ravel())
        out[tag] = dict(core=float(-lp["test"].mean()), mixed=mixed_loss(g["test"], lp["test"], F["test"][2].ravel(), w), weights=w)
    # the baseline must reproduce HZ1b's numbers exactly (same files, same code)
    assert abs(out[b]["mixed"] - baseline[b]["mixed"]) < 1e-9, (out[b]["mixed"], baseline[b]["mixed"])
    rel = (out[b]["mixed"] - out[t]["mixed"]) / out[b]["mixed"]
    res["pairs"].append(dict(seed=seed, residual=out[t], baseline=out[b], improvement=rel, passes=bool(out[t]["mixed"] <= 0.99 * out[b]["mixed"])))
    print(f"seed {seed}: baseline core alone {out[b]['core']:.4f}, mixed {out[b]['mixed']:.4f} | residual core alone "
          f"{out[t]['core']:.4f}, mixed {out[t]['mixed']:.4f} | mixed loss {100 * rel:+.2f} % (bar: >= +1.00 %)")
ok = all(p["passes"] for p in res["pairs"])
res["verdict"] = "PASS" if ok else "FAIL"
os.makedirs(os.path.join(HERE, "results", "t3"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "t3", "t3b.json"), "w"), indent=1)
print(f"\nT3b verdict: {res['verdict']} (the residual core's mixed test loss must be <= 0.99 x its twin's, for both seeds)")
