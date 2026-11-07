"""Re-evaluate the HZ1 knowledge files after the loader fix of 2026-10-20 (the files were always correct; the loader corrupted
every context key after the first 1,048,576 of an order). Keeps the original numbers and adds corrected ones.
    python hz1_reeval.py --work W"""
import argparse, glob, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(); W = a.work
TAGS = ["core0", "core1", "core2"]
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "valid")}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in data} for t in TAGS}
ORDER = ["primary", "m2K8_f0.1", "m2K8_f0.3", "m2K4", "m5K4", "m1K8", "x_m2K255", "x_m5K255", "x_m10K255", "x_m20K255", "x_m50K255"]
for name in ORDER:
    f = os.path.join(HERE, "results", "hz", f"hz1_{name}.json"); r = json.load(open(f))
    if "corrected_cores" in r:
        continue
    km = KnowledgeMemory.load(os.path.join(W, f"knowledge_{name}.hzip"))
    r["corrected_cores"] = []
    for back in sorted({c["backoff"] for c in r["cores"]}):
        F = {n: km.score_windows(*data[n], backoff=back) for n in data}; g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}
        for t in TAGS:
            w = fit_weights(g["C"], logp[t]["C"], F["C"][2].ravel()); core = float(-logp[t]["valid"].mean())
            mix = mixed_loss(g["valid"], logp[t]["valid"], F["valid"][2].ravel(), w)
            r["corrected_cores"].append(dict(tag=t, backoff=back, mixed_loss=mix, gain=(core - mix) / core))
    json.dump(r, open(f, "w"), indent=1)
    def mean(cs, b): v = [c["gain"] for c in cs if c["backoff"] == b]; return 100 * np.mean(v) if v else float("nan")
    print(f"{name:11} file {r['file_bytes'] / 1e6:6.1f} MB  gain as first reported {mean(r['cores'], False):5.2f} %  corrected {mean(r['corrected_cores'], False):5.2f} %"
          + (f"   (back-off: {mean(r['cores'], True):5.2f} -> {mean(r['corrected_cores'], True):5.2f} %)" if any(c['backoff'] for c in r['cores']) else ""), flush=True)
    del km
