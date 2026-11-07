"""HZ3 evaluation of the built files: gain on validation (three cores, weights fitted on C), share of the reference count memory's
gain at the same corpus size, and the frozen verdicts.   python hz3_eval.py --work W"""
import argparse, glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(); W = a.work
TAGS = ["core0", "core1", "core2"]
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "valid")}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in data} for t in TAGS}
REF = {0.1: 4.35, 0.3: 6.69, 1.0: 8.49}                                  # P3-lite run 4 gains (%) at the same corpus sizes
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "results", "hz", "hz3_external_*.json"))):
    r = json.load(open(f))
    if "gain" not in r:
        km = KnowledgeMemory.load(r["file"])
        F = {n: km.score_windows(*data[n]) for n in data}; g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}; gs = []
        for t in TAGS:
            w = fit_weights(g["C"], logp[t]["C"], F["C"][2].ravel()); core = float(-logp[t]["valid"].mean())
            gs.append((core - mixed_loss(g["valid"], logp[t]["valid"], F["valid"][2].ravel(), w)) / core)
        r["gain"] = 100 * float(np.mean(gs)); json.dump(r, open(f, "w"), indent=1)
    rows.append(r)
print(f"{'m':>3} {'corpus':>7} {'tokens':>12} {'file MB':>8} {'text/file':>9} {'gain':>7} {'share of ref':>12} {'peak RSS':>9} {'temp disk':>9}")
for r in sorted(rows, key=lambda r: (r["m"], r["frac"])):
    print(f"{r['m']:>3} {100 * r['frac']:6.0f}% {r['tokens']:12,} {r['file_bytes'] / 1e6:8.1f} {r['text_bytes'] / r['file_bytes']:8.2f}x {r['gain']:6.2f}% "
          f"{100 * r['gain'] / REF[r['frac']]:11.1f}% {r['peak_rss_bytes'] / 1e9:8.2f}G {r['temp_bytes'] / 1e9:8.2f}G")
for m in (50, 20):
    rr = {r["frac"]: r for r in rows if r["m"] == m}
    if 0.1 in rr and 1.0 in rr:
        slope = math.log(rr[1.0]["file_bytes"] / rr[0.1]["file_bytes"]) / math.log(rr[1.0]["tokens"] / rr[0.1]["tokens"])
        grow = (rr[1.0]["text_bytes"] / rr[1.0]["file_bytes"]) / (rr[0.1]["text_bytes"] / rr[0.1]["file_bytes"])
        tag = "judged" if m == 50 else "reported"
        print(f"m={m} ({tag}): size slope {slope:.3f} (bar < 0.85), text/file ratio grows {grow:.2f}x from 10 % to 100 % (bar >= 1.2)"
              + (f"  ->  {'PASS' if slope < 0.85 and grow >= 1.2 else 'FAIL'}" if m == 50 else ""))
ram = glob.glob(os.path.join(HERE, "results", "hz", "hz3_ram_m50_f1.0.json"))
ext = os.path.join(HERE, "results", "hz", "hz3_external_m50_f1.0.json")
if ram and os.path.exists(ext):
    a_, b_ = json.load(open(ram[0])), json.load(open(ext))
    same = open(a_["file"], "rb").read() == open(b_["file"], "rb").read()
    print(f"builder at 100 %, m=50: in-RAM peak {a_['peak_rss_bytes'] / 1e9:.2f} GB, on-disk peak {b_['peak_rss_bytes'] / 1e9:.2f} GB "
          f"({b_['peak_rss_bytes'] / a_['peak_rss_bytes']:.2f}x; bar <= 0.33), temp disk {b_['temp_bytes'] / 1e9:.2f} GB, files byte-identical: {same}"
          f"  ->  {'PASS' if same and b_['peak_rss_bytes'] <= a_['peak_rss_bytes'] / 3 else 'FAIL'}")
