"""P3-lite data preparation (protocol frozen in KANSAI_PROTOCOL.md section 7): split the WikiText-103 training tokens into
A (core training), C (calibration of mixing weights) and B (ingest corpus), and write the data directories the trainer
expects.   python p3_prepare.py --data D --work W"""
import argparse, json, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--work", required=True)
a = ap.parse_args()
tok = np.fromfile(os.path.join(a.data, "train.u16"), dtype=np.uint16)
NA, NC = 30_000_000, 1_000_000
A, C, B = tok[:NA], tok[NA:NA + NC], tok[NA + NC:]
os.makedirs(os.path.join(a.work, "dirA"), exist_ok=True)
os.makedirs(os.path.join(a.work, "dirAB"), exist_ok=True)
A.tofile(os.path.join(a.work, "dirA", "train.u16"))
np.concatenate([A, B]).tofile(os.path.join(a.work, "dirAB", "train.u16"))      # C excluded: never used for training
for d in ("dirA", "dirAB"):
    for f in ("valid.u16", "test.u16"):
        shutil.copy(os.path.join(a.data, f), os.path.join(a.work, d, f))
C.tofile(os.path.join(a.work, "C.u16")); B.tofile(os.path.join(a.work, "B.u16"))
shutil.copy(os.path.join(a.data, "valid.u16"), os.path.join(a.work, "valid.u16"))
json.dump(dict(A=len(A), C=len(C), B=len(B)), open(os.path.join(a.work, "splits.json"), "w"))
print(f"A {len(A):,}  C {len(C):,}  B {len(B):,} tokens")
