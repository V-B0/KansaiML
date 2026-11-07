"""R1 step 1 (CPU): count-memory features (order used, context total, p_mem of the true next token) for every position of the
aligned 512-token windows of A, using the P3-lite memory built from B only.   python r1_features.py --work W"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.countmemory import CountMemory
from kansai.hzip import HzipReader
from p3_score_core import windows
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(); W = a.work
t0 = time.time()
mem = CountMemory(orders=(1, 2, 3, 4), pair_bits={1: 20, 2: 24, 3: 26, 4: 27}, total_bits={1: 20, 2: 24, 3: 27, 4: 27}, seed=0)
with HzipReader(os.path.join(W, "wiki_pack.hzip"), cache_chunks=2) as r:
    mem.ingest_hzip(r)
print(f"memory built in {time.time() - t0:.0f}s", flush=True)
X, Y = windows(np.fromfile(os.path.join(W, "dirA", "train.u16"), dtype=np.uint16))
n = len(X); O = np.zeros((n, 512), np.int8); T = np.zeros((n, 512), np.uint32); P = np.zeros((n, 512), np.float32)
CH = 4096
for i in range(0, n, CH):
    o, t, p = mem.score_windows(X[i:i + CH], Y[i:i + CH])
    O[i:i + CH], T[i:i + CH], P[i:i + CH] = o, np.minimum(t, 2**32 - 1), p
    print(f"  windows {i + CH}/{n}  {time.time() - t0:.0f}s", flush=True)
np.save(os.path.join(W, "A_feat_O.npy"), O); np.save(os.path.join(W, "A_feat_T.npy"), T); np.save(os.path.join(W, "A_feat_P.npy"), P)
print(f"done: {n} windows; memory knows {100 * (O > 0).mean():.1f} % of positions; mean p_mem(true token) {P.mean():.4f}; "
      f"p_mem == 0 at {100 * (P == 0).mean():.1f} % of positions")
