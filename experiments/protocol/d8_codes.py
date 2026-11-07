"""D8 (frozen): a residual quantizer of a core's final hidden state, fitted on B, and the codes of every position of B, C,
validation and test. The core's loss through this pass must match its stored validation loss.
    python d8_codes.py --work W --weights results/c1/base_seed0.pt --tag tuned0"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ
from d2_pack import hidden
from d3_rate import kmeans
from d8_lib import STAGES, CENTROIDS

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--fit-windows", type=int, default=512)
a = ap.parse_args(); W = a.work
dev = torch.device("mps"); cfg = SIZES["S"]
model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
model.load_state_dict(torch.load(a.weights, map_location=dev)); model.eval()
E_ = model.emb.weight.detach().float()
load = lambda n: np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)
B = load("B"); nwin = (len(B) - 1) // SEQ
win = lambda d, idx: torch.from_numpy(np.stack([d[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
t0 = time.time()
fit = np.random.default_rng(0).choice(nwin, min(a.fit_windows, nwin), replace=False)
with torch.no_grad():
    R = torch.cat([hidden(model, win(B, fit[i:i + 16])).float().reshape(-1, cfg["d"]) for i in range(0, len(fit), 16)])
    C = []
    for s in range(STAGES):
        c = kmeans(R, k=CENTROIDS, seed=s)
        d = (R * R).sum(1, keepdim=True) - 2 * R @ c.T + (c * c).sum(1)
        R = R - c[d.argmin(1)]
        C.append(c)
        print(f"stage {s + 1}: residual {float((R * R).sum(1).mean()):.4f}", flush=True)
    C = torch.stack(C)
np.savez(os.path.join(W, f"d8_cb_{a.tag}.npz"), codebooks=C.cpu().numpy().astype(np.float32))


def encode(h):
    out = []
    for s in range(STAGES):
        c = C[s]
        q = ((h * h).sum(1, keepdim=True) - 2 * h @ c.T + (c * c).sum(1)).argmin(1)
        h = h - c[q]; out.append(q.to(torch.uint8))
    return torch.stack(out, 1)


for name in ("B", "C", "valid", "test"):
    d = load(name); n = (len(d) - 1) // SEQ
    codes = np.lib.format.open_memmap(os.path.join(W, f"d8_codes_{a.tag}_{name}.npy"), mode="w+", dtype=np.uint8, shape=(n * SEQ, STAGES))
    lp, seen = 0.0, 0
    with torch.no_grad():
        for i in range(0, n, 32):
            idx = range(i, min(n, i + 32))
            x = win(d, idx)
            y = torch.from_numpy(np.stack([d[s * SEQ + 1:(s + 1) * SEQ + 1] for s in idx]).astype(np.int64)).to(dev)
            h = hidden(model, x).float().reshape(-1, cfg["d"])
            codes[i * SEQ:(i + len(idx)) * SEQ] = encode(h).cpu().numpy()
            lp += float(F.cross_entropy(h @ E_.T, y.reshape(-1), reduction="sum")); seen += y.numel()
    codes.flush()
    print(f"{a.tag} {name}: {n} windows, loss {lp / seen:.4f}; {time.time() - t0:.0f}s", flush=True)
    if name == "valid":
        stored = float(-np.load(os.path.join(W, f"logp_{a.tag}_valid.npy")).mean())
        if abs(stored - lp / seen) > 1e-3:
            raise SystemExit(f"INVALID: validation loss {lp / seen:.5f} through the quantizing pass, {stored:.5f} stored")
print("core check OK", flush=True)
