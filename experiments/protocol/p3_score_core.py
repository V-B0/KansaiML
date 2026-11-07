"""P3-lite: log-probability of the true next token under a trained core, at every position of the 512-token windows of
the calibration set C and the validation set (windows as in gate1a_train.evaluate).
    python p3_score_core.py --work W --weights W/core0.pt --tag core0"""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gate1a_train import LM, SIZES, SEQ

def windows(data):
    n = (len(data) - 1) // SEQ
    X = np.stack([data[s * SEQ:(s + 1) * SEQ] for s in range(n)]).astype(np.int64)
    Y = np.stack([data[s * SEQ + 1:(s + 1) * SEQ + 1] for s in range(n)]).astype(np.int64)
    return X, Y

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", nargs="+", default=["C", "valid"], help="names of <work>/<name>.u16 files to score")
    ap.add_argument("--n-sub", type=int, default=0, help="if > 0 the weights are a core with a product-key memory layer of n_sub^2 slots")
    a = ap.parse_args()
    dev = torch.device("mps"); cfg = SIZES["S"]
    if a.n_sub:
        from p1_memory_layer import LMMem
        model = LMMem(cfg["d"], cfg["L"], cfg["nh"], cfg["h"], a.n_sub).to(dev)
    else:
        model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    model.load_state_dict(torch.load(a.weights, map_location=dev)); model.eval()
    for name in a.sets:
        X, Y = windows(np.fromfile(os.path.join(a.work, f"{name}.u16"), dtype=np.uint16))
        out = np.empty(X.shape, dtype=np.float32)
        ent = np.empty(X.shape, dtype=np.float16); pmax = np.empty(X.shape, dtype=np.float16)
        with torch.no_grad():
            for i in range(0, len(X), 8 if a.n_sub else 32):
                step = 8 if a.n_sub else 32
                x = torch.from_numpy(X[i:i + step]).to(dev); y = torch.from_numpy(Y[i:i + step]).to(dev)
                lsm = F.log_softmax(model(x).float(), dim=-1)
                lp = lsm.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                out[i:i + step] = lp.cpu().numpy()
                ent[i:i + step] = (-(lsm.exp() * lsm).sum(-1)).cpu().numpy()          # entropy of the core's distribution (does not use y)
                pmax[i:i + step] = lsm.max(-1).values.exp().cpu().numpy()
        lp_path = os.path.join(a.work, f"logp_{a.tag}_{name}.npy")
        if not os.path.exists(lp_path):                  # never overwrite log-probabilities that earlier results were computed from
            np.save(lp_path, out)
        np.save(os.path.join(a.work, f"ent_{a.tag}_{name}.npy"), ent); np.save(os.path.join(a.work, f"pmax_{a.tag}_{name}.npy"), pmax)
        print(f"{a.tag} {name}: {X.shape[0]} windows, mean loss {-out.mean():.4f}")
