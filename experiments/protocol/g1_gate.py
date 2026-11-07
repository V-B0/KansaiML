"""G1 (KANSAI_PROTOCOL.md, Round 2, frozen): does a learned mixing gate beat the 20 fixed weights? The gate sees only features that
do not depend on the true next token: memory order used, log2 context total, core entropy, core maximum probability. It is trained on
the calibration set C and evaluated on validation. Prior art: adaptive neural/n-gram mixtures (Bakhtin et al. 2018 and others).
    python g1_gate.py --work W"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.countmemory import CountMemory
from kansai.hzip import HzipReader
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
W = a.work; TAGS = ["core0", "core1", "core2"]
mem = CountMemory(orders=(1, 2, 3, 4), pair_bits={1: 20, 2: 24, 3: 26, 4: 27}, total_bits={1: 20, 2: 24, 3: 27, 4: 27}, seed=0)
t0 = time.time()
with HzipReader(os.path.join(W, "wiki_pack.hzip"), cache_chunks=2) as r:
    mem.ingest_hzip(r)
print(f"memory built from the pack in {time.time() - t0:.0f}s", flush=True)
F = {}
for n in ("C", "valid"):
    X, Y = windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16))
    O, T, P = mem.score_windows(X, Y)
    F[n] = (O.ravel(), T.ravel(), P.ravel())
print(f"features done ({time.time() - t0:.0f}s)", flush=True)

def design(O, T, ent, pmax):
    oh = np.stack([(O == k) for k in range(5)], 1).astype(np.float32)
    return np.concatenate([oh, np.log2(T + 1.0)[:, None].astype(np.float32) / 20, ent[:, None].astype(np.float32) / 9, pmax[:, None].astype(np.float32)], 1)

res = []
for tag in TAGS:
    lp = {n: np.load(os.path.join(W, f"logp_{tag}_{n}.npy")).ravel() for n in ("C", "valid")}
    en = {n: np.load(os.path.join(W, f"ent_{tag}_{n}.npy")).ravel().astype(np.float32) for n in ("C", "valid")}
    pm = {n: np.load(os.path.join(W, f"pmax_{tag}_{n}.npy")).ravel().astype(np.float32) for n in ("C", "valid")}
    # fixed weights, as in P3-lite
    g = {n: groups(F[n][0], F[n][1]) for n in ("C", "valid")}
    w = fit_weights(g["C"], lp["C"], F["C"][2])
    fixed = mixed_loss(g["valid"], lp["valid"], F["valid"][2], w)
    # learned gate
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-2)
    def tensors(n):
        x = torch.from_numpy(design(F[n][0], F[n][1], en[n], pm[n]))
        return x, torch.from_numpy(np.exp(lp[n].astype(np.float64))), torch.from_numpy(F[n][2]), torch.from_numpy(F[n][0] > 0)
    xc, pcc, pmc, avc = tensors("C"); xv, pcv, pmv, avv = tensors("valid")
    def loss_of(x, pc, pmem, av):
        wgt = 0.99 * torch.sigmoid(net(x).squeeze(-1)) * av.double()
        return -torch.log((1 - wgt) * pc + wgt * pmem.double()).mean()
    for epoch in range(300):
        opt.zero_grad(); l = loss_of(xc, pcc, pmc, avc); l.backward(); opt.step()
    with torch.no_grad():
        gate = float(loss_of(xv, pcv, pmv, avv)); gate_c = float(loss_of(xc, pcc, pmc, avc))
    res.append(dict(tag=tag, fixed=fixed, gate=gate, improvement=(fixed - gate) / fixed))
    print(f"{tag}: fixed-weight mixture {fixed:.4f}, gated {gate:.4f}  -> {100 * (fixed - gate) / fixed:+.3f} % (gate loss on C {gate_c:.4f})", flush=True)
imp = [r["improvement"] for r in res]
verdict = "PASS" if min(imp) >= 0.005 else "PARTIAL" if np.mean(imp) >= 0.0025 else "FAIL"
print(f"\nG1 mean improvement {100 * np.mean(imp):.3f} % (per core {', '.join(f'{100 * x:.3f}' for x in imp)}); bar: every core >= 0.5 %  ->  {verdict}")
os.makedirs(os.path.join(HERE, "results", "g1"), exist_ok=True)
json.dump(dict(cores=res, verdict=verdict), open(os.path.join(HERE, "results", "g1", "g1.json"), "w"), indent=1)
