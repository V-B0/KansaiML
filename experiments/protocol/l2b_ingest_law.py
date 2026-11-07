"""L2-b (KANSAI_PROTOCOL.md section 7, frozen): fit L(D) = Linf + a * D^(-delta) to the core+memory validation loss as a
function of the number of ingested tokens (3, 10, 30, 60 and 100 % of B); hold out the largest size."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
names = [("real_big_frac0.03", 0.03), ("real_big_frac0.1", 0.1), ("real_big_frac0.3", 0.3), ("real_big_frac0.6", 0.6), ("real_big", 1.0)]
D, L, SE = [], [], []
for n, f in names:
    r = json.load(open(os.path.join(HERE, "results", "p3", n + ".json")))
    ls = [c["mixed_loss"] for c in r["cores"]]
    D.append(r["ingest_tokens"]); L.append(np.mean(ls)); SE.append(np.std(ls, ddof=1) / np.sqrt(len(ls)))
D, L = np.array(D, float), np.array(L)
GAMMAS = np.concatenate([np.linspace(0.005, 1, 200), np.linspace(1, 3, 40)])
def fit(d, y):
    best = None
    for g in GAMMAS:
        X = np.stack([np.ones_like(d), d ** (-g)], 1)
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        if c[1] < 0: continue
        sse = float(((X @ c - y) ** 2).sum())
        if best is None or sse < best[0]: best = (sse, g, c)
    return best
full = fit(D, L)
print("ingest tokens:", [f"{d / 1e6:.1f} M" for d in D], " loss:", [f"{x:.4f}" for x in L])
print(f"all-size fit: delta {full[1]:.3f}, Linf {full[2][0]:.4f}, a {full[2][1]:.3g}, rms residual {np.sqrt(full[0] / len(D)):.4f}")
f4 = fit(D[:-1], L[:-1]); pred = f4[2][0] + f4[2][1] * D[-1] ** (-f4[1])
print(f"hold-out {D[-1] / 1e6:.1f} M tokens: predicted {pred:.4f}, observed {L[-1]:.4f}, difference {100 * (L[-1] - pred) / L[-1]:+.2f} % of the loss; delta from 4 smaller sizes {f4[1]:.3f}")
# Doubling the ingest: loss change per doubling over the observed range
dl = [(L[i + 1] - L[i]) / np.log2(D[i + 1] / D[i]) for i in range(len(D) - 1)]
print("loss change per doubling of ingested tokens, between consecutive sizes:", [f"{x:+.4f}" for x in dl])
json.dump(dict(D=D.tolist(), L=L.tolist(), delta_all=full[1], Linf_all=float(full[2][0]), pred_holdout=float(pred), observed=float(L[-1])),
          open(os.path.join(HERE, "results", "p3", "l2b_ingest_law.json"), "w"), indent=1)
