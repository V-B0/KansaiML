"""L2-a (KANSAI_PROTOCOL.md section 7, frozen): fit L(N) = Linf + a * N^(-gamma) to the P1-lite losses, hold out the
largest N, bootstrap the seeds. Prediction interval = bootstrap predictions plus the sampling noise of the held-out mean."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
runs = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "results", "p1", "P1_N*_seed*.json"))]
by = {}
for r in runs:
    if r["slots"] > 0:
        by.setdefault(r["slots"], []).append(r["val_loss"])
Ns = np.array(sorted(by)); L = [np.array(by[n]) for n in Ns]
pooled_sd = float(np.sqrt(np.mean([x.var(ddof=1) for x in L])))
GAMMAS = np.concatenate([np.linspace(0.005, 0.5, 100), np.linspace(0.5, 3, 50)])
def fit(ns, ys):
    best = None
    for g in GAMMAS:
        X = np.stack([np.ones_like(ns, dtype=float), (ns.astype(float)) ** (-g)], 1)
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        if coef[1] < 0:
            continue
        sse = float(((X @ coef - ys) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, g, coef)
    return best
def predict(f, n):
    return float(f[2][0] + f[2][1] * float(n) ** (-f[1]))
means = np.array([x.mean() for x in L])
full = fit(Ns, means)
resid = np.sqrt(full[0] / len(Ns))
print(f"pooled seed sd {pooled_sd:.4f} ({100 * pooled_sd / means.mean():.2f} % of the loss); all-size fit: gamma {full[1]:.3f}, Linf {full[2][0]:.4f}, "
      f"a {full[2][1]:.3f}, rms residual {resid:.4f} ({resid / pooled_sd:.2f} x pooled sd)")
print("power law rejected over this range (rms residual > 1.5 x pooled seed sd)?", "YES" if resid > 1.5 * pooled_sd else "no")
# hold-out: fit on all but the largest N, predict the largest
f5 = fit(Ns[:-1], means[:-1]); pred = predict(f5, Ns[-1]); obs = means[-1]
rng = np.random.default_rng(0); preds = []; gam = []; no_fit = 0
se_hold = L[-1].std(ddof=1) / np.sqrt(len(L[-1]))
for _ in range(1000):
    m = np.array([rng.choice(x, size=len(x), replace=True).mean() for x in L[:-1]])
    f = fit(Ns[:-1], m)
    if f is None:                      # this resample has no decreasing trend at all
        no_fit += 1
        continue
    preds.append(predict(f, Ns[-1]) + rng.normal(0, se_hold)); gam.append(f[1])
lo, hi = np.percentile(preds, [5, 95])
print(f"hold-out N={Ns[-1]:,}: predicted {pred:.4f}, 90 % prediction interval [{lo:.4f}, {hi:.4f}] (half-width {100 * (hi - lo) / 2 / obs:.2f} % of the loss), observed {obs:.4f}")
print(f"  observed inside interval: {'yes' if lo <= obs <= hi else 'NO'}; half-width <= 2 %: {'yes' if (hi - lo) / 2 / obs <= 0.02 else 'NO'}")
print(f"  resamples with no decreasing trend (no valid fit): {no_fit} of 1000")
print(f"  gamma (5 smallest sizes) {f5[1]:.3f}, bootstrap 90 % interval [{np.percentile(gam, 5):.3f}, {np.percentile(gam, 95):.3f}]")
json.dump(dict(pooled_sd=pooled_sd, gamma_all=full[1], rms_residual=float(resid), pred=pred, interval=[float(lo), float(hi)], observed=float(obs),
               gamma_holdout_fit=f5[1]), open(os.path.join(HERE, "results", "p1", "l2a_slot_law.json"), "w"), indent=1)
