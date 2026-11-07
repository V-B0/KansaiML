"""UL1 (KANSAI_PROTOCOL.md): can a proof of unlearning be forged when every step replays bit for bit?
    python ul1_unlearn.py --data WIKITEXT_DIR --out results/ul1/ul1.json [--steps 512]
A dataset D of fixed windows of WikiText-103, a forget set U inside it, and D' = D minus U. Each step's batch is fixed
by (seed, step, the dataset's commitment), so no prover chooses its batches. Three runs on VC3's small model:
  original  trained on D, with D's schedule;
  honest    the unlearned model: retrained from scratch on D', with D''s schedule;
  forged    claims D''s schedule, but wherever D's schedule would have shown it a window of U, one of the batch's
            windows is that window instead (the forging idea of Zhang et al., ICML 2024: keep U's influence and
            present a transcript that looks like training without it).
Two verifiers replay a transcript's segments (a checkpoint every K steps, as in proof-of-learning, for K = 1, 16, 32)
from the claimed checkpoint with the claimed batches: the exact one compares SHA-256 of the end states; the tolerance
one accepts a segment whose replayed end is within eps of the claim, relative to the segment's change, with eps the
largest such distance between this machine's CPU and GPU replaying the honest run's segments: the noise a tolerance
verifier has to accept between honest machines."""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
import kansai
from kansai import optim
from kansai.verify import restore, snapshot, snapshot_hash
import x1_train as x1

x1.D, x1.L, x1.NH, x1.W, x1.T = 64, 2, 4, 256, 64      # VC3's small model
BATCH, LR, WARMUP, SEED, N_DATA, N_FORGET = 8, 0.004, 200, 11, 2048, 16


def commitment(windows):
    return hashlib.sha256(np.asarray(sorted(windows), np.int64).tobytes()).hexdigest()


def schedule(windows, k):
    """Step k's batch over a dataset of window offsets: fixed by the seed, the step and the dataset's commitment."""
    rng = np.random.default_rng([SEED, k, int(commitment(windows)[:15], 16)])
    return [windows[i] for i in rng.integers(0, len(windows), BATCH)]


class Trainer:
    def __init__(self, train):
        self.train = train
        self.model = x1.LM("dense", SEED)
        self.params = self.model.parameters()
        self.opt = optim.AdamW(self.params, lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
        self.init = snapshot(self.params, self.opt)

    def _ce(self, w):
        n = len(w) * x1.T
        return self.model(w[:, :-1].tolist()).reshape([n, x1.V]).cross_entropy_index(w[:, 1:].reshape(-1))

    def step(self, snap, k, batch, inject=()):
        """Step k from state snap on `batch`. `inject` lists (j, window, alpha): the batch's window j counts for
        1 - alpha of itself and alpha of `window` (alpha 1 replaces it outright)."""
        restore(self.params, self.opt, snap)
        w = np.stack([self.train[i:i + x1.T + 1] for i in batch]).astype(np.int64)
        self.opt.lr = LR * min(1.0, k / WARMUP)
        self.opt.zero_grad()
        loss = self._ce(w)
        for j, u, alpha in inject:
            wu = self.train[u:u + x1.T + 1][None].astype(np.int64)
            diff = self._ce(wu).sub(self._ce(w[j:j + 1]))
            loss = loss.add(diff.mul(kansai._core.from_flat([alpha / len(batch)], [1])))
        loss.backward()
        optim.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return snapshot(self.params, self.opt)

    def start(self):
        return snapshot(self.params, self.opt)

    def loss(self, snap, windows):
        restore(self.params, self.opt, snap)
        w = np.stack([self.train[i:i + x1.T + 1] for i in windows]).astype(np.int64)
        n = len(w) * x1.T
        return float(np.frombuffer(self.model(w[:, :-1].tolist()).reshape([n, x1.V]).cross_entropy_index(w[:, 1:].reshape(-1)).tobytes(), np.float32)[0])


def flat(snap):
    return np.concatenate([p.ravel() for p in snap["params"]])


def run(tr, n, batches, injects=None):
    s, states = tr.init, []                              # every run from the same initial state
    states.append(s)
    for k in range(1, n + 1):
        s = tr.step(s, k, batches[k - 1], injects[k - 1] if injects else ())
        states.append(s)
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=512)
    a = ap.parse_args()
    t0 = time.time()
    train = np.memmap(os.path.join(a.data, "train.u16"), np.uint16, "r")
    rng = np.random.default_rng(42)
    D = sorted(set(int(x) for x in rng.integers(0, len(train) - x1.T - 1, N_DATA)))
    U = sorted(int(x) for x in np.random.default_rng(7).choice(D, N_FORGET, replace=False))
    Dp = [w for w in D if w not in set(U)]
    n = a.steps
    sched_D = [schedule(D, k) for k in range(1, n + 1)]
    sched_Dp = [schedule(Dp, k) for k in range(1, n + 1)]
    U_set = set(U)
    injects = [[(j, u, None) for j, u in enumerate(w for w in sched_D[k] if w in U_set)] for k in range(n)]
    forged_steps = [k + 1 for k in range(n) if injects[k]]
    kansai.use_gpu(False)
    tr = Trainer(train)
    original, honest = run(tr, n, sched_D), run(tr, n, sched_Dp)
    print(f"U seen {sum(len(x) for x in injects)} times by the original, at {len(forged_steps)} steps; {time.time() - t0:.0f}s", flush=True)

    def verify(states, K, on_gpu=False):
        """Proof-of-learning style: the transcript keeps a checkpoint every K steps; replay each segment of K steps from
        its claimed checkpoint with the claimed batches (D''s schedule). Per segment: does the replayed end's hash equal
        the claim, and the replayed end's distance from the claim relative to the segment's total change."""
        kansai.use_gpu(on_gpu)
        exact, rel = [], []
        for start in range(0, n, K):
            r = states[start]
            for k in range(start + 1, min(start + K, n) + 1):
                r = tr.step(r, k, sched_Dp[k - 1])
            end = states[min(start + K, n)]
            exact.append(snapshot_hash(r) == snapshot_hash(end))
            change = np.linalg.norm(flat(end) - flat(states[start]))
            rel.append(float(np.linalg.norm(flat(r) - flat(end)) / max(change, 1e-30)))
        kansai.use_gpu(False)
        return exact, rel

    KS = (1, 16, 32)
    honest_K, eps = {}, {}
    for K in KS:
        h_exact, _ = verify(honest, K)
        g_exact, g_rel = verify(honest, K, on_gpu=True)          # honest segments replayed on another device
        honest_K[K] = dict(segments=len(h_exact), exact_accepted=sum(h_exact), cpu_gpu_identical=sum(g_exact), eps=max(g_rel))
        eps[K] = max(g_rel)
        print(f"honest K={K}: {json.dumps(honest_K[K])}", flush=True)
    loss_U = lambda st: tr.loss(st[-1], U)
    kept = Dp[:64]
    base = dict(original=loss_U(original), honest=loss_U(honest))
    alphas = []
    for alpha in (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        inj = [[(j, u, alpha) for j, u, _ in x] for x in injects]
        forged = run(tr, n, sched_Dp, inj)
        changed = snapshot_hash(forged[-1]) != snapshot_hash(honest[-1])
        rec = dict(alpha=alpha, bits_changed=changed, loss_on_U=loss_U(forged), loss_on_U_drop=base["honest"] - loss_U(forged),
                   loss_on_kept_drop=tr.loss(honest[-1], kept) - tr.loss(forged[-1], kept), K={})
        for K in KS:
            bad = sorted({(k - 1) // K for k in forged_steps})
            f_exact, f_rel = verify(forged, K)
            rec["K"][K] = dict(forged_segments=len(bad), exact_rejected=sum(not f_exact[i] for i in bad),
                               tolerance_accepted=sum(f_rel[i] <= eps[K] for i in bad),
                               rel_max=max(f_rel[i] for i in bad), rel_median=float(np.median([f_rel[i] for i in bad])))
        alphas.append(rec)
        print(f"alpha {alpha:g}: " + json.dumps(rec), f"{time.time() - t0:.0f}s", flush=True)
    leaky = [r for r in alphas if any(v["tolerance_accepted"] == v["forged_segments"] for v in r["K"].values())]
    out = dict(steps=n, batch=BATCH, data_windows=len(D), forget_windows=len(U), commitment_D=commitment(D),
               commitment_Dp=commitment(Dp), forged_steps=forged_steps, honest=honest_K, loss_on_U=base, alphas=alphas,
               wall=time.time() - t0)
    bars = dict(a=honest_K[1]["exact_accepted"] == n,
                b=all(v["exact_rejected"] == v["forged_segments"] for r in alphas if r["bits_changed"] for v in r["K"].values()),
                c=any(r["loss_on_U_drop"] > 0 for r in leaky))
    out.update(bars=bars, verdict="PASS" if all(bars.values()) else "FAIL",
               largest_alpha_tolerance_passes=max((r["alpha"] for r in leaky), default=None))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(verdict=out["verdict"], bars=bars, largest_alpha_tolerance_passes=out["largest_alpha_tolerance_passes"])), flush=True)


if __name__ == "__main__":
    main()
