"""VC3 (KANSAI_PROTOCOL.md, Track VC, frozen): can a referee find a cheating machine by replaying one step? An honest
machine against four kinds of cheat at a random step, 10 trials each, and 10 pairs of honest machines with 1 and 8
threads, on a small model on WikiText-103, on the CPU.
    python vc3_dispute.py --data D --out OUT            (the whole test)
    python vc3_dispute.py --data D --hashes SEED --out F (one honest run's 65 hashes; run with KANSAI_THREADS set)"""
import argparse, json, math, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import numpy as np
from kansai import optim
from kansai.verify import Run, restore, settle, snapshot, snapshot_hash
import x1_train as x1

x1.D, x1.L, x1.NH, x1.W, x1.T = 64, 2, 4, 256, 64  # VC3's small model: MX1's code at a smaller size
N, BATCH, LR, WARMUP = 64, 8, 0.004, 200
CHEATS = ("skip", "noise", "swap", "final")


class Machine:
    def __init__(self, train, seed):
        self.train, self.seed = train, seed
        self.model = x1.LM("dense", seed)
        self.params = self.model.parameters()
        self.opt = optim.AdamW(self.params, lr=LR, betas=(0.9, 0.95), weight_decay=0.1)

    def batch(self, k, offset=0):
        at = np.random.default_rng([self.seed, k + offset]).integers(0, len(self.train) - x1.T - 1, BATCH)
        return np.stack([self.train[i:i + x1.T + 1] for i in at]).astype(np.int64)

    def step(self, snap, k, cheat=None, rng=None):
        """Step k: state k-1 to state k, honestly unless `cheat` says otherwise."""
        if cheat == "skip":
            return snap
        restore(self.params, self.opt, snap)
        w = self.batch(k, 10 ** 6 if cheat == "swap" else 0)
        self.opt.lr = LR * min(1.0, k / WARMUP)
        self.opt.zero_grad()
        n = len(w) * x1.T
        self.model(w[:, :-1].tolist()).reshape([n, x1.V]).cross_entropy_index(w[:, 1:].reshape(-1)).backward()
        optim.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        out = snapshot(self.params, self.opt)
        if cheat in ("noise", "final"):
            i = int(rng.integers(len(out["params"])))
            p = out["params"][i]
            out["params"][i] = p + (np.float32(1e-3) * np.sqrt(np.mean(p ** 2)) * rng.standard_normal(p.shape)).astype(np.float32)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--hashes", type=int)
    a = ap.parse_args()
    train = np.memmap(os.path.join(a.data, "train.u16"), np.uint16, "r")
    if a.hashes is not None:
        m = Machine(train, a.hashes)
        json.dump(Run(snapshot(m.params, m.opt), m.step, N).hashes, open(a.out, "w"))
        return
    t0, rng, disputes, pairs = time.time(), np.random.default_rng(3), [], []
    for trial in range(10):
        for cheat in CHEATS:
            seed = 100 + 10 * trial + CHEATS.index(cheat)
            m = Machine(train, seed)
            start = snapshot(m.params, m.opt)
            j = N if cheat == "final" else int(rng.integers(1, N + 1))
            noise_seed = int(rng.integers(2 ** 31))
            honest = Run(start, m.step, N)
            # the cheat's noise is fixed per trial, so recomputing a state gives the same one, as a real cheat's would
            bad = Run(start, lambda s, k: m.step(s, k, cheat if k == j else None, np.random.default_rng(noise_seed)), N)
            first, second = (honest, bad) if trial % 2 == 0 else (bad, honest)  # neither side always asked first
            r = settle(first, second, N, snapshot_hash(start), m.step)
            disputes.append(dict(cheat=cheat, trial=trial, seed=seed, cheat_step=j, found=r and r["step"],
                                 blamed=r and ["honest" if p is honest else "cheat" for p in r["blamed"]],
                                 requests=r and list(r["requests"]), replayed=r and r["replayed"]))
            print(json.dumps(disputes[-1]), f"{time.time() - t0:.0f}s", flush=True)
    for trial in range(10):
        seed, hashes = 500 + trial, []
        for threads in (1, 8):
            f = a.out + f".pair{trial}_t{threads}.json"
            subprocess.run([sys.executable, __file__, "--data", a.data, "--hashes", str(seed), "--out", f],
                           env=dict(os.environ, KANSAI_THREADS=str(threads)), check=True)
            hashes.append(json.load(open(f)))
            os.remove(f)
        pairs.append(dict(seed=seed, agree=sum(x == y for x, y in zip(*hashes)), states=N + 1))
        print(json.dumps(pairs[-1]), f"{time.time() - t0:.0f}s", flush=True)
    bars = dict(
        a=all(d["blamed"] == ["cheat"] for d in disputes),
        b=all(d["found"] == d["cheat_step"] for d in disputes),
        c=all(d["requests"] and max(d["requests"]) <= math.ceil(math.log2(N)) + 1 and d["replayed"] == 1 for d in disputes),
        d=all(p["agree"] == p["states"] for p in pairs))
    res = dict(test="VC3", disputes=disputes, pairs=pairs, bars=bars, verdict="PASS" if all(bars.values()) else "FAIL",
               max_requests=max(max(d["requests"] or [0]) for d in disputes), wall=time.time() - t0)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(dict(verdict=res["verdict"], bars=bars, max_requests=res["max_requests"], wall=round(res["wall"]))), flush=True)


if __name__ == "__main__":
    main()
