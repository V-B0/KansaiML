"""T3a (KANSAI_PROTOCOL.md 12.2, frozen): the learning-rate sweep winners, and the verdict once the seed-1 runs exist.
    python t3a_analyze.py best S adamw     -> prints the best seed-0 learning rate
    python t3a_analyze.py verdict          -> writes results/t3/t3a.json"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "t3")
SWEEP = {("S", "adamw"): [0.0015, 0.003, 0.006, 0.012], ("M", "adamw"): [0.001, 0.002, 0.004, 0.008],
         ("S", "muon"): [0.01, 0.02, 0.04], ("M", "muon"): [0.01, 0.02, 0.04]}


def path(size, opt, lr, seed):
    return os.path.join(R, f"{opt}_{size}_lr{lr}_seed{seed}.json")


def val(size, opt, lr, seed):
    p = path(size, opt, lr, seed)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return float("inf") if d.get("diverged") else d["val_loss"]


def best(size, opt):
    vals = {lr: val(size, opt, lr, 0) for lr in SWEEP[(size, opt)]}
    missing = [lr for lr, v in vals.items() if v is None]
    if missing:
        raise SystemExit(f"missing sweep runs for {size} {opt}: {missing}")
    return min(vals, key=vals.get), vals


if __name__ == "__main__":
    if sys.argv[1] == "best":
        print(best(sys.argv[2], sys.argv[3])[0])
    else:
        out = dict(pairs=[], sweeps={})
        for size in ("S", "M"):
            (la, va), (lm, vm) = best(size, "adamw"), best(size, "muon")
            out["sweeps"][size] = dict(adamw=va, muon=vm, adamw_best=la, muon_best=lm)
            for seed in (0, 1):
                a, m = val(size, "adamw", la, seed), val(size, "muon", lm, seed)
                out["pairs"].append(dict(size=size, seed=seed, adamw_lr=la, muon_lr=lm, adamw_val=a, muon_val_80pct_steps=m,
                                         muon_wins=bool(m <= a)))
                print(f"{size} seed {seed}: AdamW (lr {la}, 100 % of steps) {a:.4f} | Muon (lr {lm}, 80 % of steps) {m:.4f} | "
                      f"{'Muon <= AdamW' if m <= a else 'AdamW better'}")
        wins = {s: all(p["muon_wins"] for p in out["pairs"] if p["size"] == s) for s in ("S", "M")}
        out["verdict"] = "PASS" if all(wins.values()) else ("PARTIAL" if any(wins.values()) else "FAIL")
        json.dump(out, open(os.path.join(R, "t3a.json"), "w"), indent=1)
        print(f"\nT3a verdict: {out['verdict']} (Muon with 80 % of the steps must match or beat AdamW with 100 % in all four pairs)")
