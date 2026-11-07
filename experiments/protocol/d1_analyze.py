"""D1 verdict (KANSAI_PROTOCOL.md 12.2, frozen).
    python d1_analyze.py best      -> the lambda chosen on seed-0 validation
    python d1_analyze.py verdict"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "d1")
B = "0.6667"


def load(n):
    return json.load(open(os.path.join(R, n)))


if sys.argv[1] == "best":
    v = {lam: load(f"student_seed0_b{B}_lam{lam}.json")["val_loss"] for lam in ("0.5", "0.9")}
    print(min(v, key=v.get))
else:
    lam = sys.argv[2]
    pack = load("pack.json")
    out = dict(lam=float(lam), pack=pack, pairs=[])
    for seed in (0, 1):
        b, s = load(f"base_seed{seed}.json"), load(f"student_seed{seed}_b{B}_lam{lam}.json")
        out["pairs"].append(dict(seed=seed, baseline_test=b["test_loss"], student_test=s["test_loss"], baseline_val=b["val_loss"],
                                 student_val=s["val_loss"], passes=bool(s["test_loss"] <= b["test_loss"])))
        print(f"seed {seed}: baseline (1,831 steps) test {b['test_loss']:.4f} | student (1,220 steps, lambda {lam}) test "
              f"{s['test_loss']:.4f} | {'student <= baseline' if s['test_loss'] <= b['test_loss'] else 'baseline better'}")
    full = os.path.join(R, f"student_seed0_b1.0_lam{lam}.json")
    if os.path.exists(full):
        f = load(os.path.basename(full)); out["student_full_steps_seed0_test"] = f["test_loss"]
        print(f"student with all 1,831 steps (seed 0): test {f['test_loss']:.4f}")
    print(f"pack {pack['pack_bytes'] / 1e6:.1f} MB for {pack['tokens']:,} tokens (split A as tokens: {pack['a_tokens_bytes'] / 1e6:.1f} MB); "
          f"teacher test {pack['teacher_test']:.4f}")
    out["verdict"] = "PASS" if all(p["passes"] for p in out["pairs"]) else "FAIL"
    json.dump(out, open(os.path.join(R, "d1.json"), "w"), indent=1)
    print(f"\nD1 verdict: {out['verdict']} (the student with 2/3 of the steps must match or beat the baseline on test, both seeds)")
