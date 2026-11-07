"""D5 verdict (KANSAI_PROTOCOL.md 12.2, frozen): students of stronger teachers' pq64 packs against the S teacher's.
    python d5_analyze.py"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
L = lambda rel: json.load(open(os.path.join(R, rel + ".json")))["test_loss"]
SEEDS = (1, 2, 3, 4)
ref = {s: L(f"d3/pq64_seed{s}") for s in SEEDS}                 # the S teacher's pq64 students (D3c)
rmean = float(np.mean(list(ref.values())))
need = rmean - 0.02
base = float(np.mean([L(r) for r in ("d1/base_seed1", "c1/base_seed2", "c1/base_seed3", "d2/base_seed4")]))
out = dict(reference=ref, reference_mean=rmean, threshold=need, baseline_mean=base, teachers={})
print(f"S teacher's pq64 students (D3c): " + ", ".join(f"{ref[s]:.4f}" for s in SEEDS) + f" | mean {rmean:.4f}; plain training {base:.4f}")
means = {"S": rmean}
for size in ("M", "L"):
    chk = json.load(open(os.path.join(R, "d5", f"check_{size}_pq64.json")))
    t = {s: L(f"d5/{size}_pq64_seed{s}") for s in SEEDS}
    m = float(np.mean(list(t.values()))); means[size] = m
    wins = sum(t[s] < ref[s] for s in SEEDS)
    v = "PASS" if m <= need and wins >= 3 else "FAIL"
    out["teachers"][size] = dict(test=t, mean=m, wins_vs_reference=wins, teacher_test_loss=chk["teacher_test_loss"], pack_kl=chk["kl"],
                                 gain_over_plain=base - m, verdict=v)
    print(f"D5-{size}: teacher test loss {chk['teacher_test_loss']:.4f}, pq64 KL {chk['kl']:.4f} | students " +
          ", ".join(f"{t[s]:.4f}" for s in SEEDS) + f" | mean {m:.4f} ({rmean - m:+.4f} vs the S teacher's), "
          f"better in {wins} of 4 seeds -> {v}")
out["trend_credited"] = means["S"] > means["M"] > means["L"]
json.dump(out, open(os.path.join(R, "d5", "d5.json"), "w"), indent=1)
print(f"\nD5 verdict: D5-L {out['teachers']['L']['verdict']}, D5-M {out['teachers']['M']['verdict']} "
      f"(threshold {need:.4f} and >= 3 of 4 seeds); trend S > M > L {'credited' if out['trend_credited'] else 'not credited'}")
