"""D6 verdict (KANSAI_PROTOCOL.md 12.2, frozen): the teacher assistant's pq64 students against D5-M's.
    python d6_analyze.py"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
L = lambda rel: json.load(open(os.path.join(R, rel + ".json")))["test_loss"]
SEEDS = (1, 2, 3, 4)
ref = {s: L(f"d5/M_pq64_seed{s}") for s in SEEDS}
rmean = float(np.mean(list(ref.values()))); need = rmean - 0.02
t = {s: L(f"d6/MTA_pq64_seed{s}") for s in SEEDS}
m = float(np.mean(list(t.values())))
wins = sum(t[s] < ref[s] for s in SEEDS)
chk = json.load(open(os.path.join(R, "d6", "check_MTA_pq64.json")))
m_chk = json.load(open(os.path.join(R, "d5", "check_M_pq64.json")))
l_chk = json.load(open(os.path.join(R, "d5", "check_L_pq64.json")))
l_online = float(np.mean([L(f"d5/L_online_seed{s}") for s in SEEDS])); l_pack = float(np.mean([L(f"d5/L_pq64_seed{s}") for s in SEEDS]))
v = "PASS" if m <= need and wins >= 3 else "FAIL"
out = dict(reference=ref, reference_mean=rmean, threshold=need, test=t, mean=m, wins=wins, verdict=v,
           assistant_test_loss=chk["teacher_test_loss"], assistant_pack_kl=chk["kl"], m_teacher_test_loss=m_chk["teacher_test_loss"],
           m_pack_kl=m_chk["kl"], l_teacher_test_loss=l_chk["teacher_test_loss"], l_online_mean=l_online, l_pack_mean=l_pack)
json.dump(out, open(os.path.join(R, "d6", "d6.json"), "w"), indent=1)
print(f"teachers' test loss: L {l_chk['teacher_test_loss']:.4f} | the assistant (M taught by L) {chk['teacher_test_loss']:.4f} | "
      f"M on data alone {m_chk['teacher_test_loss']:.4f}")
print(f"pq64 KL from its teacher: the assistant {chk['kl']:.4f}, M {m_chk['kl']:.4f}")
print(f"students of the assistant's pack: " + ", ".join(f"{t[s]:.4f}" for s in SEEDS) + f" | mean {m:.4f}")
print(f"students of M's pack (D5-M):      " + ", ".join(f"{ref[s]:.4f}" for s in SEEDS) + f" | mean {rmean:.4f}")
print(f"L taught directly: {l_online:.4f} on the fly, {l_pack:.4f} through its pq64 pack")
print(f"\nD6 verdict: {v} (mean <= {need:.4f} and better than D5-M's student in >= 3 of 4 seeds; {wins} of 4)")
