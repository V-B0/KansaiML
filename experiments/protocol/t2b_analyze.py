"""T2b verdict (KANSAI_PROTOCOL.md 12.2, frozen 2026-10-23 before the build): Kansai's asynchronous GPU path against
PyTorch-MPS on configs S and M (medians of 3 runs, T2's measurement), against T2's own Kansai-GPU times, CPU/GPU
agreement over 20 steps of fresh random batches (absolute), and GPU run-to-run repeatability.
    python t2b_analyze.py"""
import json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "t0")
T2_KANSAI_GPU = {"S": 0.507, "M": 0.352}   # T2's medians, s/step (the PARTIAL grade's reference)
load = lambda f: json.load(open(os.path.join(R, f)))
out = dict(configs={})
for c in ("S", "M"):
    kg = [load(f"T2b_{c}_kansai_gpu_run{r}.json")["kansai"]["s_per_step"] for r in (1, 2, 3)]
    t = [load(f"T2b_{c}_torch_run{r}.json") for r in (1, 2, 3)]
    mps = [x["torch_mps"]["s_per_step"] for x in t]
    cpu = [x["torch_cpu"]["s_per_step"] for x in t]
    tok = load(f"T2b_{c}_kansai_gpu_run1.json")["tokens_per_step"]
    ratio = st.median(mps) / st.median(kg)          # Kansai-GPU tokens/s as a fraction of PyTorch-MPS tokens/s
    vs_t2 = T2_KANSAI_GPU[c] / st.median(kg)
    out["configs"][c] = dict(kansai_gpu=kg, torch_mps=mps, torch_cpu=cpu, kansai_gpu_tok_s=tok / st.median(kg),
                             torch_mps_tok_s=tok / st.median(mps), fraction_of_mps=ratio, speedup_vs_t2=vs_t2)
    print(f"{c}: Kansai-GPU {st.median(kg):.3f} s/step ({tok / st.median(kg):,.0f} tok/s) | PyTorch-MPS {st.median(mps):.3f} s | "
          f"PyTorch-CPU {st.median(cpu):.3f} s | Kansai-GPU = {ratio:.2f}x PyTorch-MPS speed, {vs_t2:.2f}x T2's Kansai-GPU "
          f"({T2_KANSAI_GPU[c]:.3f} s)")
lc = load("T2b_agree_cpu.json")["kansai"]["losses"]
g1 = load("T2b_agree_gpu_1.json")["kansai"]["losses"]
g2 = load("T2b_agree_gpu_2.json")["kansai"]["losses"]
assert load("T2b_agree_cpu.json")["fresh_batches"] and load("T2b_agree_gpu_1.json")["fresh_batches"]
agree = max(abs(a - b) for a, b in zip(lc, g1))
out.update(agreement_max_abs=agree, n_losses=len(lc), repeat_identical=g1 == g2, first_losses_cpu=lc[:3], first_losses_gpu=g1[:3])
print(f"CPU vs GPU over {len(lc)} losses on fresh batches: largest absolute difference {agree:.2e} (bar <= 1e-3); "
      f"two GPU runs identical: {g1 == g2}")
exact = agree <= 1e-3 and g1 == g2
if exact and all(out["configs"][c]["fraction_of_mps"] >= 0.7 for c in ("S", "M")):
    v = "PASS"
elif exact and all(out["configs"][c]["speedup_vs_t2"] >= 2.0 for c in ("S", "M")):
    v = "PARTIAL"
else:
    v = "FAIL"
out["verdict"] = v
json.dump(out, open(os.path.join(R, "t2b.json"), "w"), indent=1)
print(f"\nT2b verdict: {v}")
