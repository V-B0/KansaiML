"""T2 verdict (KANSAI_PROTOCOL.md 12.2, frozen): Kansai with GPU compute against PyTorch-MPS on configs S and M (medians
of 3 runs), CPU/GPU loss agreement over 100 steps, and GPU run-to-run repeatability.
    python t2_analyze.py"""
import json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "t0")
out = dict(configs={})
speed_ok = {}
for c in ("S", "M"):
    kg = [json.load(open(os.path.join(R, f"T2_{c}_kansai_gpu_run{r}.json")))["kansai"]["s_per_step"] for r in (1, 2, 3)]
    t = [json.load(open(os.path.join(R, f"T2_{c}_torch_run{r}.json"))) for r in (1, 2, 3)]
    mps = [x["torch_mps"]["s_per_step"] for x in t]
    cpu = [x["torch_cpu"]["s_per_step"] for x in t]
    tok = json.load(open(os.path.join(R, f"T2_{c}_kansai_gpu_run1.json")))["tokens_per_step"]
    k_cpu = st.median(json.load(open(os.path.join(R, f"T1b_{c}_kansai_run{r}.json")))["kansai"]["s_per_step"] for r in (1, 2, 3))
    ratio = st.median(mps) / st.median(kg)          # Kansai-GPU tokens/s as a fraction of PyTorch-MPS tokens/s
    speed_ok[c] = ratio >= 0.7
    out["configs"][c] = dict(kansai_gpu=kg, torch_mps=mps, torch_cpu=cpu, kansai_cpu_T1b_median=k_cpu,
                             kansai_gpu_tok_s=tok / st.median(kg), torch_mps_tok_s=tok / st.median(mps),
                             fraction_of_mps=ratio, faster_than_kansai_cpu=st.median(kg) < k_cpu)
    print(f"{c}: Kansai-GPU {st.median(kg):.3f} s/step ({tok / st.median(kg):,.0f} tok/s) | PyTorch-MPS {st.median(mps):.3f} s | "
          f"PyTorch-CPU {st.median(cpu):.3f} s | Kansai-CPU (T1b) {k_cpu:.3f} s | Kansai-GPU = {ratio:.2f}x PyTorch-MPS speed")
lc = json.load(open(os.path.join(R, "T2_agree_cpu.json")))["kansai"]["losses"]
lg = json.load(open(os.path.join(R, "T2_agree_gpu.json")))["kansai"]["losses"]
agree = max(abs(a - b) / abs(a) for a, b in zip(lc, lg))
r1 = json.load(open(os.path.join(R, "T2_repeat_1.json")))["kansai"]["losses"]
r2 = json.load(open(os.path.join(R, "T2_repeat_2.json")))["kansai"]["losses"]
out.update(agreement_max_rel=agree, n_losses=len(lc), repeat_identical=r1 == r2)
print(f"CPU vs GPU over {len(lc)} losses: largest relative difference {agree:.2e} (bar <= 1e-3); two GPU runs identical: {r1 == r2}")
exact = agree <= 1e-3 and r1 == r2
faster = all(out["configs"][c]["faster_than_kansai_cpu"] for c in ("S", "M"))
if exact and all(speed_ok.values()):
    v = "PASS"
elif exact and (any(speed_ok.values()) or faster):
    v = "PARTIAL"
else:
    v = "FAIL"
out["verdict"] = v
json.dump(out, open(os.path.join(R, "t2.json"), "w"), indent=1)
print(f"\nT2 verdict: {v}")
