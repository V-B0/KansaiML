#!/bin/bash
# D5's diagnostic (decided before D5 ran, KANSAI_PROTOCOL.md 12.2): D5-L failed, so L's students are trained on the L
# teacher's full distribution on the fly (no pack), seeds 1-4, D2a's recipe. MEASURED, no bar. Resumable.
S=$HOME/KansaiData; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d5 logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for s in 1 2 3 4; do
  [ -f results/d5/L_online_seed$s.json ] || caffeinate -i $PY -u d1b_full_distill.py --work $W --teacher $W/coreAB0_L.pt --teacher-size L --seed $s --budget 1.0 --out results/d5/L_online_seed$s.json > logs/d5_L_online_$s.log 2>&1 || { echo "FAILED seed $s"; exit 1; }
done
$PY - <<'PY' > results/d5/d5_diag.txt 2>&1
import json, numpy as np
L = lambda p: json.load(open(p))["test_loss"]
S = (1, 2, 3, 4)
on_L = [L(f"results/d5/L_online_seed{s}.json") for s in S]
on_S = [L(f"results/d2/online_seed{s}.json") for s in S]
pk_L = [L(f"results/d5/L_pq64_seed{s}.json") for s in S]
pk_M = [L(f"results/d5/M_pq64_seed{s}.json") for s in S]
pk_S = [L(f"results/d3/pq64_seed{s}.json") for s in S]
base = [L(p) for p in ("results/d1/base_seed1.json", "results/c1/base_seed2.json", "results/c1/base_seed3.json", "results/d2/base_seed4.json")]
row = lambda name, v: print(f"{name:44s} " + ", ".join(f"{x:.4f}" for x in v) + f" | mean {np.mean(v):.4f} (gain over plain {np.mean(base) - np.mean(v):+.4f})")
row("plain training", base)
row("S teacher, full distribution (D2a)", on_S)
row("L teacher, full distribution (D5 diagnostic)", on_L)
row("S teacher, pq64 pack (D3c)", pk_S)
row("M teacher, pq64 pack (D5-M)", pk_M)
row("L teacher, pq64 pack (D5-L)", pk_L)
PY
cat results/d5/d5_diag.txt
