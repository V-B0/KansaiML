#!/bin/bash
# E1b measurement (frozen in KANSAI_PROTOCOL.md 12.2, amendment 1), then the T2b recheck. Needs an idle GPU: the
# owner pauses the always-on GPU services first; GPU utilization is checked for 60 s before and after. Resumable.
S=$HOME/KansaiData
cd "$(dirname "$0")"; mkdir -p results/e1b logs
PY=$S/venv/bin/python
R=${E1B_DIR:-results/e1b}; export E1B_DIR=$R; TP=${T2R_PREFIX:-T2r}   # run 2: E1B_DIR=results/e1b_r2 T2R_PREFIX=T2r2
mkdir -p $R
idle_check() {   # $1: label; fails if any of 60 one-second samples shows GPU load
  local busy=0 u
  for i in $(seq 1 60); do
    u=$(ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | sed 's/.*=//')
    [ "${u:-0}" -gt 10 ] && busy=$((busy+1))
    sleep 1
  done
  echo "$1: $busy of 60 one-second samples showed GPU load (> 10 %)" | tee -a $R/idle_checks.txt
  [ $busy -eq 0 ]
}
idle_check "before" || { echo "the GPU is not idle: is the local model service paused?"; exit 1; }
run() { out=$1; shift; [ -f $R/$out.json ] || $PY -u e1b_engines.py "$@" --out $R/$out.json > logs/e1b_$out.log 2>&1 || { echo "FAILED: $out"; exit 1; }; }
for c in S M; do
  for r in 1 2 3; do run ${c}_cpu_run$r --config $c --mode cpu --steps 5; run ${c}_gpu_run$r --config $c --mode gpu --steps 5; done
  for g in $($PY e1b_analyze.py sweep $c); do run ${c}_sweep_g$g --config $c --mode both --gpu-windows $g --steps 5; done
  G=$($PY e1b_analyze.py pick $c)
  for r in 1 2 3; do run ${c}_both_run$r --config $c --mode both --gpu-windows $G --steps 5; done
  [ $c = S ] && GS=$G
done
[ -f $R/check_S.json ] || $PY -u e1b_engines.py --config S --check --gpu-windows $GS --out $R/check_S.json > logs/e1b_check.log 2>&1 || exit 1
$PY e1b_analyze.py verdict > $R/e1b_verdict.txt 2>&1
# the T2b recheck (MEASURED): T2b's speed runs on the idle GPU
T=results/t0
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for cfg in S M; do for r in 1 2 3; do
  [ -f $T/${TP}_${cfg}_kansai_gpu_run$r.json ] || $PY -u t0_train_bench.py --config $cfg --steps 5 --kansai-gpu --out $T/${TP}_${cfg}_kansai_gpu_run$r.json > logs/${TP}_${cfg}_kgpu_$r.log 2>&1
  [ -f $T/${TP}_${cfg}_torch_run$r.json ] || $PY -u t0_train_bench.py --config $cfg --steps 5 --no-kansai --torch --out $T/${TP}_${cfg}_torch_run$r.json > logs/${TP}_${cfg}_torch_$r.log 2>&1
done; done
TP=$TP $PY - <<'EOF' > $T/${TP}_recheck.txt 2>&1
import json, os, statistics as st
tp = os.environ["TP"]
for c in ("S", "M"):
    k = [json.load(open(f"results/t0/{tp}_{c}_kansai_gpu_run{r}.json"))["kansai"]["s_per_step"] for r in (1, 2, 3)]
    m = [json.load(open(f"results/t0/{tp}_{c}_torch_run{r}.json"))["torch_mps"]["s_per_step"] for r in (1, 2, 3)]
    print(f"{c}: Kansai-GPU {st.median(k):.3f} s/step (runs {', '.join(f'{x:.3f}' for x in k)}) | PyTorch-MPS {st.median(m):.3f} s "
          f"(runs {', '.join(f'{x:.3f}' for x in m)}) | Kansai = {st.median(m) / st.median(k):.2f}x PyTorch-MPS speed")
EOF
sleep 10   # the utilization reading is smoothed: let the last run's own load fade first (amendment 2)
idle_check "after" || echo "the GPU showed load after the runs: results are suspect" | tee -a $R/idle_checks.txt
sysctl vm.swapusage >> $R/e1b_verdict.txt
echo DONE > $R/E1B_DONE.flag
