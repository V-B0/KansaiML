#!/bin/bash
# T2 measurement (frozen in KANSAI_PROTOCOL.md 12.2): run only on an otherwise idle GPU (queued after T3a and T3b').
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
cd "$(dirname "$0")"; mkdir -p results/t0 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/t0
for cfg in S M; do for r in 1 2 3; do
  [ -f $R/T2_${cfg}_kansai_gpu_run$r.json ] || $PY -u t0_train_bench.py --config $cfg --steps 5 --kansai-gpu --out $R/T2_${cfg}_kansai_gpu_run$r.json > logs/t2_${cfg}_kgpu_$r.log 2>&1
  [ -f $R/T2_${cfg}_torch_run$r.json ] || $PY -u t0_train_bench.py --config $cfg --steps 5 --no-kansai --torch --out $R/T2_${cfg}_torch_run$r.json > logs/t2_${cfg}_torch_$r.log 2>&1
done; done
[ -f $R/T2_agree_cpu.json ] || $PY -u t0_train_bench.py --config S --steps 100 --out $R/T2_agree_cpu.json > logs/t2_agree_cpu.log 2>&1
[ -f $R/T2_agree_gpu.json ] || $PY -u t0_train_bench.py --config S --steps 100 --kansai-gpu --out $R/T2_agree_gpu.json > logs/t2_agree_gpu.log 2>&1
for r in 1 2; do [ -f $R/T2_repeat_$r.json ] || $PY -u t0_train_bench.py --config S --steps 20 --kansai-gpu --out $R/T2_repeat_$r.json > logs/t2_repeat_$r.log 2>&1; done
$PY t2_analyze.py > $R/t2_verdict.txt 2>&1
sysctl vm.swapusage >> $R/t2_verdict.txt
echo DONE > $R/T2_DONE.flag
