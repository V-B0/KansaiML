#!/bin/bash
# T2b measurement (frozen in KANSAI_PROTOCOL.md 12.2): T2's speed runs exactly, on an otherwise idle GPU (after D3c);
# agreement and repeatability on fresh random batches. Resumable.
S=$HOME/KansaiData
cd "$(dirname "$0")"; mkdir -p results/t0 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/t0
if pgrep -f "d3_train.py|d1_train.py|d2_train.py|d4_train.py|t3a_muon.py" > /dev/null; then echo "another run is using the GPU"; exit 1; fi
for cfg in S M; do for r in 1 2 3; do
  [ -f $R/T2b_${cfg}_kansai_gpu_run$r.json ] || $PY -u t0_train_bench.py --config $cfg --steps 5 --kansai-gpu --out $R/T2b_${cfg}_kansai_gpu_run$r.json > logs/t2b_${cfg}_kgpu_$r.log 2>&1
  [ -f $R/T2b_${cfg}_torch_run$r.json ] || $PY -u t0_train_bench.py --config $cfg --steps 5 --no-kansai --torch --out $R/T2b_${cfg}_torch_run$r.json > logs/t2b_${cfg}_torch_$r.log 2>&1
done; done
[ -f $R/T2b_agree_cpu.json ] || $PY -u t0_train_bench.py --config S --steps 20 --fresh-batches --out $R/T2b_agree_cpu.json > logs/t2b_agree_cpu.log 2>&1
for r in 1 2; do [ -f $R/T2b_agree_gpu_$r.json ] || $PY -u t0_train_bench.py --config S --steps 20 --fresh-batches --kansai-gpu --out $R/T2b_agree_gpu_$r.json > logs/t2b_agree_gpu_$r.log 2>&1; done
$PY t2b_analyze.py > $R/t2b_verdict.txt 2>&1
sysctl vm.swapusage >> $R/t2b_verdict.txt
echo DONE > $R/T2B_DONE.flag
