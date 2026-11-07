#!/bin/bash
# D7 driver (frozen in KANSAI_PROTOCOL.md 12.2): the m = 20 table, the control (must match exactly), soft counts from L and M,
# files at the fixed budget, the verdict. Resumable.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d7 logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d7
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; tail -3 logs/$log.log; exit 1; }; }
[ -f $W/d7_hard_m20.npz ] || run d7_table d7_files.py table --work $W --data $D --out $W/d7_hard_m20.npz
[ -f $W/d7_soft_control.npz ] || run d7_control d7_build.py --work $W --table $W/d7_hard_m20.npz --control --out $W/d7_soft_control.npz
for z in L M; do
  [ -f $W/d7_soft_$z.npz ] || run d7_soft_$z d7_build.py --work $W --table $W/d7_hard_m20.npz --size $z --teacher $W/coreAB0_$z.pt --out $W/d7_soft_$z.npz
  [ -f $R/files_$z.json ] || run d7_files_$z d7_files.py files --work $W --data $D --table $W/d7_hard_m20.npz --soft $W/d7_soft_$z.npz --tag $z
done
$PY d7_eval.py --work $W --data $D > $R/d7_verdict.txt 2>&1
sysctl vm.swapusage >> $R/d7_verdict.txt
echo DONE > $R/D7_DONE.flag
