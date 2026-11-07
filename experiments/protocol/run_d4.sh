#!/bin/bash
# D4 driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): the chosen and random selective packs, four students each,
# then the verdict. Resumable.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d4 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d4
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; exit 1; }; }
for arm in chosen random; do
  [ -f $R/pack_$arm.json ] || run d4_pack_$arm d4_pack.py --work $W --data $D --select $arm --frac 0.27 --out $W/d4_$arm.hzip
  for s in 1 2 3 4; do [ -f $R/${arm}_seed$s.pt ] || run d4_${arm}_$s d4_train.py --work $W --data $D --pack $W/d4_$arm.hzip --seed $s --out $R/${arm}_seed$s.json; done
done
$PY d4_analyze.py > $R/d4_verdict.txt 2>&1
echo DONE > $R/D4_DONE.flag
