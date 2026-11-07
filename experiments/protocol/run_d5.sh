#!/bin/bash
# D5 driver (frozen in KANSAI_PROTOCOL.md 12.2): M and L teachers on A+B, a pq64 pack from each (checked), four S
# students each, then the verdict. Resumable; M first, so its results come early.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d5 logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d5
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; exit 1; }; }
for z in M L; do
  micro=""; [ $z = L ] && micro="--micro 16"
  [ -f $W/coreAB0_$z.pt ] || run d5_teacher_$z gate1a_train.py --data $W/dirAB --out $R/teacher_$z.json --size $z --seed 0 --tokens 1.34e8 $micro --save $W/coreAB0_$z.pt
  [ -f $R/check_${z}_pq64.json ] || run d5_pack_$z d5_pack.py --work $W --data $D --size $z --teacher $W/coreAB0_$z.pt --format pq64 --out $W/d5_${z}_pq64.hzip
  for s in 1 2 3 4; do
    [ -f $R/${z}_pq64_seed$s.json ] || run d5_${z}_$s d3_train.py --work $W --data $D --pack $W/d5_${z}_pq64.hzip --format pq64 --seed $s --out $R/${z}_pq64_seed$s.json
  done
done
$PY d5_analyze.py > $R/d5_verdict.txt 2>&1
sysctl vm.swapusage >> $R/d5_verdict.txt
echo DONE > $R/D5_DONE.flag
