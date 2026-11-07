#!/bin/bash
# D6 driver (frozen in KANSAI_PROTOCOL.md 12.2): an M teacher assistant distilled from L on A+B, its pq64 pack
# (checked), four S students, then the verdict. Resumable.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d6 logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d6
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; exit 1; }; }
[ -f $W/coreAB0_MTA.pt ] || run d6_assistant d6_ta_train.py --data $W/dirAB --size M --teacher $W/coreAB0_L.pt --teacher-size L --seed 0 --tokens 1.34e8 --micro 16 --out $R/assistant.json --save $W/coreAB0_MTA.pt
[ -f $R/check_MTA_pq64.json ] || run d6_pack d5_pack.py --work $W --data $D --size M --teacher $W/coreAB0_MTA.pt --format pq64 --tag MTA --results $R --out $W/d6_MTA_pq64.hzip
for s in 1 2 3 4; do
  [ -f $R/MTA_pq64_seed$s.json ] || run d6_student_$s d3_train.py --work $W --data $D --pack $W/d6_MTA_pq64.hzip --format pq64 --seed $s --out $R/MTA_pq64_seed$s.json
done
$PY d6_analyze.py > $R/d6_verdict.txt 2>&1
sysctl vm.swapusage >> $R/d6_verdict.txt
echo DONE > $R/D6_DONE.flag
