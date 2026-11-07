#!/bin/bash
# KD1 (frozen in KANSAI_PROTOCOL.md 12.2): D5-M's pq64 pack, S students on 1/2, 1/3 and 1/4 of the steps, seeds 1-4,
# then the verdict. Resumable: finished students are kept.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/kd1 logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/kd1
echo "kd1 start $(date '+%F %T'), swap: $(sysctl -n vm.swapusage)"
for b in 0.5 0.3333 0.25; do
  for s in 1 2 3 4; do
    [ -f $R/pq64M_b${b}_seed$s.json ] || caffeinate -i $PY -u d3_train.py --work $W --data $D --pack $W/d5_M_pq64.hzip --format pq64 \
      --seed $s --budget $b --out $R/pq64M_b${b}_seed$s.json > logs/kd1_b${b}_$s.log 2>&1 || { echo "FAILED: b$b seed $s"; exit 1; }
  done
done
$PY kd1_analyze.py | tee $R/kd1_verdict.txt
echo "kd1 end $(date '+%F %T')"
