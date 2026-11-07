#!/bin/bash
# D8 driver (frozen in KANSAI_PROTOCOL.md 12.2): the token control, each core's state codes, files at the fixed budget for both
# schemes, shuffled controls, the verdict. Resumable. WORK, RES and BUDGET can be set for a rehearsal on a slice.
S=$HOME/KansaiData
D=$S/wikitext103; W=${WORK:-$S/p3}; R=${RES:-results/d8}; BD=${BUDGET:-47031076}
cd "$(dirname "$0")"; mkdir -p $R logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; tail -3 logs/$log.log; exit 1; }; }
[ -f $R/control.json ] || run d8_control d8_files.py control --work $W --data $D --ref $W/knowledge_x_m50K255.hzip --results $R
for spec in tuned0:c1/base_seed0.pt tuned1:d1/base_seed1.pt tuned2:c1/base_seed2.pt tuned3:c1/base_seed3.pt; do
  c=${spec%%:*}; p=results/${spec#*:}
  [ -f $W/d8_codes_${c}_test.npy ] || run d8_codes_$c d8_codes.py --work $W --weights $p --tag $c
  for sch in S H; do
    [ -f $R/file_${sch}_$c.json ] || run d8_files_${sch}_$c d8_files.py files --work $W --data $D --scheme $sch --tag $c --budget $BD --results $R
  done
done
for sch in S H; do
  m=$($PY -c "import json;print(json.load(open('$R/file_${sch}_tuned0.json'))['m'])")
  [ -f $W/d8_shuffled_${sch}_tuned0.hzip ] || run d8_shuffled_$sch d8_files.py shuffled --work $W --data $D --scheme $sch --tag tuned0 --m $m --results $R
done
$PY d8_eval.py --work $W --data $D --results $R $EVAL_FLAGS > $R/d8_verdict.txt 2>&1
sysctl vm.swapusage >> $R/d8_verdict.txt
echo DONE > $R/D8_DONE.flag
