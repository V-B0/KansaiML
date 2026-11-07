#!/bin/bash
# T3c driver (frozen in KANSAI_PROTOCOL.md 12.2): the sweep on seed 0, the best f on seed 1, the verdict. Resumable.
S=$HOME/KansaiData
D=$S/wikitext103
cd "$(dirname "$0")"; mkdir -p results/t3c logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/t3c
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; tail -3 logs/$log.log; exit 1; }; }
one() { z=$1; f=$2; s=$3; lr=$4; tok=$5; [ -f $R/${z}_f${f}_seed$s.json ] || run t3c_${z}_f${f}_seed$s t3c_growth.py --data $D --size $z --lr $lr --tokens $tok --f $f --seed $s --out $R/${z}_f${f}_seed$s.json; }
for spec in "S 0.012 30e6" "M 0.008 45e6"; do
  set -- $spec; z=$1; lr=$2; tok=$3
  for f in 0.2 0.4 0.6; do one $z $f 0 $lr $tok; done
  b=$($PY t3c_analyze.py best $z); one $z $b 1 $lr $tok
done
$PY t3c_analyze.py > $R/t3c_verdict.txt 2>&1
sysctl vm.swapusage >> $R/t3c_verdict.txt
echo DONE > $R/T3C_DONE.flag
