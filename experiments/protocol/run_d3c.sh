#!/bin/bash
# D3c driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): hid4 and pq64 packs, checked, four students each. Resumable.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d3 logs
PY=$S/venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d3
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; exit 1; }; }
for f in hid4 pq64; do
  [ -f $R/pack_$f.json ] || run d3_pack_$f d3_formats.py --work $W --data $D --format $f --out $W/d3_$f.hzip
  [ -f $R/check_$f.json ] || run d3_check_$f d3_analyze.py check $f --work $W --data $D
  for s in 1 2 3 4; do [ -f $R/${f}_seed$s.pt ] || run d3_${f}_$s d3_train.py --work $W --data $D --pack $W/d3_$f.hzip --format $f --seed $s --out $R/${f}_seed$s.json; done
done
$PY d3c_analyze.py > $R/d3c_verdict.txt 2>&1
echo DONE > $R/D3C_DONE.flag
