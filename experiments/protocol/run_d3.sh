#!/bin/bash
# D3 driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): the rate-distortion map, the fixed choice of B16 and B32, their
# packs (each checked by decoding it), four students each, then the verdict. Resumable.
S=$HOME/KansaiData
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d3 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d3
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; exit 1; }; }
[ -f $R/rate.json ] || run d3_rate d3_rate.py --work $W --data $D
# B16 and B32 by the frozen rule, then (amendment 1) hid8 from the rebuilt teacher as the reference
for tag in B16 B32 REF; do
  if [ $tag = REF ]; then f=hid8; else f=$($PY -c "import json; print(json.load(open('$R/rate.json'))['$tag'])"); fi
  [ -f $R/pack_$f.json ] || run d3_pack_$f d3_formats.py --work $W --data $D --format $f --out $W/d3_$f.hzip
  [ -f $R/check_$f.json ] || run d3_check_$f d3_analyze.py check $f --work $W --data $D
  for s in 1 2 3 4; do [ -f $R/${f}_seed$s.pt ] || run d3_${f}_$s d3_train.py --work $W --data $D --pack $W/d3_$f.hzip --format $f --seed $s --out $R/${f}_seed$s.json; done
done
$PY d3_analyze.py verdict > $R/d3_verdict.txt 2>&1
echo DONE > $R/D3_DONE.flag
