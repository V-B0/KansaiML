#!/bin/bash
# D2 driver (protocol frozen in KANSAI_PROTOCOL.md 12.2). Resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d2 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d2
run() { log=$1; shift; caffeinate -i $PY -u "$@" > logs/$log.log 2>&1 || { echo "FAILED: $log"; exit 1; }; }
[ -f $R/base_seed4.pt ] || run d2_base4 d1_train.py --work $W --mode baseline --seed 4 --budget 1.0 --out $R/base_seed4.json
for s in 1 2 3 4; do [ -f $R/online_seed$s.pt ] || run d2_online$s d1b_full_distill.py --work $W --seed $s --budget 1.0 --out $R/online_seed$s.json; done
for f in tail8 hid8; do
  [ -f $R/pack_$f.json ] || run d2_pack_$f d2_pack.py --work $W --data $D --format $f --out $W/d2_$f.hzip
  for s in 1 2 3 4; do [ -f $R/${f}_seed$s.pt ] || run d2_${f}$s d2_train.py --work $W --pack $W/d2_$f.hzip --format $f --seed $s --out $R/${f}_seed$s.json; done
done
$PY d2_analyze.py --work $W --data $D > $R/d2_verdict.txt 2>&1
echo DONE > $R/D2_DONE.flag
