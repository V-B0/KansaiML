#!/bin/bash
# D1 driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): the pack, two baselines, the lambda choice on seed 0, the
# seed-1 student, a full-length student for information, then the verdict. Resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/d1 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
R=results/d1
[ -f $W/d1_pack_A.hzip ] && [ -f $R/pack.json ] || caffeinate -i $PY -u d1_pack.py --work $W --data $D --teacher $W/coreAB0.pt --out $W/d1_pack_A.hzip > logs/d1_pack.log 2>&1 || exit 1
for s in 0 1; do [ -f $R/base_seed$s.json ] || caffeinate -i $PY -u d1_train.py --work $W --mode baseline --seed $s --budget 1.0 --out $R/base_seed$s.json > logs/d1_base$s.log 2>&1 || exit 1; done
st() {  # seed lambda budget
  out=$R/student_seed$1_b$3_lam$2.json; [ -f $out ] && return
  caffeinate -i $PY -u d1_train.py --work $W --mode student --pack $W/d1_pack_A.hzip --lam $2 --seed $1 --budget $3 --out $out > logs/d1_student$1_lam$2_b$3.log 2>&1 || exit 1
}
st 0 0.5 0.6667; st 0 0.9 0.6667
best=$($PY d1_analyze.py best)
st 1 $best 0.6667
st 0 $best 1.0
$PY d1_analyze.py verdict $best > $R/d1_verdict.txt 2>&1
echo DONE > $R/D1_DONE.flag
