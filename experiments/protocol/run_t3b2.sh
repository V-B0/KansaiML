#!/bin/bash
# T3b' driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): seed 0 at alpha 0.5 and 1.0, the better one by validation
# loss with seed 1, then the verdict. Resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/t3 logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
run() {  # seed alpha
  out=results/t3/lres_seed$1_a$2.json; [ -f $out ] && return
  caffeinate -i $PY -u t3b2_logit_residual.py --work $W --data $D --seed $1 --alpha $2 --save $W/lres$1_a$2.pt --out $out > logs/t3b2_seed$1_a$2.log 2>&1 || exit 1
}
run 0 0.5; run 0 1.0
best=$($PY -c "import json; v={a: json.load(open(f'results/t3/lres_seed0_a{a}.json'))['val_combined'] for a in ('0.5','1.0')}; print(min(v, key=v.get))")
run 1 $best
$PY t3b2_analyze.py $best > results/t3/t3b2_verdict.txt 2>&1
echo DONE > results/t3/T3B2_DONE.flag
