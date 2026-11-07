#!/bin/bash
# T3b driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): two residual cores, then the HZ1b-recipe evaluation. Resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/t3 logs
PY=$S/venv/bin/python
for s in 0 1; do
  [ -f $W/res$s.pt ] || caffeinate -i $PY -u t3b_residual.py --work $W --data $D --seed $s --save $W/res$s.pt --out results/t3/res_seed$s.json > logs/t3b_res$s.log 2>&1 || exit 1
done
caffeinate -i $PY -u t3b_eval.py --work $W --data $D > results/t3/t3b_eval.txt 2>&1
echo DONE > results/t3/T3B_DONE.flag
