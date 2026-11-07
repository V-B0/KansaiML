#!/bin/bash
# E1 measurement (frozen in KANSAI_PROTOCOL.md 12.2): run on an otherwise idle GPU (queued after D1').
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
cd "$(dirname "$0")"; mkdir -p results/e1 logs
PY=$S/venv/bin/python
R=results/e1
for m in cpu gpu; do for r in 1 2 3; do
  [ -f $R/S_${m}_run$r.json ] || $PY -u e1_engines.py --config S --mode $m --steps 5 --out $R/S_${m}_run$r.json > logs/e1_${m}_$r.log 2>&1 || exit 1
done; done
G=$($PY e1_analyze.py split)
for r in 1 2 3; do
  [ -f $R/S_both_run$r.json ] || $PY -u e1_engines.py --config S --mode both --gpu-windows $G --steps 5 --out $R/S_both_run$r.json > logs/e1_both_$r.log 2>&1 || exit 1
done
[ -f $R/check_S.json ] || $PY -u e1_engines.py --config S --check --gpu-windows $G --out $R/check_S.json > logs/e1_check.log 2>&1 || exit 1
$PY e1_analyze.py verdict > $R/e1_verdict.txt 2>&1
sysctl vm.swapusage >> $R/e1_verdict.txt
echo DONE > $R/E1_DONE.flag
