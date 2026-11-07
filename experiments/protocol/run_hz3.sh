#!/bin/bash
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3; cd "$(dirname "$0")"; PY=$S/venv/bin/python
for m in 50 20; do for f in 0.1 0.3 1.0; do
  o=results/hz/hz3_external_m${m}_f$f.json
  [ -f $o ] || $PY -u hz3_build.py --work $W --data $D --frac $f --m $m --builder external --out $o >> logs/hz3.log 2>&1
done; done
[ -f results/hz/hz3_ram_m50_f1.0.json ] || $PY -u hz3_build.py --work $W --data $D --frac 1.0 --m 50 --builder ram --out results/hz/hz3_ram_m50_f1.0.json >> logs/hz3.log 2>&1
$PY -u hz3_eval.py --work $W >> logs/hz3.log 2>&1
echo DONE > results/hz/HZ3_DONE.flag
