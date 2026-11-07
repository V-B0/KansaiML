#!/bin/bash
# HZ2 driver (protocol HZ, frozen): wait for the primary knowledge file, expand it, then 9 trainings.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/hz logs
PY=$S/venv/bin/python
run() { caffeinate -i $PY -u "$@"; }
until [ -f results/hz/hz1_primary.json ]; do sleep 30; done
[ -f $W/synth_B.npy ] || run hz2_generate.py --data $D --work $W > logs/hz2_generate.log 2>&1
for seed in 0 1 2; do for arm in A2 AB AS; do
  [ -f results/hz/hz2_${arm}_$seed.json ] || run hz2_train.py --work $W --arm $arm --seed $seed --out results/hz/hz2_${arm}_$seed.json > logs/hz2_${arm}_$seed.log 2>&1
done; done
echo DONE > results/hz/HZ2_DONE.flag
