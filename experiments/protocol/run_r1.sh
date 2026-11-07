#!/bin/bash
# R1 driver (protocol frozen in KANSAI_PROTOCOL.md, Round 2): features -> 9 trainings -> scoring -> mixing with the count memory.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/r1 logs
PY=$S/venv/bin/python
run() { caffeinate -i $PY -u "$@"; }
[ -f $W/A_feat_P.npy ] || run r1_features.py --work $W > logs/r1_features.log 2>&1
TAGS=""
for seed in 0 1 2; do for arm in all resid excess; do
  [ -f results/r1/${arm}_$seed.json ] || run r1_train.py --work $W --arm $arm --seed $seed --out results/r1/${arm}_$seed.json > logs/r1_${arm}_$seed.log 2>&1
  [ -f $W/logp_r1${arm}_${seed}_valid.npy ] || run p3_score_core.py --work $W --weights $W/r1_${arm}_$seed.pt --tag r1${arm}_$seed > logs/r1_score_${arm}_$seed.log 2>&1
  TAGS="$TAGS r1${arm}_$seed"
done; done
[ -f results/r1/mixed.json ] || run p3_memory_eval.py --work $W --tags $TAGS --out results/r1/mixed.json --profile big --audit 0 > logs/r1_mixed.log 2>&1
echo DONE > results/r1/ALL_DONE.flag
