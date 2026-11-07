#!/bin/bash
# C7 driver (protocol frozen in KANSAI_PROTOCOL.md section 9.4): sequential and resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103
W=$S/c7
cd "$(dirname "$0")"; mkdir -p results/c7 logs "$W"
PY=$S/venv/bin/python
run() { caffeinate -i $PY -u "$@"; }

[ -f $W/dedup_report.json ] || run c7_prepare.py dedup --data $D --work $W > logs/c7_dedup.log 2>&1
[ -f $W/halves.json ]      || run c7_prepare.py halves --data $D --work $W > logs/c7_halves.log 2>&1
for i in 0 1; do
  [ -f $W/ref$i.pt ] || run gate1a_train.py --data $W/half$i --out results/c7/ref$i.json --size S --seed $((100 + i)) --tokens 3e7 --save $W/ref$i.pt > logs/c7_ref$i.log 2>&1
done
[ -f $W/scores.npy ]       || run c7_prepare.py score --data $D --work $W > logs/c7_score.log 2>&1
[ -f $W/arms_stats.json ]  || run c7_prepare.py arms --data $D --work $W > logs/c7_arms.log 2>&1
cp $W/dedup_report.json $W/arms_stats.json results/c7/ 2>/dev/null

job() {  # name datadir seed tokens
  [ -f results/c7/$1.json ] && return
  run gate1a_train.py --data $2 --out results/c7/$1.json --size S --seed $3 --tokens $4 > logs/c7_$1.log 2>&1
}
for seed in 0 1 2; do
  job E_seed$seed $W/arms/E $seed 3e7
  job R_seed$seed $W/arms/R$seed $seed 3e7
  job M_seed$seed $W/arms/M $seed 3e7
done
job cal_15M $D 0 1.5e7
job cal_60M $D 0 6e7
echo DONE > results/c7/ALL_DONE.flag
