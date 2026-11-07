#!/bin/bash
# Gate 1(a) driver: sequential, resumable (skips finished runs). Order: all of S, then seed 0 of M and L, then M seeds 1-2.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
cd "$(dirname "$0")"; mkdir -p results/gate1a logs
PY=$S/venv/bin/python
job() {  # size sparsity seed tokens extra...
  size=$1; sp=$2; seed=$3; tok=$4; shift 4
  mode=masked; for a in "$@"; do [ "$a" = "--ste" ] && mode=ste; done
  name=${size}_${mode}_s$(python3 -c "print(int(round($sp*100)))")_seed${seed}
  [ -f results/gate1a/$name.json ] && return
  caffeinate -i $PY -u gate1a_train.py --data $S/wikitext103 --out results/gate1a/$name.json --size $size --sparsity $sp --seed $seed --tokens $tok "$@" > logs/$name.log 2>&1
}
for seed in 0 1 2; do for sp in 0.0 0.9 0.99; do job S $sp $seed 3e7; done; done
job S 0.5 0 3e7
for sp in 0.0 0.9 0.99 0.5; do job M $sp 0 4.5e7; done
job M 0.9 0 4.5e7 --ste
for sp in 0.0 0.9 0.99; do job L $sp 0 4.5e7 --micro 16; done
for seed in 1 2; do for sp in 0.0 0.9 0.99; do job M $sp $seed 4.5e7; done; done
$S/restore_services.sh > logs/restore_services.log 2>&1   # brings back the other large process (a local script, not in the repo)
echo DONE > results/gate1a/ALL_DONE.flag
