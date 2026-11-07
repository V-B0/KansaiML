#!/bin/bash
# P3-lite driver (protocol frozen in KANSAI_PROTOCOL.md section 7): sequential and resumable.
# GPU steps: the cores (3 on A only, 1 reference on A+B) and their scoring. CPU steps: the count memory.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103
W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/p3 logs "$W"
PY=$S/venv/bin/python
run() { caffeinate -i $PY -u "$@"; }

[ -f $W/splits.json ] || run p3_prepare.py --data $D --work $W > logs/p3_prepare.log 2>&1
for s in 0 1 2; do
  [ -f $W/core$s.pt ] || run gate1a_train.py --data $W/dirA --out results/p3/core_seed$s.json --size S --seed $s --tokens 3e7 --save $W/core$s.pt > logs/p3_core$s.log 2>&1
  [ -f $W/logp_core${s}_valid.npy ] || run p3_score_core.py --work $W --weights $W/core$s.pt --tag core$s > logs/p3_score$s.log 2>&1
done
TAGS="core0 core1 core2"
ev() {  # name extra-args...
  name=$1; shift
  [ -f results/p3/$name.json ] || run p3_memory_eval.py --work $W --tags $TAGS --out results/p3/$name.json "$@" > logs/p3_$name.log 2>&1
}
ev real_big --leak --profile big
ev shuffled_big --shuffle --profile big
ev real_20 --pair-bits 20 --total-bits 18
ev real_23 --pair-bits 23 --total-bits 21
for f in 0.03 0.1 0.3 0.6; do ev real_big_frac$f --frac $f --profile big; done
# reference: the core trained by gradient on A + B (seed 0 only)
[ -f $W/coreAB0.pt ] || run gate1a_train.py --data $W/dirAB --out results/p3/coreAB_seed0.json --size S --seed 0 --tokens 1.34e8 --save $W/coreAB0.pt > logs/p3_coreAB.log 2>&1
echo DONE > results/p3/ALL_DONE.flag
