#!/bin/bash
# C1 then D1' (protocol frozen in KANSAI_PROTOCOL.md 12.2). Resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3
cd "$(dirname "$0")"; mkdir -p results/c1 results/d1b logs
PY=$S/venv/bin/python
# cap PyTorch's GPU memory (this machine also holds an ~10 GB model in GPU memory); changes no result
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
# C1: tuned cores for seeds 0, 2, 3 (seed 1 is D1's), D1's baseline recipe, then the knowledge-file evaluation
for s in 0 2 3; do
  [ -f results/c1/base_seed$s.pt ] || caffeinate -i $PY -u d1_train.py --work $W --mode baseline --seed $s --budget 1.0 --out results/c1/base_seed$s.json > logs/c1_base$s.log 2>&1 || exit 1
done
[ -f results/c1/c1.json ] || caffeinate -i $PY -u c1_eval.py --work $W --data $D > results/c1/c1_verdict.txt 2>&1 || exit 1
echo DONE > results/c1/C1_DONE.flag
# D1': full-distribution students, 2/3 of the steps, seeds 0-3, plus a full-length one for seed 0
for s in 0 1 2 3; do
  [ -f results/d1b/student_seed${s}_b0.6667.json ] || caffeinate -i $PY -u d1b_full_distill.py --work $W --seed $s --budget 0.6667 --out results/d1b/student_seed${s}_b0.6667.json > logs/d1b_student$s.log 2>&1 || exit 1
done
[ -f results/d1b/student_seed0_b1.0.json ] || caffeinate -i $PY -u d1b_full_distill.py --work $W --seed 0 --budget 1.0 --out results/d1b/student_seed0_b1.0.json > logs/d1b_student0_full.log 2>&1 || exit 1
$PY d1b_analyze.py > results/d1b/d1b_verdict.txt 2>&1
echo DONE > results/d1b/D1B_DONE.flag
