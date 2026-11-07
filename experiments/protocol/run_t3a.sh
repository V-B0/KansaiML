#!/bin/bash
# T3a driver (protocol frozen in KANSAI_PROTOCOL.md 12.2): seed-0 learning-rate sweeps, then seed 1 at each optimizer's
# best rate, size S first, then M. Resumable: finished runs are skipped.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103
cd "$(dirname "$0")"; mkdir -p results/t3 logs
PY=$S/venv/bin/python
TOK_S=3e7; TOK_M=4.5e7
adamw() {  # size lr seed
  out=results/t3/adamw_$1_lr$2_seed$3.json; [ -f $out ] && return
  tok=$TOK_S; [ $1 = M ] && tok=$TOK_M
  caffeinate -i $PY -u gate1a_train.py --data $D --out $out --size $1 --seed $3 --tokens $tok --lr $2 > logs/t3a_adamw_$1_lr$2_seed$3.log 2>&1
}
muon() {  # size lr seed
  out=results/t3/muon_$1_lr$2_seed$3.json; [ -f $out ] && return
  caffeinate -i $PY -u t3a_muon.py --data $D --out $out --size $1 --seed $3 --lr $2 --budget 0.8 > logs/t3a_muon_$1_lr$2_seed$3.log 2>&1
}
# the dense Gate 1(a) runs at the default rates are the same code and settings: reuse them as sweep points
for s in 0 1; do [ -f results/gate1a/S_masked_s0_seed$s.json ] && [ ! -f results/t3/adamw_S_lr0.003_seed$s.json ] && cp results/gate1a/S_masked_s0_seed$s.json results/t3/adamw_S_lr0.003_seed$s.json; done
[ -f results/gate1a/M_masked_s0_seed0.json ] && [ ! -f results/t3/adamw_M_lr0.002_seed0.json ] && cp results/gate1a/M_masked_s0_seed0.json results/t3/adamw_M_lr0.002_seed0.json
for size in S M; do
  if [ $size = S ]; then LRS="0.0015 0.003 0.006 0.012"; else LRS="0.001 0.002 0.004 0.008"; fi
  for lr in $LRS; do adamw $size $lr 0; done
  for lr in 0.01 0.02 0.04; do muon $size $lr 0; done
  adamw $size $($PY t3a_analyze.py best $size adamw) 1
  muon $size $($PY t3a_analyze.py best $size muon) 1
done
$PY t3a_analyze.py verdict > results/t3/t3a_verdict.txt 2>&1
echo DONE > results/t3/T3A_DONE.flag
