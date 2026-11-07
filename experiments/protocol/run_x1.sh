#!/bin/zsh
# X1 (frozen in KANSAI_PROTOCOL.md 12.2). Waits for the runs before it. Resumable: a finished run is not repeated.
cd "$(dirname "$0")"; mkdir -p results/x1 logs
P=$HOME/KansaiData/venv/bin/python; D=$HOME/KansaiData/wikitext103; R=results/x1
while pgrep -f "l1_run.py|run_r2g.sh|r2c_run.py|r2c_exact.py|run_f1_paused|run_f1.sh|f1_bench.py" > /dev/null; do sleep 30; done
run() { [ -f $R/$1_lr$2_seed$3$5.json ] || $P -u x1_train.py --data $D --arm $1 --lr $2 --tokens $4 --seed $3 --out $R/$1_lr$2_seed$3$5.json; }
for arm in dense moe16 moe64 shared16; do for lr in 0.004 0.008; do run $arm $lr 0 30e6 ""; done; done
for arm in dense moe16 moe64 shared16; do lr=$($P x1_analyze.py --pick $arm); for s in 1 2 3; do run $arm $lr $s 30e6 ""; done; done
for arm in dense moe64; do lr=$($P x1_analyze.py --pick $arm); for s in 0 1; do run $arm $lr $s 120e6 "_120M"; done; done
$P x1_analyze.py
