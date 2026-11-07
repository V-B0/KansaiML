#!/bin/bash
# HZ4 driver (protocol frozen in KANSAI_PROTOCOL.md): prepare -> build + evaluate -> analyze. Resumable.
S=$HOME/KansaiData   # persistent since 2026-10-22: the old /private/tmp scratchpad was cleared by a restart
D=$S/wikitext103; W=$S/p3; W4=$S/hz4
cd "$(dirname "$0")"; mkdir -p results/hz4 logs $W4
PY=$S/venv/bin/python
[ -f $W4/prepare.json ] || caffeinate -i $PY -u hz4_prepare.py --raw $S/wikipedia_raw --data $D --out $W4 > logs/hz4_prepare.log 2>&1
cp $W4/prepare.json results/hz4/prepare.json 2>/dev/null
caffeinate -i $PY -u hz4_build_eval.py --data $D --work $W --w4 $W4 > logs/hz4_build.log 2>&1
$PY hz4_analyze.py > results/hz4/analysis.txt 2>&1
echo DONE > results/hz4/HZ4_DONE.flag
