#!/bin/bash
# R2a driver (frozen in KANSAI_PROTOCOL.md 12.2): the reference first, then Kansai in its own process. Resumable.
S=$HOME/KansaiData
F=$S/models/qwen3-30b-a3b/Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf
cd "$(dirname "$0")"; mkdir -p results/r2a logs
PY=$S/venv/bin/python; R=results/r2a
[ -f $R/reference.json ] || caffeinate -i $PY -u r2a_run.py reference --gguf $F --out $R/reference.json > logs/r2a_reference.log 2>&1 || { echo FAILED reference; tail -3 logs/r2a_reference.log; exit 1; }
caffeinate -i $PY -u r2a_run.py kansai --gguf $F --ref $R/reference.json --out $R/r2a.json 2>&1 | tee logs/r2a_kansai.log > $R/r2a_verdict.txt
sysctl vm.swapusage >> $R/r2a_verdict.txt
echo DONE > $R/R2A_DONE.flag
