#!/bin/bash
# R2c (KANSAI_PROTOCOL.md 12.2, frozen): the reference, then Kansai, then the float64 model and the verdict.
set -e
cd "$(dirname "$0")"
PY=~/KansaiData/venv/bin/python
F=~/KansaiData/models/deepseek-v2-lite-chat/DeepSeek-V2-Lite-Chat.Q6_K.gguf
OUT=results/r2c; LOGITS=~/KansaiData/r2c
mkdir -p $OUT $LOGITS
sysctl vm.swapusage
$PY r2c_run.py reference --gguf $F --out $OUT/reference.json
sysctl vm.swapusage
$PY r2c_run.py kansai --gguf $F --ref $OUT/reference.json --logits $LOGITS --out $OUT/kansai.json
sysctl vm.swapusage
$PY r2c_exact.py --gguf $F --ref $OUT/reference.json --kansai $OUT/kansai.json --logits $LOGITS --out $OUT/r2c.json
sysctl vm.swapusage
