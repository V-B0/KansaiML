#!/bin/bash
# R2g (KANSAI_PROTOCOL.md 12.2, frozen): waits for L1 to finish, then the reference, Kansai, the float64 model and the verdict.
set -e
cd "$(dirname "$0")"
PY=~/KansaiData/venv/bin/python
F=/Volumes/PortableSSD/KansaiData/models/glm-4.7-flash/GLM-4.7-Flash-UD-Q2_K_XL.gguf
OUT=results/r2g; LOGITS=~/KansaiData/r2g
mkdir -p $OUT $LOGITS
while pgrep -f l1_run.py > /dev/null; do sleep 30; done
sysctl vm.swapusage
$PY r2c_run.py reference --gguf $F --out $OUT/reference.json
sysctl vm.swapusage
$PY r2c_run.py kansai --gguf $F --ref $OUT/reference.json --logits $LOGITS --out $OUT/kansai.json
sysctl vm.swapusage
$PY r2c_exact.py --gguf $F --ref $OUT/reference.json --kansai $OUT/kansai.json --logits $LOGITS --out $OUT/r2g.json --greedy-reported
sysctl vm.swapusage
