#!/bin/bash
# R2d (KANSAI_PROTOCOL.md 12.2, frozen): fill K2's layout, measure a token's cost, then log expert reuse on the two trained models.
set -e
cd "$(dirname "$0")"
PY=~/KansaiData/venv/bin/python
D=~/KansaiData/r2d
mkdir -p results/r2d $D/k2
sysctl vm.swapusage
$PY r2d_fill.py --sparse ~/KansaiData/r2b/sparse_instruct --dir $D/k2
$PY r2d_run.py --dir $D/k2 --out results/r2d/run.json
sysctl vm.swapusage
head -c 12000 ~/KansaiData/wikitext103/wikitext-103-raw/wiki.test.raw > $D/wiki.txt
LITE=~/KansaiData/models/deepseek-v2-lite-chat/DeepSeek-V2-Lite-Chat.Q6_K.gguf
QWEN=~/KansaiData/models/qwen3-30b-a3b/Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf
$PY r2d_tok.py --gguf $LITE --wiki $D/wiki.txt --out $D/ids_v2lite.json
$PY r2d_tok.py --gguf $QWEN --wiki $D/wiki.txt --out $D/ids_qwen3.json
$PY r2d_reuse.py --gguf $LITE --name v2lite --ids $D/ids_v2lite.json --out results/r2d/reuse_v2lite.json
$PY r2d_reuse.py --gguf $QWEN --name qwen3 --ids $D/ids_qwen3.json --out results/r2d/reuse_qwen3.json
sysctl vm.swapusage
