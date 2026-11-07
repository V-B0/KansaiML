#!/bin/sh
# R2e (KANSAI_PROTOCOL.md, frozen): the expert cache and the sustained-speed cost model. Wants the machine free of other large processes.
cd "$(dirname "$0")"
mkdir -p logs results/r2e
exec ~/KansaiData/venv/bin/python r2e_run.py --dir ~/KansaiData/r2d/k2 --lite ~/KansaiData/models/deepseek-v2-lite-chat/DeepSeek-V2-Lite-Chat.Q6_K.gguf --ids ~/KansaiData/r2d/ids_v2lite.json --out results/r2e/r2e.json
