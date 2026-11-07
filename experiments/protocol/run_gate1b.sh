#!/bin/bash
# Gate 1(b) on three real models, one after another (keeps memory use small next to other always-on services).
cd "$(dirname "$0")"
python3 -u gate1b_training_free_sparsity.py --model-path /private/tmp/claude-501/-Users-valentino-Desktop-Kansai/60c7cc55-bcea-4ebf-a7f0-5d750c0e621d/scratchpad/models/tinyllama --label tinyllama --windows 6 > results/gate1b_tinyllama.log 2>&1
python3 -u gate1b_training_free_sparsity.py --model-path /private/tmp/claude-501/-Users-valentino-Desktop-Kansai/60c7cc55-bcea-4ebf-a7f0-5d750c0e621d/scratchpad/models/qwen15 --label qwen2.5-1.5b --windows 6 > results/gate1b_qwen15.log 2>&1
python3 -u gate1b_training_free_sparsity.py --model-path ollama:qwen2.5-coder:7b --label qwen2.5-coder-7b-q4km --windows 3 > results/gate1b_qwen7b.log 2>&1
echo ALL_DONE > results/gate1b_done.flag
