#!/bin/bash
# MP1a's measured runs (KANSAI_PROTOCOL.md): 3 seeds x 3 judged arms, 300 steps and the validation loss, the arms'
# order rotated per seed; then the reported arms (MLX uncompiled; all three in float32), 30 steps, seed 1.
# One run per process. A run whose swap grew by more than 1 GB is void and rerun once (mp1a_analyze.py reads it).
cd "$(dirname "$0")"
OUT=results/mp1a
mkdir -p $OUT
K="env KANSAI_CACHE_MB=0 /usr/bin/python3 mp1_gpt2.py --framework kansai"
M="$HOME/KansaiData/venv_mlx/bin/python mp1_gpt2.py --framework mlx"
T="$HOME/KansaiData/venv/bin/python mp1_gpt2.py --framework torch"
run() {   # name, command...
    local name=$1; shift
    for attempt in 1 2; do
        "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
        python3 - "$OUT/$name.json" <<'PY' && break
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r["swap_mb_after"] - r["swap_mb_before"] <= 1024 else 1)
PY
        echo "$name: swap grew by more than 1 GB (attempt $attempt)" >> $OUT/void.log
        mv $OUT/$name.json $OUT/$name.void$attempt.json
    done
    echo "$(date '+%H:%M:%S') done $name" >> $OUT/progress.log
}
for seed in 1 2 3; do
    case $seed in
        1) order="kansai mlx torch" ;;
        2) order="mlx torch kansai" ;;
        3) order="torch kansai mlx" ;;
    esac
    for fw in $order; do
        case $fw in
            kansai) run kansai_bf16_s$seed $K --precision bf16 --seed $seed --steps 300 --eval ;;
            mlx) run mlx_bf16_compiled_s$seed $M --precision bf16 --seed $seed --steps 300 --eval --mlx-compile ;;
            torch) run torch_bf16_s$seed $T --precision bf16 --seed $seed --steps 300 --eval ;;
        esac
    done
done
run mlx_bf16_uncompiled_s1 $M --precision bf16 --seed 1 --steps 30
run kansai_fp32_s1 $K --precision fp32 --seed 1 --steps 30
run mlx_fp32_compiled_s1 $M --precision fp32 --seed 1 --steps 30 --mlx-compile
run torch_fp32_s1 $T --precision fp32 --seed 1 --steps 30
echo DONE >> $OUT/progress.log
