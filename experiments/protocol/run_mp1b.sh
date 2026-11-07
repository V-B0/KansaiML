#!/bin/bash
# MP1b's measured runs (KANSAI_PROTOCOL.md): 3 seeds x 3 arms, 200 steps, validation before and after, the arms' order
# rotated per seed; a run whose swap grew by more than 1 GB is void and rerun once. Then MP1a's addendum: MLX's arm with
# Adam's bias correction, 3 seeds, 300 steps (reported, after MP1a's verdict).
cd "$(dirname "$0")"
OUT=results/mp1b
mkdir -p $OUT results/mp1a_mlxbc
K="env KANSAI_CACHE_MB=0 /usr/bin/python3 mp1_qwen.py --framework kansai"
M="$HOME/KansaiData/venv_mlx/bin/python mp1_qwen.py --framework mlx"
T="$HOME/KansaiData/venv/bin/python mp1_qwen.py --framework torch"
run() {   # dir, name, command...
    local dir=$1 name=$2; shift 2
    for attempt in 1 2; do
        "$@" --out $dir/$name.json > $dir/$name.log 2>&1
        python3 - "$dir/$name.json" <<'PY' && break
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r["swap_mb_after"] - r["swap_mb_before"] <= 1024 else 1)
PY
        echo "$name: swap grew by more than 1 GB (attempt $attempt)" >> $dir/void.log
        mv $dir/$name.json $dir/$name.void$attempt.json 2>/dev/null
    done
    echo "$(date '+%H:%M:%S') done $name" >> $dir/progress.log
}
for seed in 1 2 3; do
    case $seed in
        1) order="kansai mlx torch" ;;
        2) order="mlx torch kansai" ;;
        3) order="torch kansai mlx" ;;
    esac
    for fw in $order; do
        case $fw in
            kansai) run $OUT kansai_s$seed $K --seed $seed --steps 200 ;;
            mlx) run $OUT mlx_s$seed $M --seed $seed --steps 200 ;;
            torch) run $OUT torch_s$seed $T --seed $seed --steps 200 ;;
        esac
    done
done
echo DONE >> $OUT/progress.log
for seed in 1 2 3; do
    run results/mp1a_mlxbc mlx_bf16_compiled_bc_s$seed $HOME/KansaiData/venv_mlx/bin/python mp1_gpt2.py --framework mlx --precision bf16 \
        --seed $seed --steps 300 --eval --mlx-compile --mlx-bias-correction
done
echo DONE >> results/mp1a_mlxbc/progress.log
