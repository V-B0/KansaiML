#!/bin/zsh
# F1 and F2 (frozen in KANSAI_PROTOCOL.md 12.2). The speed runs need an idle machine; the caller pauses the other large process.
# speed: run the timed arms. quality: F2's training runs, if the speed bar passed, then the verdict. Resumable.
cd "$(dirname "$0")"; mkdir -p results/f1 logs
K=$HOME/KansaiData/venv/bin/python; M=$HOME/KansaiData/venv_mlx/bin/python; R=results/f1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
if [ "$1" = speed ]; then
  w=$(vm_stat | awk '/Pages wired down/{gsub(/\./,"",$4); print int($4*16384/1e9)}')
  if [ "$w" -gt 6 ] || pgrep -f "l1_run.py|r2c_run.py|r2c_exact.py|d[0-9]_train.py" > /dev/null; then echo "not idle: wired $w GB, or another run is going"; exit 1; fi
  for r in 1 2 3; do for c in S M; do
    [ -f $R/kansai_float32_gpu_${c}_run$r.json ] || $K -u t0_train_bench.py --config $c --steps 5 --kansai-gpu --out $R/kansai_float32_gpu_${c}_run$r.json
    for d in float32 float16; do
      [ -f $R/mlx_${d}_gpu_${c}_run$r.json ] || $M -u f1_bench.py --fw mlx --config $c --dtype $d --out $R/mlx_${d}_gpu_${c}_run$r.json
      [ -f $R/torch_${d}_gpu_${c}_run$r.json ] || $K -u f1_bench.py --fw torch --config $c --dtype $d --out $R/torch_${d}_gpu_${c}_run$r.json
    done
  done; done
  for r in 1 2 3; do for c in S M; do
    [ -f $R/kansai_float32_cpu_${c}_run$r.json ] || $K -u t0_train_bench.py --config $c --steps 5 --out $R/kansai_float32_cpu_${c}_run$r.json
    [ -f $R/mlx_float32_cpu_${c}_run$r.json ] || $M -u f1_bench.py --fw mlx --config $c --device cpu --out $R/mlx_float32_cpu_${c}_run$r.json
    [ -f $R/torch_float32_cpu_${c}_run$r.json ] || $K -u f1_bench.py --fw torch --config $c --device cpu --out $R/torch_float32_cpu_${c}_run$r.json
  done; done
  [ -f results/s1/s1.json ] || $K -u s1_bench.py --out results/s1/s1.json
elif [ "$1" = quality ]; then
  best=$($K f1_analyze.py --pick)
  if [ -n "$best" ]; then
    [ "$best" = mlx ] && P=$M || P=$K
    for c in S M; do for s in 1 2; do for d in float32 float16; do
      [ -f $R/train_${best}_${d}_${c}_seed$s.json ] || $P -u f1_bench.py --fw $best --config $c --dtype $d --train 3000 --seed $s --data $HOME/KansaiData/p3 --out $R/train_${best}_${d}_${c}_seed$s.json
    done; done; done
  fi
  $K f1_analyze.py
fi
