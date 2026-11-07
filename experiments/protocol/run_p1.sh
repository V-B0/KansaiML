#!/bin/zsh
# P1 (frozen in KANSAI_PROTOCOL.md 12.2). Waits for X1. Resumable.
cd "$(dirname "$0")"; mkdir -p results/p1 logs
P=$HOME/KansaiData/venv/bin/python; D=$HOME/KansaiData/wikitext103; R=results/p1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
while pgrep -f "run_x1.sh|x1_train.py" > /dev/null; do sleep 30; done
for s in 0 1; do for arm in "0 0" "8 0" "8 8" "4 4"; do
  set -- ${=arm}
  [ -f $R/f$1_b$2_seed$s.json ] || $P -u p1_train.py --data $D --forward $1 --backward $2 --seed $s --out $R/f$1_b$2_seed$s.json
done; done
$P - <<'PY'
import json, statistics as st
L = lambda f, b: [json.load(open(f"results/p1/f{f}_b{b}_seed{s}.json"))["val"] for s in (0, 1)]
base, arms = st.mean(L(0, 0)), {"f8": L(8, 0), "fb8": L(8, 8), "fb4": L(4, 4)}
off = {k: (st.mean(v) - base) / base for k, v in arms.items()}
out = dict(verdict="PASS" if off["fb8"] <= 0.01 else "FAIL", base=base, off=off, val=arms, base_runs=L(0, 0))
json.dump(out, open("results/p1/p1.json", "w"), indent=1); print(json.dumps(out, indent=1))
PY
