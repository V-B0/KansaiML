#!/bin/zsh
# Track VC (frozen in KANSAI_PROTOCOL.md): VC4's clusters, then VC4's seeds 1-3 on the GPU while VC1's portable runs use
# the CPU (neither is timed against a bar), then VC2's timing on its own. Resumable: finished runs are kept.
cd "$(dirname "$0")"; mkdir -p results/vc logs
P=$HOME/KansaiData/venv/bin/python; D=$HOME/KansaiData/wikitext103; R=results/vc; PKG=$HOME/KansaiData/vc1_portable
FIXED=$HOME/KansaiData/vc_fixed  # the fixed-order build, frozen 2026-11-03 (VC1 and VC2 amendments)
echo "vc start $(date '+%F %T'), swap: $(sysctl -n vm.swapusage)"
[ -f $R/vc4_clusters.npz ] || $P -u vc4_modules.py --data $D --clusters $R/vc4_clusters.npz > logs/vc4_clusters.log 2>&1 || { echo "VC4 clusters FAILED"; exit 1; }
(
  for s in 1 2 3; do
    [ -f $R/vc4_seed$s.json ] || caffeinate -i $P -u vc4_modules.py --data $D --clusters $R/vc4_clusters.npz --seed $s \
      --out $R/vc4_seed$s.json > logs/vc4_seed$s.log 2>&1 || { echo "VC4 seed $s FAILED"; exit 1; }
  done
  $P vc4_analyze.py $R > $R/vc4_verdict.txt
  echo "vc4 end $(date '+%F %T')"
) &
caffeinate -i $P -u vc1_fingerprint.py --all --pkg $PKG --fixed-pkg $FIXED --modes cpu,gpu,portable,fixed,fixed-neon --tokens $R/vc1_tokens.u16 --dir $R/vc1 > logs/vc1.log 2>&1 || echo "VC1 FAILED"
echo "vc1 end $(date '+%F %T')"
wait
[ -f $R/vc2.json ] || caffeinate -i $P -u vc2_bench.py --all --pkg $PKG --fixed-pkg $FIXED --tokens $R/vc1_tokens.u16 --out $R/vc2.json > logs/vc2.log 2>&1 || echo "VC2 FAILED"
echo "vc end $(date '+%F %T'), swap: $(sysctl -n vm.swapusage)"
