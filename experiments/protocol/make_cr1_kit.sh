#!/bin/bash
# CR1's kit (KANSAI_PROTOCOL.md): VC1 bar B's frozen package and VC1's model scripts, taken unchanged from vc1b_kit.tar.gz,
# with cr1_crowd.py and the round prepared on this machine; then the M4 Pro's reference round, every role in its own
# process, each recomputing the start. Writes cr1_kit.tar.gz, cr1_kit.sha256 and results/cr1/{reference.json, reference_log.txt}.
set -euo pipefail
cd "$(dirname "$0")"
B=$(mktemp -d)
tar -xzf vc1b_kit.tar.gz -C "$B"
K="$B/cr1_kit"
mkdir -p "$K/pkg" "$K/scripts" "$K/round" results/cr1
cp -R "$B/vc1b_kit/vc_fixed2/kansai" "$K/pkg/kansai"
cp "$B/vc1b_kit/scripts/x1_train.py" "$B/vc1b_kit/scripts/dl1_train.py" "$K/scripts/"
cp cr1_crowd.py "$K/"
find "$K" -name __pycache__ -prune -exec rm -rf {} +
PY="env -u KANSAI_FIXED_ORDER KANSAI_THREADS=12 /usr/bin/python3 -u"
$PY "$K/cr1_crowd.py" prepare --kit "$K/round" --tokens "$B/vc1b_kit/vc1_tokens.u16"
find "$K" -name __pycache__ -prune -exec rm -rf {} +
rm "$K/round/start.npz"   # shipped as its hash: every machine recomputes the start and must match it
(cd "$K" && find . -type f ! -name MANIFEST.sha256 | LC_ALL=C sort | xargs shasum -a 256 > MANIFEST.sha256)
tar -czf cr1_kit.tar.gz -C "$B" cr1_kit
shasum -a 256 cr1_kit.tar.gz > cr1_kit.sha256
# the reference round runs from a fresh copy of the archive, as a runner would
R=$(mktemp -d)
tar -xzf cr1_kit.tar.gz -C "$R"
(cd "$R/cr1_kit" && shasum -a 256 -c MANIFEST.sha256 --quiet)
$PY "$R/cr1_kit/cr1_crowd.py" reference --kit "$R/cr1_kit/round" --tmp "$R/roles" --out results/cr1/reference.json \
    2>&1 | tee results/cr1/reference_log.txt
cp "$R/roles/challenge.json" results/cr1/reference_challenge.json
for w in 0 1 2 3; do cp "$R/roles/claim_w$w/claim.json" results/cr1/reference_claim_w$w.json; done
# L2: the workers and their reveals on the NEON kernel (an M1's), the coordinator on SME
$PY "$R/cr1_kit/cr1_crowd.py" reference --kit "$R/cr1_kit/round" --tmp "$R/roles_neon" --out results/cr1/l2_neon_workers.json \
    --neon-workers 2>&1 | tee results/cr1/l2_log.txt
for w in 0 1 2 3; do cp "$R/roles_neon/claim_w$w/claim.json" results/cr1/l2_claim_w$w.json; done
python3 - <<'CHK' | tee results/cr1/local_verdict.json
import json
a, b = json.load(open("results/cr1/reference.json")), json.load(open("results/cr1/l2_neon_workers.json"))
v = dict(L1=a["accepted"] == [0, 1, 2], L2=b["accepted"] == [0, 1, 2] and b.get("outcome_hash") == a.get("outcome_hash"),
         outcome=a.get("outcome_hash"), l2_outcome=b.get("outcome_hash"), sme_in_workers=[w["machine"]["sme"] for w in b["workers"]],
         lazy_problems=len(a["workers"][3]["problems"]))
print(json.dumps(v, indent=1))
CHK
echo "kit: $(cat cr1_kit.sha256)"
