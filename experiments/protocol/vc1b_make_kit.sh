#!/bin/zsh
# VC1 bar B kit (KANSAI_PROTOCOL.md, VC1, clarified 2026-11-05): the frozen packages, the scripts that run them and the
# token file, in one archive a second Mac (here GitHub's macos-15 runner) unpacks and runs. Built once; its SHA-256 is
# recorded in vc1b_kit.sha256, and the workflow refuses a kit with another hash.
set -e
cd "$(dirname "$0")"
T=$(mktemp -d); K=$T/vc1b_kit
mkdir -p $K/scripts
cp -R $HOME/KansaiData/vc_fixed2 $K/vc_fixed2
cp -R $HOME/KansaiData/vc1_portable $K/vc1_portable
find $K -name __pycache__ -prune -exec rm -rf {} +
cp vc1_fingerprint.py x1_train.py dl1_train.py vc1b_run.py $K/scripts/
cp results/vc/vc1_tokens.u16 $K/
(cd $K && find . -type f ! -name MANIFEST.sha256 | LC_ALL=C sort | xargs shasum -a 256 > MANIFEST.sha256)
COPYFILE_DISABLE=1 tar --no-xattrs -czf vc1b_kit.tar.gz -C $T vc1b_kit
shasum -a 256 vc1b_kit.tar.gz > vc1b_kit.sha256
rm -rf $T
cat vc1b_kit.sha256
