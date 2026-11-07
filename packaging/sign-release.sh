#!/bin/bash
# Sign a release's checksum files with your offline key and upload the signatures. The KansaiML installer refuses a
# release whose checksum isn't signed by the key built into it, so whoever controls the GitHub release alone can't ship
# a different app. Run it right after the release workflow you started finishes, and only for that release.
#
#   packaging/sign-release.sh vX.Y.Z PATH_TO_PRIVATE_KEY
#
# Make the key once with: swift installer/tools/sign.swift keygen ~/kansai-signing.key   (keep it off the repository and
# backed up; the public key it prints goes into the repository variable KANSAI_SIGNING_PUBKEY for installer builds).
set -euo pipefail
TAG="$1"; KEY="$2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${KANSAI_REPO:-V-B0/KansaiML}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
gh release download "$TAG" --repo "$REPO" --dir "$TMP" --pattern '*'
cd "$TMP"
for sum in *.sha256; do
  shasum -a 256 -c "$sum" > /dev/null || { echo "$sum doesn't match its file: not signing this release"; exit 1; }
  swift "$ROOT/installer/tools/sign.swift" sign "$KEY" "$sum"
done
gh release upload "$TAG" --repo "$REPO" --clobber ./*.sha256.sig
echo "signed and uploaded: $(ls ./*.sha256.sig | tr '\n' ' ')"
