#!/bin/bash
# Fills packaging/homebrew/kansaiml.rb.in for a published release (it downloads the release's source tarball and
# nanobind's wheel to hash them) and writes Formula/kansaiml.rb into the given tap folder.
#
#   packaging/homebrew/make-formula.sh VERSION TAP_DIR      e.g. 1.0.0 ../homebrew-kansaiml
set -euo pipefail
VERSION="$1"; TAP="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
curl -fsSL -o "$TMP/src.tar.gz" "https://github.com/V-B0/KansaiML/archive/refs/tags/v$VERSION.tar.gz"
SHA="$(shasum -a 256 "$TMP/src.tar.gz" | cut -d' ' -f1)"
python3 -m pip download --quiet --no-deps --only-binary :all: -d "$TMP/nb" nanobind
WHEEL="$(ls "$TMP"/nb/nanobind-*.whl)"
NB_URL="$(python3 -m pip download --no-deps --only-binary :all: -d "$TMP/nb2" nanobind -v 2>&1 | grep -oE 'https://files.pythonhosted.org/[^ ]+\.whl' | head -1)"
[ -n "$NB_URL" ] || { echo "couldn't find nanobind's wheel URL"; exit 1; }
NB_SHA="$(shasum -a 256 "$WHEEL" | cut -d' ' -f1)"
mkdir -p "$TAP/Formula"
sed -e "s|@VERSION@|$VERSION|g" -e "s|@SHA256@|$SHA|g" -e "s|@NANOBIND_URL@|$NB_URL|g" -e "s|@NANOBIND_SHA256@|$NB_SHA|g" \
  "$HERE/kansaiml.rb.in" > "$TAP/Formula/kansaiml.rb"
echo "wrote $TAP/Formula/kansaiml.rb; check it with: brew install --build-from-source $TAP/Formula/kansaiml.rb && brew test kansaiml"
