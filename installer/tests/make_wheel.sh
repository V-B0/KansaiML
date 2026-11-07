#!/bin/bash
# Builds a minimal, valid, pure-Python stand-in for the real wheel, named like it: kansaiml-<version>-cp39-cp39-macosx_11_0_arm64.whl.
# It installs a `kansai` console script that prints "kansai <version> (test wheel)". Made by hand with zip; nothing is downloaded.
# usage: installer/tests/make_wheel.sh <out dir> [version]
set -euo pipefail
OUT="$1"; VERSION="${2:-1.0.0}"
NAME="kansaiml-$VERSION-cp39-cp39-macosx_11_0_arm64.whl"
SRC="$(mktemp -d "${TMPDIR:-/tmp}/kansai-wheel.XXXXXX")"
trap 'rm -rf "$SRC"' EXIT
INFO="kansaiml-$VERSION.dist-info"
mkdir -p "$SRC/kansai" "$SRC/$INFO"
printf '__version__ = "%s"\n' "$VERSION" > "$SRC/kansai/__init__.py"
cat > "$SRC/kansai/cli.py" <<PY
import sys


def main():
    print("kansai $VERSION (test wheel)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
printf 'Metadata-Version: 2.1\nName: kansaiml\nVersion: %s\nSummary: test stand-in for the KansaiML wheel\n' "$VERSION" > "$SRC/$INFO/METADATA"
printf 'Wheel-Version: 1.0\nGenerator: installer/tests/make_wheel.sh\nRoot-Is-Purelib: false\nTag: cp39-cp39-macosx_11_0_arm64\n' > "$SRC/$INFO/WHEEL"
printf '[console_scripts]\nkansai = kansai.cli:main\n' > "$SRC/$INFO/entry_points.txt"
printf 'kansai\n' > "$SRC/$INFO/top_level.txt"
# RECORD: path,sha256=<urlsafe base64 without padding>,size for every file, and RECORD itself with no hash.
( cd "$SRC"
  for f in kansai/__init__.py kansai/cli.py "$INFO/METADATA" "$INFO/WHEEL" "$INFO/entry_points.txt" "$INFO/top_level.txt"; do
    h=$(openssl dgst -sha256 -binary "$f" | base64 | tr '+/' '-_' | tr -d '=')
    printf '%s,sha256=%s,%s\n' "$f" "$h" "$(stat -f %z "$f")"
  done > "$INFO/RECORD"
  printf '%s/RECORD,,\n' "$INFO" >> "$INFO/RECORD"
  mkdir -p "$OUT"
  rm -f "$OUT/$NAME"
  zip -q -X -r "$OUT/$NAME" kansai "$INFO" )
echo "$OUT/$NAME"
