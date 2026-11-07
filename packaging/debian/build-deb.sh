#!/bin/bash
# Builds kansaiml_<version>_<arch>.deb for the Debian or Ubuntu release it runs on (the compiled part is tied to that
# release's Python). Run from anywhere; needs: build-essential cmake python3-dev python3-venv libopenblas-dev dpkg-dev.
#
#   packaging/debian/build-deb.sh [out-dir]          (KANSAI_VERSION overrides pyproject.toml's version)
#
# The package installs the `kansai` Python package into /usr/lib/python3/dist-packages and the command /usr/bin/kansai.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/dist}" && cd "${1:-$ROOT/dist}" && pwd)"
VERSION="${KANSAI_VERSION:-$(grep -m1 '^version' "$ROOT/pyproject.toml" | cut -d'"' -f2)}"
ARCH="$(dpkg --print-architecture)"
PYV="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
PYNEXT="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1] + 1}")')"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/stage"
PKG="$STAGE/usr/lib/python3/dist-packages/kansai"

# nanobind is only needed to build; it goes in a throwaway environment, not the system.
python3 -m venv "$WORK/tools"
"$WORK/tools/bin/pip" install --quiet nanobind
NB_SITE="$("$WORK/tools/bin/python" -c 'import nanobind, os; print(os.path.dirname(os.path.dirname(nanobind.__file__)))')"

PYTHONPATH="$NB_SITE" cmake -S "$ROOT" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=/usr/bin/python3 \
  -DKANSAI_OUTPUT_DIR="$PKG"
PYTHONPATH="$NB_SITE" cmake --build "$WORK/build" -j"$(nproc)"

mkdir -p "$PKG/llm" "$STAGE/usr/bin" "$STAGE/DEBIAN" "$STAGE/usr/share/doc/kansaiml"
cp "$ROOT"/python/kansai/*.py "$PKG/"
cp "$ROOT"/python/kansai/llm/*.py "$PKG/llm/"
cat > "$STAGE/usr/bin/kansai" <<'EOF'
#!/usr/bin/python3
import sys
from kansai.cli import main
sys.exit(main())
EOF
chmod 755 "$STAGE/usr/bin/kansai"
cp "$ROOT/LICENSE" "$STAGE/usr/share/doc/kansaiml/copyright"
cp "$ROOT/python/kansai/THIRD_PARTY_NOTICES.txt" "$ROOT/SECURITY.md" "$ROOT/PRIVACY.md" "$STAGE/usr/share/doc/kansaiml/"
cp "$ROOT/python/kansai/THIRD_PARTY_NOTICES.txt" "$PKG/"
cat > "$STAGE/DEBIAN/control" <<EOF
Package: kansaiml
Version: $VERSION
Architecture: $ARCH
Maintainer: ${KANSAI_MAINTAINER:-KansaiML <https://github.com/V-B0/KansaiML>}
Depends: python3 (>= $PYV), python3 (<< $PYNEXT), libopenblas0 | libopenblas0-pthread | libblas3, libstdc++6, openssl
Recommends: python3-numpy
Section: science
Priority: optional
Homepage: https://github.com/V-B0/KansaiML
Description: deep learning framework with collaborative training
 KansaiML is a deep learning framework with its own autograd, kernels and
 language-model runtime. The kansai command sets how much of a machine it may
 use and lets machines join a training run with an invite code. On Linux it
 runs on the CPU.
EOF
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
dpkg-deb --build --root-owner-group "$STAGE" "$OUT/kansaiml_${VERSION}_${ARCH}.deb"
echo "built $OUT/kansaiml_${VERSION}_${ARCH}.deb"
