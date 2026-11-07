#!/bin/sh
# KansaiML's installer for macOS and Linux:
#
#     curl -fsSL https://raw.githubusercontent.com/V-B0/KansaiML/main/packaging/install.sh | sh
#
# It makes a private Python environment for Kansai, installs the `kansaiml` package into it, and links the `kansai`
# command into ~/.local/bin. Nothing outside your home folder is touched, and nothing runs as root.
#
#   KANSAI_SOURCE    what pip installs: the GitHub repository (default; builds from source, needs git and a C++
#                    compiler), a wheel file, or kansaiml from PyPI once the project owns that name there
#   KANSAI_PYTHON    the Python to use (default /usr/bin/python3 on macOS, python3 on Linux; 3.9 or newer)
#   KANSAI_HOME_DIR  where the environment goes (default ~/Library/Application Support/KansaiML or ~/.local/share/kansaiml)
#   KANSAI_BIN       where `kansai` is linked (default ~/.local/bin)
#   KANSAI_PIP_ARGS  extra arguments for pip, e.g. --no-index
#   KANSAI_UNINSTALL=1  remove the environment and the link instead (your runs in ~/.kansai stay)
set -eu

say() { printf '%s\n' "$*"; }
fail() { printf 'kansai install: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
  Darwin)
    DIR="${KANSAI_HOME_DIR:-$HOME/Library/Application Support/KansaiML}"
    PY="${KANSAI_PYTHON:-/usr/bin/python3}"
    NEED_PY="run: xcode-select --install   (it installs Apple's Python 3 with the command line tools)" ;;
  Linux)
    DIR="${KANSAI_HOME_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/kansaiml}"
    PY="${KANSAI_PYTHON:-python3}"
    NEED_PY="install Python 3.9 or newer with venv, e.g.: sudo apt install python3 python3-venv" ;;
  *) fail "KansaiML runs on macOS and Linux, not $(uname -s)" ;;
esac
BIN="${KANSAI_BIN:-$HOME/.local/bin}"
VENV="$DIR/venv"

if [ "${KANSAI_UNINSTALL:-0}" = 1 ]; then
  [ -L "$BIN/kansai" ] && rm "$BIN/kansai"
  rm -rf "$VENV"
  say "Removed KansaiML's environment and the kansai link. Your runs and keys in ~/.kansai are still there."
  exit 0
fi

command -v "$PY" >/dev/null 2>&1 || fail "no Python found at $PY; $NEED_PY"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null || fail "$PY is older than 3.9; $NEED_PY"
"$PY" -c 'import venv, ensurepip' 2>/dev/null || fail "$PY can't make environments; $NEED_PY"

SOURCE="${KANSAI_SOURCE:-git+https://github.com/V-B0/KansaiML}"  # not PyPI until the name is registered: anyone could take it
if [ "$(uname -s)" = Linux ]; then
  # On Linux pip builds Kansai from source: it needs a C++ compiler and Python's headers; OpenBLAS makes it fast.
  command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 || fail "no C++ compiler; e.g.: sudo apt install build-essential python3-dev"
  if ! ldconfig -p 2>/dev/null | grep -q libopenblas; then
    say "Note: OpenBLAS isn't installed, so matrix products will be slow (sudo apt install libopenblas-dev, then reinstall)."
  fi
fi

say "Installing KansaiML into $VENV"
mkdir -p "$DIR"
"$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip ${KANSAI_PIP_ARGS:-} || true
# shellcheck disable=SC2086
"$VENV/bin/python" -m pip install --quiet ${KANSAI_PIP_ARGS:-} "$SOURCE" || fail "pip couldn't install $SOURCE (see above)"
[ -x "$VENV/bin/kansai" ] || fail "the package installed but has no kansai command"

mkdir -p "$BIN"
if [ -e "$BIN/kansai" ] && [ ! -L "$BIN/kansai" ]; then   # someone else's kansai: keep it, out of the way
  mv "$BIN/kansai" "$BIN/kansai.before-kansaiml"
  say "Moved the existing $BIN/kansai to kansai.before-kansaiml."
fi
ln -sf "$VENV/bin/kansai" "$BIN/kansai"
say "Installed: $("$BIN/kansai" --version)"
case ":$PATH:" in
  *":$BIN:"*) say "Run: kansai" ;;
  *) say "$BIN isn't on your PATH. Add it, then open a new terminal:"
     case "${SHELL:-}" in
       */zsh) say "    echo 'export PATH=\"$BIN:\$PATH\"' >> ~/.zshrc" ;;
       */bash) say "    echo 'export PATH=\"$BIN:\$PATH\"' >> ~/.bashrc" ;;
       *) say "    export PATH=\"$BIN:\$PATH\"" ;;
     esac ;;
esac
