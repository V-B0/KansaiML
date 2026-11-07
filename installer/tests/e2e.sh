#!/bin/bash
# End-to-end test of the installer against a local fake release (nothing is downloaded from the internet; the release is served from
# 127.0.0.1 and everything lands in a temp folder). The release is signed with a test key pair made here (tools/sign.swift), the way
# packaging/sign-release.sh signs a real one: <package>.sha256.sig is an Ed25519 signature of <package>.sha256.
#
# Cases: a signed install (and the quarantine mark goes), reinstall, a venv that other users could change, a corrupted download, no
# checksum, no signature, a signature by another key, a tampered checksum with the old signature, the key built into the app bundle
# (right and wrong), a development build (refused; allowed unsigned only for a local source, keeping the quarantine mark), test hooks
# ignored for a non-local source, local packages, and uninstall (keeping, then removing, the runs folder).
#
# The package is the real built KansaiML.app plus a stand-in wheel (tests/make_wheel.sh) that installs a `kansai` printing its version.
# usage: installer/tests/e2e.sh [path/to/KansaiInstaller]      env: KANSAI_APP (default app/build/KansaiML.app; build it with app/build.sh)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="${1:-$HERE/../.build/release/KansaiInstaller}"
APPSRC="${KANSAI_APP:-$HERE/../../app/build/KansaiML.app}"
[ -x "$BIN" ] || { echo "no installer at $BIN: run installer/build.sh first"; exit 2; }
[ -d "$APPSRC" ] || { echo "no app at $APPSRC: run app/build.sh first"; exit 2; }
WORK="$(mktemp -d "${TMPDIR:-/tmp}/kansai-installer-test.XXXXXX")"
PORT=$((20000 + RANDOM % 20000))
FAILS=0; CHECKS=0
check() { CHECKS=$((CHECKS + 1)); if [ "$1" = ok ]; then :; else FAILS=$((FAILS + 1)); echo "FAIL: $2"; fi; }
expect() { if eval "$1"; then check ok; else check bad "$2"; fi; }

# the signing tool, compiled once; a release key and a stranger's key
SIGN="$WORK/sign"
nice -n 10 swiftc -O "$HERE/../tools/sign.swift" -o "$SIGN" 2>/dev/null || { echo "could not build tools/sign.swift"; exit 2; }
PUB="$("$SIGN" keygen "$WORK/release.key")"
OTHER="$("$SIGN" keygen "$WORK/other.key")"

VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APPSRC/Contents/Info.plist")"
PKG="KansaiML-$VERSION-macos-arm64.zip"
mkdir -p "$WORK/pkg/wheels" "$WORK/serve" "$WORK/Applications"
ditto "$APPSRC" "$WORK/pkg/KansaiML.app"
# As if downloaded by a browser: the installer must take this mark off only after the signature checks out.
xattr -w com.apple.quarantine "0081;00000000;e2e;" "$WORK/pkg/KansaiML.app"
"$HERE/make_wheel.sh" "$WORK/pkg/wheels" "$VERSION" >/dev/null || { echo "could not make the test wheel"; exit 2; }
ditto -c -k "$WORK/pkg" "$WORK/serve/$PKG"
cp "$WORK/serve/$PKG" "$WORK/good.zip"
write_sum() { (cd "$WORK/serve" && shasum -a 256 "$1" | awk -v n="$PKG" '{print $1"  "n}' > "$PKG.sha256"); }
write_sum "$PKG"
"$SIGN" sign "$WORK/release.key" "$WORK/serve/$PKG.sha256" >/dev/null
cp "$WORK/serve/$PKG.sha256" "$WORK/good.sha256"; cp "$WORK/serve/$PKG.sha256.sig" "$WORK/good.sig"
restore() { cp "$WORK/good.zip" "$WORK/serve/$PKG"; cp "$WORK/good.sha256" "$WORK/serve/$PKG.sha256"; cp "$WORK/good.sig" "$WORK/serve/$PKG.sha256.sig"; }
SIZE=$(stat -f %z "$WORK/serve/$PKG")
BASE="http://127.0.0.1:$PORT"
release_json() { # $1 = with checksum (1/0), $2 = with signature (1/0)
  /usr/bin/python3 -I - "$BASE" "$SIZE" "$1" "${2:-1}" "$PKG" "$VERSION" > "$WORK/serve/release.json" <<'PY'
import json, sys
base, size, withsum, withsig, pkg, version = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4] == "1", sys.argv[5], sys.argv[6]
assets = [{"name": pkg, "browser_download_url": base + "/" + pkg, "size": size},
          {"name": "KansaiML-Installer-macos.zip", "browser_download_url": base + "/other.zip", "size": 1}]
if withsum: assets.append({"name": pkg + ".sha256", "browser_download_url": base + "/" + pkg + ".sha256", "size": 90})
if withsig: assets.append({"name": pkg + ".sha256.sig", "browser_download_url": base + "/" + pkg + ".sha256.sig", "size": 89})
print(json.dumps({"tag_name": "v" + version, "body": "test", "assets": assets}))
PY
}
(cd "$WORK/serve" && exec /usr/bin/python3 -I -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1) &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; [ -n "${KEEP:-}" ] || rm -rf "$WORK"' EXIT
sleep 1
# The test key is honoured because the releases URL is on loopback; a real install never reads it.
export KANSAI_INSTALL_API="$BASE/release.json" KANSAI_INSTALL_DIR="$WORK/Applications" KANSAI_INSTALL_NO_OPEN=1 KANSAI_INSTALL_NO_TRASH=1 \
       KANSAI_INSTALL_VENV="$WORK/support/venv" KANSAI_INSTALL_BIN="$WORK/bin" KANSAI_HOME="$WORK/kansai-home" KANSAI_INSTALL_PUBKEY="$PUB"
unset KANSAI_INSTALL_ZIP KANSAI_INSTALL_SHA256 KANSAI_INSTALL_ALLOW_UNSIGNED
APP="$WORK/Applications/KansaiML.app"
LINK="$WORK/bin/kansai"
quarantined() { xattr -p com.apple.quarantine "$1" >/dev/null 2>&1; }

echo "-- install a signed release"
release_json 1 1
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
echo "$OUT" | sed "s|$WORK|\$WORK|g; s/^/   | /"
expect "[ $CODE -eq 0 ]" "install exits 0 (got $CODE: $OUT)"
expect "echo \"\$OUT\" | grep -q 'signature of $PKG.sha256 ok'" "the checksum's signature was checked"
expect "[ -x '$APP/Contents/MacOS/KansaiApp' ]" "the app is in place and executable"
expect "[ \"\$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' '$APP/Contents/Info.plist')\" = '$VERSION' ]" "version is $VERSION"
expect "! quarantined '$APP'" "the quarantine mark was removed after the signature verified"
expect "[ -x '$WORK/support/venv/bin/kansai' ]" "the venv holds a kansai command"
expect "[ \"\$(readlink '$LINK')\" = '$WORK/support/venv/bin/kansai' ]" "the bin link points into the venv"
expect "[ \"\$('$LINK' --version)\" = 'kansai $VERSION (test wheel)' ]" "kansai runs through the link"
expect "echo \"\$OUT\" | grep -qF 'export PATH=\"$WORK/bin:\$PATH\"'" "the PATH line to add is printed (the bin folder isn't on PATH)"

echo "-- reinstall over the existing copy"
touch "$APP/Contents/old-file"
OUT="$(PYTHONPATH=/nonexistent PIP_INDEX_URL=http://192.0.2.1/ PIP_FIND_LINKS=http://192.0.2.1/ "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "reinstall exits 0, with hostile PYTHON*/PIP_* variables around (got $CODE: $OUT)"
expect "[ ! -e '$APP/Contents/old-file' ]" "the old copy was replaced"
expect "[ -z \"\$(ls -A '$WORK/Applications' | grep kansaiml-old)\" ]" "no backup left behind"
expect "echo \"\$OUT\" | grep -q 'reusing the environment'" "the venv is reused"
expect "[ \"\$('$LINK' --version)\" = 'kansai $VERSION (test wheel)' ]" "kansai still runs"

echo "-- a venv that other users could change is not reused"
chmod g+w "$WORK/support/venv"
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "install exits 0 (got $CODE: $OUT)"
expect "echo \"\$OUT\" | grep -q 'not reusing .*can be changed by other users'" "the group-writable venv was set aside"
expect "echo \"\$OUT\" | grep -q 'made a Python environment'" "a fresh venv was made"
expect "[ \"\$(stat -f %Lp '$WORK/support/venv')\" != 775 ] && [ \"\$('$LINK' --version)\" = 'kansai $VERSION (test wheel)' ]" "the new venv is private and works"

echo "-- a corrupted download is refused and the installed copy is untouched"
touch "$APP/Contents/keep-me"
printf 'corrupt' >> "$WORK/serve/$PKG"
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ]" "corrupt download exits 1 (got $CODE)"
expect "echo \"\$OUT\" | grep -qi checksum" "the failure says checksum"
expect "[ -e '$APP/Contents/keep-me' ]" "the installed copy is untouched after the failure"
expect "[ \"\$('$LINK' --version)\" = 'kansai $VERSION (test wheel)' ]" "the command line is untouched after the failure"
restore

echo "-- a release without a checksum file is refused"
release_json 0 0
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ]" "no checksum exits 1 (got $CODE)"
expect "echo \"\$OUT\" | grep -qi 'no checksum'" "the failure explains the missing checksum"

echo "-- a release without a signature is refused"
release_json 1 0
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ]" "no signature exits 1 (got $CODE)"
expect "echo \"\$OUT\" | grep -q 'no signature for its checksum'" "the failure explains the missing signature"
expect "[ -e '$APP/Contents/keep-me' ]" "the installed copy is untouched"

echo "-- a signature by another key is refused"
release_json 1 1
"$SIGN" sign "$WORK/other.key" "$WORK/serve/$PKG.sha256" >/dev/null
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ]" "another key's signature exits 1 (got $CODE)"
expect "echo \"\$OUT\" | grep -q 'not signed by KansaiML'" "the failure says the checksum isn't signed by the release key"
restore

echo "-- a tampered checksum (and package) with the old signature is refused"
cp "$WORK/good.zip" "$WORK/serve/$PKG"; printf 'evil' >> "$WORK/serve/$PKG"; write_sum "$PKG"
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ]" "a tampered checksum exits 1 (got $CODE)"
expect "echo \"\$OUT\" | grep -q 'not signed by KansaiML'" "the failure says the signature doesn't match"
expect "[ -e '$APP/Contents/keep-me' ]" "the installed copy is untouched"
restore

echo "-- the key built into the installer app"
KEYED="$WORK/keyed/KansaiML Installer.app"; mkdir -p "$KEYED/Contents/MacOS"; cp "$BIN" "$KEYED/Contents/MacOS/KansaiInstaller"
plist() { printf '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>CFBundleIdentifier</key><string>dev.kansaiml.installer.test</string><key>CFBundleExecutable</key><string>KansaiInstaller</string><key>KansaiSigningKey</key><string>%s</string></dict></plist>\n' "$1" > "$KEYED/Contents/Info.plist"; }
plist "$PUB"
OUT="$(env -u KANSAI_INSTALL_PUBKEY "$KEYED/Contents/MacOS/KansaiInstaller" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "the built-in key verifies a signed release (got $CODE: $OUT)"
expect "echo \"\$OUT\" | grep -q 'checking signatures with the built-in release key'" "it used the built-in key"
plist "$OTHER"
OUT="$(env -u KANSAI_INSTALL_PUBKEY "$KEYED/Contents/MacOS/KansaiInstaller" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ] && echo \"\$OUT\" | grep -q 'not signed by KansaiML'" "a release signed by another key than the built-in one is refused (got $CODE)"

echo "-- a development build (no key)"
OUT="$(env -u KANSAI_INSTALL_PUBKEY "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ] && echo \"\$OUT\" | grep -q 'built without'" "without a key it refuses even a local release (got $CODE)"
OUT="$(env -u KANSAI_INSTALL_PUBKEY KANSAI_INSTALL_API=http://192.0.2.1:9/release.json KANSAI_INSTALL_ALLOW_UNSIGNED=1 "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ] && echo \"\$OUT\" | grep -q 'built without'" "KANSAI_INSTALL_ALLOW_UNSIGNED is ignored for a non-local releases URL (got $CODE)"
OUT="$(KANSAI_INSTALL_API=http://192.0.2.1:9/release.json KANSAI_INSTALL_PUBKEY="$OTHER" "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ] && echo \"\$OUT\" | grep -q 'built without'" "KANSAI_INSTALL_PUBKEY is ignored for a non-local releases URL (got $CODE)"
release_json 1 0
OUT="$(env -u KANSAI_INSTALL_PUBKEY KANSAI_INSTALL_ALLOW_UNSIGNED=1 "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "KANSAI_INSTALL_ALLOW_UNSIGNED=1 installs an unsigned local release (got $CODE: $OUT)"
expect "quarantined '$APP'" "an unsigned install keeps the quarantine mark"
release_json 1 1

echo "-- packages on disk"
OUT="$(KANSAI_INSTALL_ZIP="$WORK/good.zip" "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ] && echo \"\$OUT\" | grep -q 'no signature'" "a local package needs its .sha256.sig too (got $CODE)"
cp "$WORK/good.sha256" "$WORK/good.zip.sha256"; cp "$WORK/good.sig" "$WORK/good.zip.sha256.sig"
OUT="$(KANSAI_INSTALL_ZIP="$WORK/good.zip" "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ] && ! quarantined '$APP'" "a signed local package installs (got $CODE: $OUT)"
OUT="$(env -u KANSAI_INSTALL_PUBKEY KANSAI_INSTALL_ALLOW_UNSIGNED=1 KANSAI_INSTALL_ZIP="$WORK/good.zip" KANSAI_INSTALL_SHA256=0000000000000000000000000000000000000000000000000000000000000000 "$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 1 ] && echo \"\$OUT\" | grep -qi checksum" "an unsigned local package with the wrong KANSAI_INSTALL_SHA256 is refused (got $CODE)"

echo "-- uninstall keeps the runs folder"
mkdir -p "$WORK/kansai-home/hosted"; echo '{}' > "$WORK/kansai-home/config.json"
OUT="$("$BIN" --headless --uninstall 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "uninstall exits 0 (got $CODE: $OUT)"
expect "[ ! -e '$APP' ]" "the app is gone"
expect "[ ! -e '$WORK/support/venv' ]" "the venv is gone"
expect "[ ! -L '$LINK' ] && [ ! -e '$LINK' ]" "the bin link is gone"
expect "[ -f '$WORK/kansai-home/config.json' ]" "the runs folder was kept"

echo "-- install again, then uninstall with the runs folder"
OUT="$("$BIN" --headless 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "install exits 0 (got $CODE: $OUT)"
expect "echo \"\$OUT\" | grep -q 'made a Python environment'" "a fresh venv was made"
OUT="$("$BIN" --headless --uninstall --remove-data 2>&1)"; CODE=$?
expect "[ $CODE -eq 0 ]" "uninstall --remove-data exits 0 (got $CODE: $OUT)"
expect "[ ! -e '$APP' ] && [ ! -e '$WORK/support/venv' ] && [ ! -e '$LINK' ]" "app, venv and link are gone"
expect "[ ! -e '$WORK/kansai-home' ]" "the runs folder is gone too"

echo "$CHECKS checks, $FAILS failures"
[ "$FAILS" -eq 0 ]
