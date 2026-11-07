#!/bin/bash
# Builds "build/KansaiML Installer.app" (and, with --zip, dist/KansaiML-Installer-macos.zip), both inside installer/.
# usage: installer/build.sh [--zip]
# env: KANSAI_VERSION (default 1.0.0), KANSAI_REPO ("owner/name" the installer downloads from, default V-B0/KansaiML),
#      KANSAI_SIGNING_PUBKEY (the release-signing public key, base64 of 32 bytes, from `swift installer/tools/sign.swift keygen`).
#      Without the key the installer is a development build: it refuses every release from the network.
set -euo pipefail
cd "$(dirname "$0")"
VERSION="${KANSAI_VERSION:-1.0.0}"
REPO="${KANSAI_REPO:-V-B0/KansaiML}"
PUBKEY="${KANSAI_SIGNING_PUBKEY:-}"
if [ -n "$PUBKEY" ]; then
  if [ "$(printf '%s' "$PUBKEY" | base64 -D 2>/dev/null | wc -c | tr -d ' ')" != 32 ]; then
    echo "KANSAI_SIGNING_PUBKEY isn't base64 of 32 bytes" >&2; exit 1
  fi
  KEYLINE="  <key>KansaiSigningKey</key><string>$PUBKEY</string>"
else
  KEYLINE=""
  echo "warning: no KANSAI_SIGNING_PUBKEY: this is a development build that refuses releases from the network" >&2
fi
swift build -c release
APP="build/KansaiML Installer.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/KansaiInstaller "$APP/Contents/MacOS/KansaiInstaller"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>KansaiML Installer</string>
  <key>CFBundleDisplayName</key><string>KansaiML Installer</string>
  <key>CFBundleIdentifier</key><string>dev.kansaiml.installer</string>
  <key>CFBundleExecutable</key><string>KansaiInstaller</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>KansaiRepo</key><string>$REPO</string>
$KEYLINE
</dict></plist>
PLIST
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
# The drawn sprites (app/Resources/sprites, from the Aseprite sources in app/art); the installer reaches them through a symlink.
mkdir -p "$APP/Contents/Resources/sprites"
cp Resources/sprites/*.png "$APP/Contents/Resources/sprites/"
codesign --force --deep -s - "$APP" >/dev/null 2>&1 || true
echo "built: $APP"
if [ "${1:-}" = "--zip" ]; then
  mkdir -p dist
  rm -f dist/KansaiML-Installer-macos.zip
  ditto -c -k --keepParent "$APP" dist/KansaiML-Installer-macos.zip
  echo "zipped: installer/dist/KansaiML-Installer-macos.zip"
fi
