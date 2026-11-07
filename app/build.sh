#!/bin/bash
# Builds build/KansaiML.app (release build, Info.plist, icon, ad-hoc signature).
# usage: app/build.sh        env: KANSAI_VERSION (default 1.0.0)
set -euo pipefail
cd "$(dirname "$0")"
VERSION="${KANSAI_VERSION:-1.0.0}"
swift build -c release
APP="build/KansaiML.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/KansaiApp "$APP/Contents/MacOS/KansaiApp"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>KansaiML</string>
  <key>CFBundleDisplayName</key><string>KansaiML</string>
  <key>CFBundleIdentifier</key><string>dev.kansaiml.app</string>
  <key>CFBundleExecutable</key><string>KansaiApp</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
</dict></plist>
PLIST
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
# The drawn sprites (app/Resources/sprites, from the Aseprite sources in app/art); the installer reaches them through a symlink.
mkdir -p "$APP/Contents/Resources/sprites"
cp Resources/sprites/*.png "$APP/Contents/Resources/sprites/"
codesign --force --deep -s - "$APP" >/dev/null 2>&1 || true
echo "built: $APP"
