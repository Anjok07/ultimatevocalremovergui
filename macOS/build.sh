#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# == 0 ]]; then
    .venv/bin/python -m PyInstaller --noconfirm --distpath build/native tools/macos/UVR.spec
fi
helper="${1:-build/native/Ultimate Vocal Remover.app}"
test -x "$helper/Contents/MacOS/Ultimate Vocal Remover"
app="dist/Stem Studio.app"
mkdir -p "$app/Contents/"{MacOS,Resources,Helpers}
swiftc -swift-version 6 -target arm64-apple-macosx14.0 -parse-as-library -O macOS/Sources/*.swift -o "$app/Contents/MacOS/Stem Studio"
cp macOS/Info.plist "$app/Contents/"
mkdir -p build/Studio.iconset
swift macOS/Icon.swift build/Studio.iconset
iconutil -c icns build/Studio.iconset -o "$app/Contents/Resources/Studio.icns"
nested="$app/Contents/Helpers/Ultimate Vocal Remover.app"
rm -rf "$nested"
ditto "$helper" "$nested"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
