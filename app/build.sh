#!/bin/zsh
# Builds Saetta.app (and with --dmg, Saetta.dmg and its .sha256) into ../build/:
#   Contents/MacOS/Saetta      the SwiftUI app (swift build -c release)
#   Contents/Helpers/saetta    the saetta binary (make), which the app drives
#   Contents/Resources         Info.plist's version from src/main.c, the icon
# Signing: SAETTA_SIGN_ID="Developer ID Application: ..." signs with the hardened runtime (needed
# for notarization); without it the bundle is signed ad hoc (runs here, Gatekeeper warns elsewhere).
# Notarization: SAETTA_NOTARY_PROFILE=<keychain profile of xcrun notarytool store-credentials>
# with --dmg submits the DMG and staples the ticket.
set -euo pipefail
here=${0:A:h}
root=${here:h}
cd "$here"
: ${DEVELOPER_DIR:=/Applications/Xcode.app/Contents/Developer}
export DEVELOPER_DIR
version=$(sed -n 's/^#define SAETTA_VERSION "\(.*\)"/\1/p' "$root/src/main.c")
out="$root/build"
app="$out/Saetta.app"

(cd "$root" && make -s)
swift build -c release --product Saetta
bin=$(swift build -c release --show-bin-path)/Saetta

rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Helpers" "$app/Contents/Resources"
cp "$bin" "$app/Contents/MacOS/Saetta"
cp "$root/build/bin/saetta" "$app/Contents/Helpers/saetta"
sed "s/__VERSION__/$version/g" Resources/Info.plist > "$app/Contents/Info.plist"
cp "$root/LICENSE" "$app/Contents/Resources/LICENSE" # saetta's and the linked SwiftTerm's notices
iconset="$out/AppIcon.iconset"
rm -rf "$iconset"
swift Scripts/make_icon.swift "$iconset"
iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"
rm -rf "$iconset"

if [[ -n "${SAETTA_SIGN_ID:-}" ]]; then
  codesign --force --timestamp --options runtime --sign "$SAETTA_SIGN_ID" "$app/Contents/Helpers/saetta"
  codesign --force --timestamp --options runtime --sign "$SAETTA_SIGN_ID" "$app"
else
  codesign --force --sign - "$app/Contents/Helpers/saetta"
  codesign --force --sign - "$app"
fi
codesign --verify --deep --strict "$app"
echo "built $app ($version)"

if [[ "${1:-}" == "--dmg" ]]; then
  dmg="$out/Saetta.dmg"
  stage="$out/dmg-stage"
  rm -rf "$stage" "$dmg"
  mkdir -p "$stage"
  cp -R "$app" "$stage/"
  ln -s /Applications "$stage/Applications"
  hdiutil create -quiet -volname "Saetta $version" -srcfolder "$stage" -format UDZO "$dmg"
  rm -rf "$stage"
  [[ -n "${SAETTA_SIGN_ID:-}" ]] && codesign --force --timestamp --sign "$SAETTA_SIGN_ID" "$dmg"
  if [[ -n "${SAETTA_NOTARY_PROFILE:-}" ]]; then
    xcrun notarytool submit "$dmg" --keychain-profile "$SAETTA_NOTARY_PROFILE" --wait
    xcrun stapler staple "$dmg"
  fi
  (cd "$out" && shasum -a 256 Saetta.dmg > Saetta.dmg.sha256)
  echo "built $dmg"
fi
