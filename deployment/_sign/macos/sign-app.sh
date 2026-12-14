#!/bin/bash
# Sign a Neon Player app bundle with the hardened runtime.
#
# Usage: deployment/_sign/macos/sign-app.sh <path/to/App.app>
#
# Environment:
#   MACOS_SIGN_IDENTITY  Signing identity, e.g.
#                        "Developer ID Application: Pupil Labs GmbH (TEAMID)".
#                        Use "-" for an ad-hoc signature to test the script
#                        without a certificate (cannot be notarized).

set -euo pipefail

APP=${1:?Usage: $0 <path/to/App.app>}
IDENTITY=${MACOS_SIGN_IDENTITY:?MACOS_SIGN_IDENTITY is not set}
ENTITLEMENTS="$(cd "$(dirname "$0")" && pwd)/entitlements.plist"

CODESIGN=(codesign --force --options runtime --sign "$IDENTITY")
if [[ "$IDENTITY" != "-" ]]; then
    CODESIGN+=(--timestamp)
fi

MAIN_EXECUTABLE="$APP/Contents/MacOS/$(plutil -extract CFBundleExecutable raw "$APP/Contents/Info.plist")"

echo "Signing nested Mach-O files in $APP"
find "$APP/Contents" -type f ! -path "$MAIN_EXECUTABLE" -print0 |
    while IFS= read -r -d '' file; do
        if file -b "$file" | grep -q "Mach-O"; then
            printf '%s\0' "$file"
        fi
    done |
    xargs -0 -n 50 "${CODESIGN[@]}"

# Nested bundles must be signed after their contents, deepest first.
find "$APP/Contents" -type d \( -name "*.framework" -o -name "*.app" \) |
    awk -F/ '{ print NF "\t" $0 }' | sort -rn | cut -f2- |
    while IFS= read -r bundle; do
        "${CODESIGN[@]}" "$bundle"
    done

echo "Signing $APP"
"${CODESIGN[@]}" --entitlements "$ENTITLEMENTS" "$APP"

codesign --verify --deep --strict --verbose=2 "$APP"
