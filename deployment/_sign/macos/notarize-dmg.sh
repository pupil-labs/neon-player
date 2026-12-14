#!/bin/bash
# Sign, notarize, and staple a Neon Player disk image.
#
# Usage: deployment/_sign/macos/notarize-dmg.sh <path/to/image.dmg>
#
# Environment:
#   MACOS_SIGN_IDENTITY     Signing identity (see sign-app.sh).
#   MACOS_NOTARIZE          Set to 0 to sign without notarizing (local tests).
#   Notarization credentials, one of:
#     NOTARY_KEYCHAIN_PROFILE  Profile saved with `xcrun notarytool store-credentials`.
#     APPLE_API_KEY_PATH, APPLE_API_KEY_ID, APPLE_API_ISSUER_ID
#                              App Store Connect API key (.p8) and its IDs.

set -euo pipefail

DMG=${1:?Usage: $0 <path/to/image.dmg>}
IDENTITY=${MACOS_SIGN_IDENTITY:?MACOS_SIGN_IDENTITY is not set}

echo "Signing $DMG"
if [[ "$IDENTITY" == "-" ]]; then
    codesign --force --sign - "$DMG"
else
    codesign --force --timestamp --sign "$IDENTITY" "$DMG"
fi

if [[ "${MACOS_NOTARIZE:-1}" == "0" ]]; then
    echo "MACOS_NOTARIZE=0: skipping notarization"
    exit 0
fi

if [[ -n "${NOTARY_KEYCHAIN_PROFILE:-}" ]]; then
    AUTH=(--keychain-profile "$NOTARY_KEYCHAIN_PROFILE")
elif [[ -n "${APPLE_API_KEY_PATH:-}" && -n "${APPLE_API_KEY_ID:-}" && -n "${APPLE_API_ISSUER_ID:-}" ]]; then
    AUTH=(--key "$APPLE_API_KEY_PATH" --key-id "$APPLE_API_KEY_ID" --issuer "$APPLE_API_ISSUER_ID")
else
    echo "No notarization credentials: set NOTARY_KEYCHAIN_PROFILE or APPLE_API_KEY_PATH/ID/ISSUER_ID" >&2
    exit 1
fi

RESULT=$(mktemp)
trap 'rm -f "$RESULT"' EXIT

echo "Submitting $DMG for notarization"
xcrun notarytool submit "$DMG" "${AUTH[@]}" --wait --output-format json >"$RESULT"
cat "$RESULT"
echo

STATUS=$(plutil -extract status raw "$RESULT")
if [[ "$STATUS" != "Accepted" ]]; then
    SUBMISSION_ID=$(plutil -extract id raw "$RESULT")
    echo "Notarization finished with status: $STATUS" >&2
    xcrun notarytool log "$SUBMISSION_ID" "${AUTH[@]}" >&2 || true
    exit 1
fi

xcrun stapler staple "$DMG"
xcrun stapler validate "$DMG"
spctl --assess --type open --context context:primary-signature --verbose=2 "$DMG"
