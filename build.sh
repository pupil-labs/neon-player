#!/bin/bash

set -e

ROOT=$(cd "$(dirname "$0")" && pwd)

# Signing runs when its environment is configured (see deployment/_sign/README.md).
# REQUIRE_SIGNING=1 turns missing signing configuration into an error.
SIGN=0
if [[ "$OSTYPE" == "darwin"* ]]; then
    [[ -n "${MACOS_SIGN_IDENTITY:-}" ]] && SIGN=1
    SIGNING_VARS="MACOS_SIGN_IDENTITY"
elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
    [[ -n "${ARTIFACT_SIGNING_ENDPOINT:-}" && -n "${ARTIFACT_SIGNING_ACCOUNT:-}" && -n "${ARTIFACT_SIGNING_PROFILE:-}" ]] && SIGN=1
    SIGNING_VARS="ARTIFACT_SIGNING_ENDPOINT, ARTIFACT_SIGNING_ACCOUNT and ARTIFACT_SIGNING_PROFILE"
fi
if [[ -n "${SIGNING_VARS:-}" && "$SIGN" == "0" ]]; then
    if [[ "${REQUIRE_SIGNING:-0}" == "1" ]]; then
        echo "Signing is required but not configured; set $SIGNING_VARS" >&2
        exit 1
    fi
    echo "Building unsigned; set $SIGNING_VARS to sign"
fi

VERSION=$(uv run python -c "from importlib.metadata import version; print(version('pupil_labs.neon_player'))")
VERSION_SIMPLE=$(echo "$VERSION" | awk -F. '{print $1"."$2"."$3}' | grep -Eo '^[0-9\.]*')

echo "Build $VERSION ($VERSION_SIMPLE) for $OSTYPE"

UV_PATH=$(which uv)
UV_VERSION=$(uv --version)
if [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
    UV_PATH=$UV_PATH.exe
fi
echo "Bundling uv from $UV_PATH"
echo $UV_VERSION

CONSTRAINTS_PATH=src/pupil_labs/neon_player/assets/constraints.txt
uv export \
    --format requirements.txt \
    --no-emit-project \
    --no-group dev \
    --no-group build \
    --no-hashes \
    --no-annotate \
    -o $CONSTRAINTS_PATH
echo "Prepared the constraints file: $CONSTRAINTS_PATH"

uv run --group build -m nuitka src/pupil_labs/neon_player \
    --assume-yes-for-downloads \
    --user-package-configuration-file=package-configs.yml \
    --standalone \
    --output-dir=dist \
    --output-filename=neon-player \
    --remove-output \
    --python-flag=isolated \
    --include-data-dir=./src/pupil_labs/neon_player/assets=pupil_labs/neon_player/assets \
    --include-data-files="$UV_PATH"=uv \
    --nofollow-import-to=uv \
    --macos-create-app-bundle \
    --macos-signed-app-name=com.pupil-labs.neon_player \
    --company-name="Pupil Labs" \
    --product-name="Neon Player" \
    --product-version="$VERSION_SIMPLE.0" \
    --linux-icon=./src/pupil_labs/neon_player/assets/neon-player.svg \
    --macos-app-name="Neon Player" \
    --macos-app-icon=./src/pupil_labs/neon_player/assets/icon.icns \
    --macos-app-version="$VERSION_SIMPLE" \
    --windows-icon-from-ico=./src/pupil_labs/neon_player/assets/neon-player.ico \
    --plugin-enable=pyside6 \
    --include-module=bdb \
    --include-module=numpy._core._exceptions \
    --include-module=pdb \
    --include-module=unittest \
    --include-module=unittest.mock \
    --include-module=http.cookies \
    --include-module=PySide6.QtOpenGL \
    --include-module=PySide6.QtTextToSpeech \
    --include-module=tqdm.auto \
    --include-module=wave \
    --include-package-data=qt_property_widgets \
    --include-package=plistlib \
    --include-package=google.protobuf \
    --include-module=ctypes.util \
    --include-module=cmath \
    --include-module=zoneinfo \
    --include-module=av.sidedata.encparams \
    --include-module=pandas._libs._cyutility \
    --include-module=logging.config \
    --include-module=logging.handlers \
    --include-qt-plugins=multimedia

# Copy the packaging files; folders starting with "_" (such as _sign) are tooling.
cp -r deployment/[!_]* dist/
cd dist

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    sed -i "s/{{VERSION}}/$VERSION/g" linux/DEBIAN/control
    sed -i "s/{{VERSION}}/$VERSION/g" linux/usr/share/applications/neon-player.desktop
    mkdir -p ./linux/opt
    mv neon_player.dist ./linux/opt/neon-player
    dpkg-deb --build linux ./neon-player-$VERSION.deb

elif [[ "$OSTYPE" == "darwin"* ]]; then
    mkdir dmg
    ln -s /Applications dmg/Applications
    mv neon_player.app "dmg/Neon Player.app"
    if [[ "$SIGN" == "1" ]]; then
        "$ROOT/deployment/_sign/macos/sign-app.sh" "dmg/Neon Player.app"
    fi
    hdiutil create -fs HFS+J -volname "Install Neon Player $VERSION" -srcfolder dmg -ov -format UDZO "neon-player-$VERSION.dmg"
    if [[ "$SIGN" == "1" ]]; then
        "$ROOT/deployment/_sign/macos/notarize-dmg.sh" "neon-player-$VERSION.dmg"
    fi

elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
    sed -i "s/{{VERSION}}/$VERSION/g" windows/neon-player.iss
    ISCC="/c/Program Files (x86)/Inno Setup 6/iscc.exe"
    if [[ "$SIGN" == "1" ]]; then
        # The bundled uv has no extension, so the directory scan misses it.
        "$ROOT/deployment/_sign/windows/sign-files.sh" neon_player.dist neon_player.dist/uv
        # Inno Setup signs the installer and the uninstaller it embeds through
        # this command; $q is a quote and $f the quoted file to sign.
        SIGN_COMMAND="\$q$(cygpath -w "${BASH%.exe}.exe")\$q \$q$(cygpath -w "$ROOT/deployment/_sign/windows/sign-files.sh")\$q \$f"
        MSYS2_ARG_CONV_EXCL="*" "$ISCC" /DSIGN "/Sneonsign=$SIGN_COMMAND" windows/neon-player.iss
    else
        # Report how many signatures a signed build would use.
        "$ROOT/deployment/_sign/windows/sign-files.sh" --dry-run neon_player.dist neon_player.dist/uv ||
            echo "Could not count unsigned files"
        "$ISCC" windows/neon-player.iss
    fi
fi
