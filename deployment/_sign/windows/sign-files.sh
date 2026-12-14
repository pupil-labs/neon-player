#!/bin/bash
# Sign Windows executables with Azure Artifact Signing (formerly Trusted Signing).
#
# Usage: deployment/_sign/windows/sign-files.sh [--dry-run] <file-or-directory>...
#
# Directories are searched for .exe, .dll and .pyd files. Files that already
# carry a valid signature are skipped. Inno Setup also calls this script for
# the installer and uninstaller (see build.sh).
#
# --dry-run only counts and lists the files that would be signed. It needs
# signtool.exe but no signing configuration, and uses no signatures.
#
# Environment:
#   ARTIFACT_SIGNING_ENDPOINT  Account endpoint, e.g. https://weu.codesigning.azure.net/
#   ARTIFACT_SIGNING_ACCOUNT   Artifact Signing account name.
#   ARTIFACT_SIGNING_PROFILE   Certificate profile name.
#   SIGNTOOL                   Optional path to signtool.exe (defaults to the newest Windows SDK).
#   ARTIFACT_SIGNING_CACHE     Optional directory for the downloaded signing client.
#
# Azure credentials:
#   In GitHub Actions (job with `id-token: write`), a fresh GitHub OIDC token is
#   exchanged before every signtool call; AZURE_CLIENT_ID and AZURE_TENANT_ID
#   must be set. A login made at the start of the job would expire during the
#   long Nuitka build.
#   Elsewhere, the Azure CLI login (`az login`) is used.

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 [--dry-run] <file-or-directory>..." >&2
    exit 1
fi

if [[ -z "${SIGNTOOL:-}" ]]; then
    SIGNTOOL=$(find "/c/Program Files (x86)/Windows Kits/10/bin" -path "*/10.*/x64/signtool.exe" 2>/dev/null | sort -V | tail -n 1)
fi
if [[ ! -x "$SIGNTOOL" ]]; then
    echo "signtool.exe not found; install the Windows SDK or set SIGNTOOL" >&2
    exit 1
fi

# MSYS2_ARG_CONV_EXCL keeps MSYS from rewriting signtool's /options into paths.
signtool() {
    MSYS2_ARG_CONV_EXCL="*" "$SIGNTOOL" "$@"
}

CANDIDATES=()
for target in "$@"; do
    target=$(cygpath -u "$target")
    if [[ -d "$target" ]]; then
        while IFS= read -r -d '' file; do
            CANDIDATES+=("$file")
        done < <(find "$target" -type f \( -iname "*.exe" -o -iname "*.dll" -o -iname "*.pyd" \) -print0)
    else
        CANDIDATES+=("$target")
    fi
done

UNSIGNED=()
for file in "${CANDIDATES[@]}"; do
    if ! signtool verify /pa /q "$(cygpath -w "$file")" >/dev/null 2>&1; then
        UNSIGNED+=("$(cygpath -w "$file")")
    fi
done

SUMMARY="${#UNSIGNED[@]} of ${#CANDIDATES[@]} executable file(s) need signing"
echo "$SUMMARY"
if [[ "$DRY_RUN" == "1" ]]; then
    if [[ ${#UNSIGNED[@]} -gt 0 ]]; then
        printf '  %s\n' "${UNSIGNED[@]}"
    fi
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        echo "Windows signing dry run: $SUMMARY" >>"$GITHUB_STEP_SUMMARY"
    fi
    exit 0
fi

if [[ ${#UNSIGNED[@]} -eq 0 ]]; then
    exit 0
fi

: "${ARTIFACT_SIGNING_ENDPOINT:?ARTIFACT_SIGNING_ENDPOINT is not set}"
: "${ARTIFACT_SIGNING_ACCOUNT:?ARTIFACT_SIGNING_ACCOUNT is not set}"
: "${ARTIFACT_SIGNING_PROFILE:?ARTIFACT_SIGNING_PROFILE is not set}"

CLIENT_VERSION=1.0.151
CLIENT_SHA256=35375a4bc4e1102da729fc3d8d9925f774c3baae6b8b7ff6398d948ca9ab0d8a
CACHE=${ARTIFACT_SIGNING_CACHE:-${RUNNER_TEMP:-$HOME/.cache}/neon-player-artifact-signing}
CLIENT_DIR="$CACHE/client-$CLIENT_VERSION"
DLIB="$CLIENT_DIR/bin/x64/Azure.CodeSigning.Dlib.dll"
METADATA="$CACHE/metadata.json"

if [[ ! -f "$DLIB" ]]; then
    echo "Downloading Microsoft.ArtifactSigning.Client $CLIENT_VERSION"
    mkdir -p "$CACHE"
    PACKAGE="$CACHE/client-$CLIENT_VERSION.nupkg"
    curl -sSfL -o "$(cygpath -w "$PACKAGE")" \
        "https://api.nuget.org/v3-flatcontainer/microsoft.artifactsigning.client/$CLIENT_VERSION/microsoft.artifactsigning.client.$CLIENT_VERSION.nupkg"
    echo "$CLIENT_SHA256  $PACKAGE" | sha256sum --check --status
    rm -rf "$CLIENT_DIR"
    unzip -q "$PACKAGE" -d "$CLIENT_DIR"
fi

if [[ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ]]; then
    : "${AZURE_CLIENT_ID:?AZURE_CLIENT_ID is not set}"
    : "${AZURE_TENANT_ID:?AZURE_TENANT_ID is not set}"
    CREDENTIAL=WorkloadIdentityCredential
    TOKEN_FILE="$CACHE/github-oidc-token"
    export AZURE_FEDERATED_TOKEN_FILE
    AZURE_FEDERATED_TOKEN_FILE=$(cygpath -w "$TOKEN_FILE")
else
    CREDENTIAL=AzureCliCredential
fi

# Restrict DefaultAzureCredential to the one credential we use, so it neither
# probes the runner's managed identity nor picks up an unrelated local login.
EXCLUDED=""
for credential in EnvironmentCredential WorkloadIdentityCredential ManagedIdentityCredential \
    SharedTokenCacheCredential VisualStudioCredential VisualStudioCodeCredential \
    AzureCliCredential AzurePowerShellCredential AzureDeveloperCliCredential \
    InteractiveBrowserCredential; do
    if [[ "$credential" != "$CREDENTIAL" ]]; then
        EXCLUDED+="${EXCLUDED:+, }\"$credential\""
    fi
done

cat >"$METADATA" <<EOF
{
  "Endpoint": "$ARTIFACT_SIGNING_ENDPOINT",
  "CodeSigningAccountName": "$ARTIFACT_SIGNING_ACCOUNT",
  "CertificateProfileName": "$ARTIFACT_SIGNING_PROFILE",
  "ExcludeCredentials": [$EXCLUDED]
}
EOF

refresh_github_token() {
    if [[ -n "${TOKEN_FILE:-}" ]]; then
        curl -sSf -H "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
            "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=api://AzureADTokenExchange" |
            sed -E 's/.*"value":"([^"]+)".*/\1/' >"$TOKEN_FILE"
    fi
}

BATCH_SIZE=50
for ((i = 0; i < ${#UNSIGNED[@]}; i += BATCH_SIZE)); do
    refresh_github_token
    signtool sign /v /fd SHA256 \
        /tr http://timestamp.acs.microsoft.com /td SHA256 \
        /dlib "$(cygpath -w "$DLIB")" /dmdf "$(cygpath -w "$METADATA")" \
        "${UNSIGNED[@]:i:BATCH_SIZE}"
done

for file in "${UNSIGNED[@]}"; do
    signtool verify /pa /q "$file" >/dev/null
done
echo "Signed and verified ${#UNSIGNED[@]} file(s)"
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    echo "Windows signing: signed ${#UNSIGNED[@]} file(s)" >>"$GITHUB_STEP_SUMMARY"
fi
