#!/usr/bin/env bash
# Download, verify, and extract ImageNet-C weather into ROOT (default: data): data/download.sh [ROOT]
set -euo pipefail

ROOT="${1:-data}"
URL="https://zenodo.org/records/2235448/files/weather.tar?download=1"
MD5="33ffea4db4d93fe4a428c40a6ce0c25d"
ARCHIVE="$ROOT/weather.tar"

mkdir -p "$ROOT"
curl --location --fail --retry 10 --retry-all-errors --continue-at - --output "$ARCHIVE" "$URL"
echo "$MD5  $ARCHIVE" | md5sum --check --quiet || { echo "checksum mismatch; delete $ARCHIVE and retry" >&2; exit 1; }
tar --extract --file "$ARCHIVE" --directory "$ROOT" --no-same-owner
rm "$ARCHIVE"
echo "ImageNet-C weather ready in $ROOT"
