#!/usr/bin/env bash
# Vendor ffmpeg.wasm (browser build) into web/vendor/ffmpeg/.
# Served by the API so the app works offline, no CDN needed.
set -euo pipefail

FFMPEG_VERSION=0.12.10
UTIL_VERSION=0.12.1
CORE_VERSION=0.12.6

DEST="$(cd "$(dirname "$0")/.." && pwd)/web/vendor/ffmpeg"

fetch() { # name version
  local name=$1 version=$2
  echo "==> @ffmpeg/$name $version"
  curl -fsSL "https://registry.npmjs.org/@ffmpeg/$name/-/$name-$version.tgz" \
    | tar xz --strip-components=1 -C "$DEST/$name" "package/dist/esm"
}

mkdir -p "$DEST/ffmpeg" "$DEST/util" "$DEST/core"
fetch ffmpeg "$FFMPEG_VERSION"
fetch util "$UTIL_VERSION"
fetch core "$CORE_VERSION"

echo "==> done: $(du -sh "$DEST" | cut -f1) in $DEST"
