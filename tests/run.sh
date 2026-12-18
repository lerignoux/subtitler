#!/usr/bin/env bash
# Run every check the repo has: python lint (ruff) + suite (pytest), browser lint
# (eslint) and tests for the ffmpeg.wasm helpers (node --test). CI runs the same four
# commands in two jobs, so this is what a contributor runs before committing.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python3
[ -x "$PY" ] || PY=python3
RUFF=.venv/bin/ruff
[ -x "$RUFF" ] || RUFF=ruff

# the media, pipeline and API tests call ffmpeg for real: without it they skip, and the
# suite says which is which rather than looking broken
command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1 || \
  echo "note: ffmpeg/ffprobe are not on PATH: the media, pipeline and API tests will skip"

echo "== ruff =="
"$RUFF" check subtitler tests tools

echo
echo "== eslint =="
if [ -x node_modules/.bin/eslint ]; then
  node_modules/.bin/eslint .
else
  npm run lint                       # npm ci first: the linter is a devDependency
fi

echo
echo "== pytest =="
"$PY" -m pytest tests -q

echo
echo "== node --test =="
node --test 'tests/**/*.test.mjs'
