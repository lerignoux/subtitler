#!/usr/bin/env bash
# Run every test suite: python (pytest) + browser helpers and ffmpeg.wasm (node --test).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python3
[ -x "$PY" ] || PY=python3

echo "== pytest =="
"$PY" -m pytest tests -q

echo
echo "== node --test =="
(cd app && node --test 'tests/**/*.test.mjs')
