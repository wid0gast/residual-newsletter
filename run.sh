#!/usr/bin/env bash
# Build this week's issue from live sources on your own machine. Results go to live/, so nothing in data/ changes.
#   bash run.sh              uses OPENROUTER_API_KEY from .env if it is there, and works without it
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# A .venv copied from another machine does not work here.
if [ -d .venv ] && ! .venv/bin/python -c "" >/dev/null 2>&1; then rm -rf .venv; fi

if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python -r requirements.lock
else
  py=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then py=$c; break; fi
  done
  if [ -z "$py" ]; then echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/"; exit 1; fi
  [ -d .venv ] || "$py" -m venv .venv
  .venv/bin/python -m pip install -q -r requirements.lock
fi

export RESIDUAL_ISSUES="$PWD/live/issues"
export RESIDUAL_TRACE="$PWD/live/trace"      # every model answer, so none has to be paid for twice
.venv/bin/python -m residual -v build --force "$@" 2>&1 | tee live.log || true
.venv/bin/python -m residual site --out live/site
echo
echo "Open live/site/index.html in a browser. The log is in live.log."
