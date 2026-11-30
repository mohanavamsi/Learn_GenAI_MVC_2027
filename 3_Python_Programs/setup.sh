#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# MVC - Learning Generative AI in 30 Sessions : macOS / Linux setup
#
#   bash setup.sh          basic install (a few minutes)
#   bash setup.sh --full   everything (10-20 minutes)
# ---------------------------------------------------------------------------
set -e
cd "$(dirname "$0")"                                   # always work inside the 3_Python_Programs folder

fail() { echo; echo "[PROBLEM] $1"; echo "See GETTING_STARTED.md, section 'Common problems'."; exit 1; }

echo "Step 1/4: looking for Python..."
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; exit(0 if sys.version_info >= (3, 10) else 1)'; then PY="$c"; break; fi
done
[ -n "$PY" ] || fail "Python 3.10 or newer was not found. Install Python 3.12 from https://www.python.org/downloads/ (macOS) or your package manager (Linux)."
echo "  Found $($PY --version)"

echo "Step 2/4: creating the course environment (.venv)..."
[ -x .venv/bin/python ] || "$PY" -m venv .venv || fail "Could not create .venv (on Ubuntu: sudo apt install python3-venv)."

REQS=requirements-basic.txt; [ "$1" = "--full" ] && REQS=requirements.txt
echo "Step 3/4: installing packages from $REQS (please wait)..."
./.venv/bin/python -m pip install --upgrade pip --quiet
./.venv/bin/python -m pip install -r "$REQS" || fail "Package installation failed. Check your internet connection and try again."

echo "Step 4/4: preparing your .env file..."
if [ ! -f .env ]; then cp .env.example .env; echo "  Created .env - open it and paste your API keys (GETTING_STARTED.md, step 5)."
else echo "  .env already exists - kept your keys."; fi

echo
echo "Setup finished! Next:"
echo "  1. Activate the environment:   source .venv/bin/activate"
echo "  2. Check everything:           python check_setup.py"
[ "$REQS" = requirements.txt ] || echo "  (Later sessions: run  bash setup.sh --full)"
