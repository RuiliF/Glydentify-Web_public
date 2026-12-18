#!/usr/bin/env bash
# Start the Glydentify web backend.
#
# Reads configuration from .env (see .env.example) and checks it before handing
# off to uvicorn, so a misconfigured checkout fails here with a readable message
# instead of deep inside an import.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$REPO_ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env"
    set +a
else
    echo "warning: no .env found; relying on the ambient environment." >&2
    echo "         cp .env.example .env and fill in the paths." >&2
fi

# Defaults are resolved after .env is sourced, so settings there take effect.
# An already-exported value still wins, which is what makes one-off overrides
# like `GLYDENTIFY_PORT=8011 scripts/start_backend.sh` work.
HOST="${GLYDENTIFY_HOST:-127.0.0.1}"
PORT="${GLYDENTIFY_PORT:-8000}"

fail() { echo "error: $*" >&2; exit 1; }

# The backend imports the model in-process, so it needs an environment carrying
# Glydentify's dependencies (torch, esm, transformers, biopython) as well as
# fastapi/uvicorn/python-multipart. See README.
PYTHON_BIN=python
if [[ -n "${GLYDENTIFY_VENV:-}" ]]; then
    [[ -x "$GLYDENTIFY_VENV/bin/python" ]] \
        || fail "GLYDENTIFY_VENV=$GLYDENTIFY_VENV has no executable bin/python"
    PYTHON_BIN="$GLYDENTIFY_VENV/bin/python"
    export PATH="$GLYDENTIFY_VENV/bin:$PATH"
fi

[[ -n "${GLYDENTIFY_MODEL_ROOT:-}" ]] \
    || fail "GLYDENTIFY_MODEL_ROOT is not set; point it at your Glydentify checkout."
[[ -d "$GLYDENTIFY_MODEL_ROOT" ]] \
    || fail "GLYDENTIFY_MODEL_ROOT=$GLYDENTIFY_MODEL_ROOT is not a directory."
[[ -d "$GLYDENTIFY_MODEL_ROOT/src" ]] \
    || fail "$GLYDENTIFY_MODEL_ROOT has no src/ — is it really the Glydentify repo?"

# The evidence agent ships in agent/; RAG_GLYDENTIFY_ROOT only overrides that.
export RAG_GLYDENTIFY_ROOT="${RAG_GLYDENTIFY_ROOT:-$REPO_ROOT/agent}"
[[ -f "$RAG_GLYDENTIFY_ROOT/runner.py" ]] \
    || fail "$RAG_GLYDENTIFY_ROOT has no runner.py — is it really the evidence agent directory?"

RAG_PYTHON="${RAG_GLYDENTIFY_PYTHON:-$RAG_GLYDENTIFY_ROOT/.venv/bin/python}"
[[ -x "$RAG_PYTHON" ]] \
    || fail "agent interpreter $RAG_PYTHON is missing or not executable. Create agent/.venv (see README) or set RAG_GLYDENTIFY_PYTHON."

# Warn rather than fail: the databases are only needed once an evidence
# verification runs, so prediction is still usable without them.
RAG_DB_PATH="${RAG_DB_DIR:-$RAG_GLYDENTIFY_ROOT/db}"
if [[ ! -d "$RAG_DB_PATH" ]]; then
    echo "warning: $RAG_DB_PATH is missing." >&2
    echo "         Evidence verification will fail until you run scripts/setup_db.sh." >&2
fi

exec "$PYTHON_BIN" -m uvicorn app.main:app --app-dir "$REPO_ROOT/backend" --host "$HOST" --port "$PORT" "$@"
