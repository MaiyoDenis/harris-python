#!/usr/bin/env bash
# Run this project using the local virtual environment.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$ROOT_DIR/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "Error: Python executable not found in $ROOT_DIR/.venv/bin/python"
  echo "Please create the virtual environment or install dependencies first."
  exit 1
fi

exec "$PYTHON" "$ROOT_DIR/main.py" "$@"
