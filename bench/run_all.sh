#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -x "${REPO_ROOT}/.venv/Scripts/python.exe" ]; then
  PY="${REPO_ROOT}/.venv/Scripts/python.exe"
elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi

echo "Using Python: ${PY}"
"${PY}" "${SCRIPT_DIR}/make_synthetic_clips.py"
"${PY}" "${SCRIPT_DIR}/benchmark.py"
"${PY}" "${SCRIPT_DIR}/accuracy.py"
echo "Done. Raw JSON outputs in bench/raw/."
