#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage.sh
if ! mountpoint -q '/media/mahesh/New Volume'; then
  printf '%s\n' 'External volume is not mounted; refusing to start.' >&2
  exit 1
fi
mkdir -p "$TMPDIR"
exec "$HF_HOME/ai-inference-gpu/venv/bin/python" scripts/dev.py "$@"
