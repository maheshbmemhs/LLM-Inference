#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage.sh
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
if ! mountpoint -q '/media/mahesh/New Volume'; then
  printf '%s\n' 'External volume must be mounted.' >&2
  exit 1
fi
mkdir -p "$TMPDIR" "$MODELS_DIR" "$HF_HOME/ai-inference-gpu"
# uv is installed in the existing external development environment.
uv_bin="$HF_HOME/ai-inference-dev/venv/bin/uv"
if [ ! -x "$uv_bin" ]; then
  printf '%s\n' 'Install uv in the external development environment first.' >&2
  exit 1
fi
if [ ! -x "$HF_HOME/ai-inference-gpu/venv/bin/python" ]; then
  "$uv_bin" venv --python /usr/bin/python3.12 "$HF_HOME/ai-inference-gpu/venv"
fi
"$uv_bin" pip install --python "$HF_HOME/ai-inference-gpu/venv/bin/python" -r config/requirements-gpu.lock.txt
"$HF_HOME/ai-inference-gpu/venv/bin/python" -m scripts.download_model
