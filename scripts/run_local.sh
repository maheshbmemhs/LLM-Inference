#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage.sh
if ! mountpoint -q '/media/mahesh/New Volume'; then
  printf '%s\n' 'External volume is not mounted; refusing to start.' >&2
  exit 1
fi
mkdir -p "$TMPDIR"
python_bin="$HF_HOME/ai-inference-gpu/venv/bin/python"
export INFERENCE_DB_PATH="${INFERENCE_DB_PATH:-$PWD/data/inference.db}"
mkdir -p "$(dirname "$INFERENCE_DB_PATH")"
if [[ -z "${GATEWAY_ADMIN_API_KEY:-}" ]]; then
  admin_key_file="$PWD/data/admin.key"
  if [[ ! -s "$admin_key_file" ]]; then
    umask 077
    "$python_bin" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$admin_key_file"
  fi
  chmod 600 "$admin_key_file"
  export GATEWAY_ADMIN_API_KEY="$(<"$admin_key_file")"
fi
"$python_bin" -m alembic upgrade head
exec "$python_bin" scripts/dev.py "$@"
