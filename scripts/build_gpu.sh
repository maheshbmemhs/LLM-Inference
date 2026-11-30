#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage.sh
python3 scripts/preflight.py --docker
docker build -f Dockerfile -t inference-observatory:0.1.0 .
docker build -f Dockerfile.gpu -t inference-vllm:0.1.0 .
docker build -f Dockerfile.gateway-gpu -t inference-gateway-gpu:0.1.0 .
