#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_dir"
source scripts/storage.sh
python3 scripts/preflight.py --docker
mkdir -p "$HF_HOME/build" "$TMPDIR"
vllm_source="$HF_HOME/build/vllm-6d779a4"
if [ ! -d "$vllm_source/.git" ]; then
  git init "$vllm_source"
  git -C "$vllm_source" remote add origin https://github.com/vllm-project/vllm.git
fi
git -C "$vllm_source" fetch --depth=1 origin 6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5
git -C "$vllm_source" checkout --detach FETCH_HEAD
docker build -f "$vllm_source/docker/Dockerfile" --target vllm-openai \
  --build-arg VLLM_IMAGE_TAG=inference-vllm:6d779a4 -t vllm-pinned:6d779a4 "$vllm_source"
docker build -f Dockerfile -t inference-observatory:0.1.0 .
docker build -f Dockerfile.mooncake -t inference-vllm-mooncake:0.1.0 .
docker build -f Dockerfile.gateway-gpu -t inference-gateway-gpu:0.1.0 .
