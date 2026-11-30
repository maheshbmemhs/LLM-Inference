#!/usr/bin/env bash
# Source this before any model/build operation. Paths with spaces must stay quoted.
export MODELS_DIR="${MODELS_DIR:-/media/mahesh/New Volume/models}"
export HF_HOME="${HF_HOME:-/media/mahesh/New Volume/huggingface-cache}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$HF_HOME/xdg"
export TORCH_HOME="$HF_HOME/torch"
export TRITON_CACHE_DIR="$HF_HOME/triton"
export VLLM_CACHE_ROOT="$HF_HOME/vllm"
export CUDA_CACHE_PATH="$HF_HOME/cuda"
export TORCHINDUCTOR_CACHE_DIR="$HF_HOME/torchinductor"
export UV_CACHE_DIR="$HF_HOME/uv"
export PIP_CACHE_DIR="$HF_HOME/pip"
export TMPDIR="$HF_HOME/tmp"
export HF_HUB_DISABLE_TELEMETRY=1
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
