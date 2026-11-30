import json
import os
from pathlib import Path

MODELS_DIR = Path(os.getenv("MODELS_DIR", "/media/mahesh/New Volume/models"))
CACHE_DIR = Path(os.getenv("HF_HOME", "/media/mahesh/New Volume/huggingface-cache"))


def configure_caches():
    # Must run before importing Hugging Face libraries. Never fall back to ~/.cache.
    os.environ.setdefault("HF_HOME", str(CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(CACHE_DIR / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(CACHE_DIR / "datasets"))
    os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR / "xdg"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(CACHE_DIR / "triton"))
    os.environ.setdefault("VLLM_CACHE_ROOT", str(CACHE_DIR / "vllm"))
    os.environ.setdefault("CUDA_CACHE_PATH", str(CACHE_DIR / "cuda"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE_DIR / "torchinductor"))


def catalog():
    path = os.getenv("MODEL_CATALOG", "config/models.json")
    models = {m["id"]: m for m in json.loads(Path(path).read_text())["models"]}
    # Optional deployment-wide hardware profile override.
    # Real multi-model deployments should set each model's own profile in the catalog.
    for model in models.values():
        if os.getenv("GPU_PROFILE_OVERRIDE"):
            model["profiles"] = [os.environ["GPU_PROFILE_OVERRIDE"]]
        if os.getenv("CALIBRATION_PATH"):
            model["calibration"] = os.environ["CALIBRATION_PATH"]
    return models


def model_path(model):
    return MODELS_DIR / model["repository"].replace("/", "--") / model["revision"]


configure_caches()
