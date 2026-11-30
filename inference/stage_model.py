"""GPU pod init-container checkpoint fetch into explicitly mounted external storage."""
import os
import shutil

from .settings import MODELS_DIR, CACHE_DIR, catalog, model_path


def main():
    model = catalog()[os.environ["MODEL_ID"]]
    destination = model_path(model)
    marker = destination / ".checkpoint-complete"
    if marker.exists() and marker.read_text().strip() == model["revision"]:
        return
    for path in (MODELS_DIR, CACHE_DIR):
        if not path.is_dir() or not os.path.ismount(path):
            raise RuntimeError(f"{path} must be a mounted external volume; refusing container-layer downloads")
        if shutil.disk_usage(path).free < 10 * 1024**3:
            raise RuntimeError(f"Insufficient free space on {path}")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=model["repository"], revision=model["revision"],
                      local_dir=str(destination), cache_dir=str(CACHE_DIR / "hub"),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    marker.write_text(model["revision"] + "\n")


if __name__ == "__main__":
    main()
