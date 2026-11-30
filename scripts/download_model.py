"""Explicit, opt-in model download; never called by local startup or image builds."""
import shutil
from pathlib import Path

from inference.settings import CACHE_DIR, MODELS_DIR, catalog, model_path


def main():
    mount = Path("/media/mahesh/New Volume")
    if not mount.is_mount():
        raise SystemExit("External volume is not mounted; refusing to use the root filesystem.")
    for path in (CACHE_DIR, MODELS_DIR):
        if not path.resolve().is_relative_to(mount.resolve()):
            raise SystemExit(f"Download destination must be on the external volume: {path}")
        path.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path).free < 10 * 1024**3:
            raise SystemExit(f"At least 10 GiB free required at {path}")
    from huggingface_hub import snapshot_download
    for model in catalog().values():
        destination = model_path(model)
        destination.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=model["repository"], revision=model["revision"],
                          local_dir=str(destination), cache_dir=str(CACHE_DIR / "hub"),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        (destination / ".checkpoint-complete").write_text(model["revision"] + "\n")
        print(destination)


if __name__ == "__main__":
    main()
