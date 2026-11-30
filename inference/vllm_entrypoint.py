"""Offline, revision-pinned vLLM launch. No automatic model download."""
import json
import os

from .settings import catalog, model_path


def command():
    models = catalog()
    model = models[os.getenv("MODEL_ID", next(iter(models))) ]
    path = model_path(model)
    if not (path / "config.json").exists():
        raise RuntimeError(f"Model is not staged at {path}; run the explicit download step first")
    kv = {"kv_connector": "RoutingMooncakeConnector", "kv_connector_module_path": "inference.mooncake_bridge",
          "kv_role": "kv_both", "kv_load_failure_policy": "recompute",
          "kv_connector_extra_config": {"cache_prefix": "auto", "lookup_timeout_s": .2, "lookup_rpc_port": 51001}}
    args = ["vllm", "serve", str(path), "--served-model-name", model["id"], "--host", "127.0.0.1", "--port", "8001",
            "--dtype", model["dtype"], "--max-model-len", str(model["context_limit"]),
            "--tensor-parallel-size", "1", "--enable-prefix-caching", "--prefix-caching-hash-algo", "sha256",
            "--enable-prompt-tokens-details", "--disable-log-requests", "--enforce-eager", "--max-num-seqs", "1",
            "--max-num-batched-tokens", "512", "--gpu-memory-utilization", os.getenv("GPU_MEMORY_UTILIZATION", "0.8")]
    if os.getenv("MOONCAKE_ENABLED", "0") == "1":
        args.extend(["--kv-transfer-config", json.dumps(kv)])
    return args


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    args = command()
    os.execvp(args[0], args)
