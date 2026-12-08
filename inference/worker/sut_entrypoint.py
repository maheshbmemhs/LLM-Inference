"""Run the vLLM engine and its worker API in a single restartable container."""

import os
import signal
import subprocess
import sys
import time

from ..settings import catalog, model_path


def main():
    model = next(iter(catalog().values()))
    path = model_path(model)
    if not (path / ".checkpoint-complete").is_file() or (
        path / ".checkpoint-complete"
    ).read_text().strip() != model["revision"]:
        raise SystemExit(f"Model revision is not staged at {path}")
    commands = [
        ["vllm", "serve", str(path), "--served-model-name", model["id"],
         "--host", "127.0.0.1", "--port", "8001", "--dtype", model["dtype"],
         "--max-model-len", str(model["context_limit"])],
        [sys.executable, "-m", "uvicorn", "inference.worker:app",
         "--host", "0.0.0.0", "--port", "8100", "--http", "h11"],
    ]
    if model.get("text_only"):
        commands[0].append("--language-model-only")
    if model.get("gpu_memory_utilization") is not None:
        commands[0].extend(["--gpu-memory-utilization", str(model["gpu_memory_utilization"])])
    if model.get("enforce_eager"):
        commands[0].append("--enforce-eager")
    processes = []

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for command in commands:
            processes.append(subprocess.Popen(command))
        while all(process.poll() is None for process in processes):
            time.sleep(.2)
        failed = next(process for process in processes if process.poll() is not None)
        raise SystemExit(f"Worker subprocess exited with status {failed.returncode}")
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
