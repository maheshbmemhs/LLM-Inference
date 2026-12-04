"""Run real single-GPU inference by default; simulation is explicit and separate."""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--simulation', action='store_true', help='Use synthetic workers; no GPU/model required')
    modes.add_argument('--cpu', action='store_true', help='Use the pinned Qwen3.5-2B CPU development model')
    args = parser.parse_args()
    mode = 'simulation' if args.simulation else 'cpu' if args.cpu else 'gpu'
    env = {**os.environ, "INFERENCE_MODE": mode, "PYTHONUNBUFFERED": "1",
           "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    env['MODEL_CATALOG'] = ('config/models-simulation.json' if args.simulation else
                            'config/models-contract-cpu.json' if args.cpu else 'config/models.json')
    env['WORKER_ENDPOINTS'] = ','.join(f'http://127.0.0.1:{p}' for p in (range(8101,8105) if args.simulation else [8101]))
    commands = []
    if args.cpu:
        missing = [package for package in ('torch', 'transformers')
                   if __import__('importlib.util').util.find_spec(package) is None]
        if missing:
            raise SystemExit('CPU dependencies missing; install config/requirements-cpu.txt in a separate environment.')
    elif not args.simulation:
        if __import__('importlib.util').util.find_spec('vllm') is None:
            raise SystemExit('vLLM is missing. Use scripts/run_local.sh or the external GPU environment. Simulation requires --simulation.')
        commands.append([sys.executable, '-m', 'inference.vllm_entrypoint'])
    commands.extend([[sys.executable, "-m", "uvicorn", "inference.worker:app", "--port", str(port), "--log-level", "warning"] for port in (range(8101, 8105) if args.simulation else [8101])])
    commands.extend([[sys.executable, "-m", "uvicorn", "inference.controller:app", "--port", "8200", "--log-level", "warning"],
                     [sys.executable, "-m", "uvicorn", "inference.gateway:app", "--port", "8000", "--log-level", "warning"],
                     [sys.executable, "-m", "streamlit", "run", "ui/app.py", "--server.address", "127.0.0.1",
                      "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false"]])
    processes = []
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    print(f"{mode.upper()} UI: http://127.0.0.1:8501 | API: http://127.0.0.1:8000", flush=True)
    try:
        for command in commands:
            processes.append(subprocess.Popen(command, env=env))
        while all(p.poll() is None for p in processes):
            time.sleep(.5)
        failed = next(p for p in processes if p.poll() is not None)
        raise SystemExit(f'A service exited with status {failed.returncode}; shutting down the remaining services.')
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
