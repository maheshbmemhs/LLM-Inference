# Command reference

Run repository commands from the repository root unless a section says otherwise. The local GPU scripts in this repository expect Linux and an external volume mounted at `/media/mahesh/New Volume`; they do not run unchanged on macOS. GPU, Kubernetes, and contract deployments require the hardware and tools described below.

## Local GPU application

On the configured Linux GPU machine, install the pinned environment and model once:

```bash
bash scripts/setup_local_gpu.sh
```

This requires `uv` at `$HF_HOME/ai-inference-dev/venv/bin/uv`, Python 3.12 at `/usr/bin/python3.12`, the mounted external volume, and at least 10 GiB free for model downloads. It installs the locked GPU dependencies and stages the configured model outside the repository.

Start the application:

```bash
bash scripts/run_local.sh
```

Open the UI at <http://127.0.0.1:8501>, the gateway API docs at <http://127.0.0.1:8000/docs>, or press Ctrl+C to stop the services. This launcher uses the real GPU model and refuses to start if the external volume is not mounted.

## Development modes

Install the base project and test dependencies into the active Python environment:

```bash
python -m pip install -e ".[test]"
```

Run synthetic development without a GPU or downloaded model:

```bash
python scripts/dev.py --simulation
```

Run CPU development with the pinned Qwen3.5-2B model:

```bash
python -m pip install . -r config/requirements-cpu.txt
python scripts/dev.py --cpu
```

CPU mode requires the exact model snapshot and `.checkpoint-complete` revision marker under `$MODELS_DIR`; see the setup notes in the main README. It is development-only, not a measured benchmark. Both modes show the UI at port 8501 and the API at port 8000. Press Ctrl+C to stop.

For authenticated local API state, initialize the SQLite database before starting services:

```bash
export INFERENCE_DB_PATH="$PWD/data/inference.db"
export GATEWAY_ADMIN_API_KEY="replace-with-a-local-secret"
alembic upgrade head
```

Keep the admin key private. The SQLite database is local state, not shared multi-gateway storage.

For VS Code notebook support, install the optional kernel dependency into the active environment:

```bash
python -m pip install -e ".[notebook]"
```

## API examples

With the application running, list the configured models:

```bash
curl http://127.0.0.1:8000/v1/models
```

Send a streaming inference request:

```bash
curl -N http://127.0.0.1:8000/v1/infer \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen2.5-1.5B-Instruct","prompt":"Explain distributed systems","max_tokens":80,"slo":{"ttft_ms":500,"tpot_ms":50}}'
```

Useful local endpoints:

| Purpose | URL |
|---|---|
| Streamlit UI | `http://127.0.0.1:8501` |
| Gateway API docs | `http://127.0.0.1:8000/docs` |
| Gateway health | `http://127.0.0.1:8000/health` |
| Controller health | `http://127.0.0.1:8200/health` |
| Models | `http://127.0.0.1:8000/v1/models` |
| Dashboard data | `http://127.0.0.1:8000/v1/dashboard` |
| Prometheus metrics | `http://127.0.0.1:8000/metrics` |

Authenticated features use `Authorization: Bearer <api_key>`. Do not put keys in source code, logs, or shared command history.

## Tests and live checks

Run the automated test suite:

```bash
python -m pytest -q
```

With the local application already running, check live HTTP services and streaming:

```bash
python -m scripts.smoke
```

Against a running real GPU backend, verify inference, cancellation (when `INFERENCE_API_KEYS` is configured), and local prefix-cache reuse:

```bash
python -m scripts.verify_real
```

Exercise the Streamlit UI against the running real GPU backend:

```bash
python -m scripts.verify_ui_live
```

These live checks are not substitutes for the automated test suite. `verify_real` and `verify_ui_live` require the real GPU application; they do not validate simulation mode.

## Calibration and load testing

Run the isolated local GPU benchmark only when no other inference traffic is running:

```bash
python -m scripts.benchmark_local
```

It measures cold-prefill timings and writes `config/calibration-local.json`. Restart the application after updating calibration. For help with benchmark options:

```bash
python -m scripts.benchmark_local --help
```

Replay a load against the running gateway; tune the request and concurrency counts as needed:

```bash
python scripts/load_test.py --url http://127.0.0.1:8000 \
  --requests 20 --concurrency 6 --tokens 30 --output load-results.json
```

The output file is optional. For other options:

```bash
python scripts/load_test.py --help
```

Aggregate previously collected calibration samples from JSONL. Supply the profile and exact model revision represented by every row:

```bash
python scripts/calibrate.py samples.jsonl \
  --profile '<gpu-profile>' \
  --model-revision '<model-revision>' \
  --output config/calibration-local.json
```

## Contract deployment with `./sut`

The contract deployment builds Docker images and starts one worker for each selected GPU. Before starting it, stage the pinned Qwen3.5-9B snapshot under `$SUT_MODELS_DIR/Qwen--Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a`, with `.checkpoint-complete` containing that revision. Set the GPU type and a Qwen3.5-compatible, exact-version vLLM image:

```bash
export SUT_GPU_TYPE='<agreed GPU model>'
export SUT_VLLM_IMAGE='<Qwen3.5-compatible vLLM image and exact version>'
export SUT_MODELS_DIR='<absolute path to staged model directory>'
```

Start on GPU indices 0 and 1, inspect the operations-interface description, then stop:

```bash
./sut up --gpu-ids 0,1
./sut describe
./sut down
```

`describe` includes the generated admin API key; treat its output as a secret. `up` refuses to overwrite an existing deployment or state volume. `down` removes this checkout's containers, network, and state volume, including its SQLite database; it does not delete the externally staged model files. Do not use it if that state must be kept. The deployment and hardware recovery paths are experimental and have not been validated with Docker or NVIDIA hardware.

## Docker and Kubernetes

Check required tools and external-volume free space:

```bash
python3 scripts/preflight.py
```

Before building images, verify Docker stores its data on the external volume:

```bash
python3 scripts/preflight.py --docker
```

Build the standard application and GPU images:

```bash
bash scripts/build_gpu.sh
```

Build and deploy a local simulation cluster (requires kind, kubectl, Helm, Docker, and external model/cache directories):

```bash
source scripts/storage.sh
mkdir -p "$MODELS_DIR" "$HF_HOME" "$TMPDIR"
python scripts/preflight.py --docker
docker build -t inference-observatory:0.1.0 .
kind create cluster --name inference --image kindest/node:v1.32.2 --config deploy/kind/config.yaml
kind load docker-image inference-observatory:0.1.0 --name inference
helm upgrade --install inference deploy/chart -n inference --create-namespace \
  -f deploy/chart/values-local.yaml --set ingress.enabled=false
kubectl -n inference port-forward service/inference-ui 8501:8501
```

This profile uses synthetic workers. Use a separate terminal for port-forwarding; Ctrl+C there stops only the forwarding process. To see the services exposed by the chart:

```bash
kubectl -n inference get services
```

For an ordinary GPU cluster, deploy the GPU chart after preparing compatible GPU nodes, images, and model files:

```bash
helm upgrade --install inference deploy/chart -n inference --create-namespace \
  -f deploy/chart/values-gpu.yaml --set ingress.enabled=false
```

Kubernetes GPU deployment requires NVIDIA GPU support in the cluster; a standard kind cluster does not provide it. See [Kubernetes deployment details](kubernetes.md) before deploying.

Remove the Helm release when finished. To also destroy the local kind cluster and all resources in it:

```bash
helm uninstall inference -n inference
kind delete cluster --name inference
```

The optional Mooncake build is experimental, heavyweight, and not enabled by the local GPU runtime:

```bash
bash scripts/build_mooncake.sh
```

## Acceptance tests

The separate shared acceptance harness can be run after starting the system with `./sut up`:

```bash
cd distsys-lab-shared-main/acceptance
uv run --with-requirements requirements.txt pytest --sut-dir="$(cd ../.. && pwd)"
```

For the fault tests, use `-m faults`; to run only the normal-operation tier, use `-m "not faults"`. Add `--max-tokens=N` to adjust generated output size. Consult the harness [acceptance README](../distsys-lab-shared-main/acceptance/README.md) for all options and the requirements for measured runs. The shared harness itself is not included in the system deployment.
