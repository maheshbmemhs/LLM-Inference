# Kubernetes deployment

The host launcher is the lowest-disk option. Docker/kind images require separate storage; `python scripts/preflight.py --docker` refuses builds unless Docker's data root is on the external volume. This project does not reconfigure the Docker daemon.

## Simulation cluster

Install kind, kubectl, and Helm, and create external model/cache directories before binding them into kind:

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

This profile uses synthetic workers. The controller creates worker Pods dynamically; it does not emulate physical GPUs. Port-forward gateway port 8000 for CLI tests.

## Ordinary GPU cluster

Use a Kubernetes node with NVIDIA drivers, container runtime GPU support, and the NVIDIA device plugin exposing `nvidia.com/gpu`. A standard kind cluster does not automatically provide these. No DAS operator, MIG resources, or namespace mutation labels are needed.

Build/push or load application images with `bash scripts/build_gpu.sh`, then:

```bash
helm upgrade --install inference deploy/chart -n inference --create-namespace \
  -f deploy/chart/values-gpu.yaml --set ingress.enabled=false
```

Each worker Pod contains a checkpoint init container, adapter, and vLLM container requesting **one whole `nvidia.com/gpu`**. The laptop catalog limits replicas to one. Additional GPU capacity requires suitable nodes and model-specific catalog bounds/calibration; time-sharing does not create more physical capacity.

Every eligible node needs the configured external model/cache paths. The gateway also needs the staged tokenizer. Host paths use `Directory` to avoid silently creating directories on a full root disk. A soft checkpoint locality preference can be enabled by labeling a node after the exact snapshot is complete:

```bash
kubectl label node YOUR_NODE inference.local/qwen-checkpoint=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

The Kubernetes scheduler/device plugin owns GPU allocation. Pending allocations appear in the dashboard and count toward desired capacity. Draining removes a worker from routing before it is deleted. No live GPU resizing or node provisioning is implemented.

## UI and monitoring

Install an Ingress controller and enable the supplied Ingress for a single origin: `/` serves Streamlit including WebSockets, `/v1` serves the gateway, and proxy buffering is disabled. Without Ingress, use port-forwarding.

Prometheus and Grafana are enabled by default; disable with `--set monitoring.enabled=false` for a smaller deployment. Grafana is internal; port-forward 3000 to inspect its Prometheus datasource. Monitoring storage is ephemeral. These manifests are render-tested; a live Kubernetes GPU rollout remains a separate acceptance step.
