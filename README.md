# Inference Observatory

SLO-aware inference with a **Streamlit playground and dashboard**, Python gateway/controller/worker services, and optional Kubernetes deployment. The local launcher runs real `Qwen/Qwen2.5-1.5B-Instruct` inference through vLLM on a whole NVIDIA GPU. **DAS and MIG are not required.**

## Start on this laptop

```bash
cd /home/mahesh/Desktop/courses/DS/ai_inference
bash scripts/run_local.sh
```

Open **http://127.0.0.1:8501**. API documentation: http://127.0.0.1:8000/docs. Wait for the dashboard to show one ready replica; first startup loads the model. Ctrl+C stops the services.

The RTX 3050 6GB configuration uses FP16, a 2,048-token total context, at most 2,000 output tokens, and one active inference request. A 2,000-token output fits only when the tokenized prompt, including its chat template, uses at most 48 tokens. Additional requests wait in the gateway's EDF queue. One physical GPU means one real replica: the controller reports capacity pressure rather than inventing additional GPU capacity. The catalog and control plane retain support for additional models and GPU nodes.

This laptop configuration is separate from the shared System Contract v0.2 target. Measured runs must use the agreed Qwen3.5-9B or Qwen3.5-27B revision, tokenizer, dtype, and cloud GPU type. The contract's Qwen3.5-2B revision is development-only; the current local Qwen2.5 catalog and synthetic simulation are not evidence of contract or GPU conformance.

The selected measured model is `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`; the cloud GPU model remains undecided. The separate `config/models-contract-gpu.json` records that choice but is not a validated deployment: the existing vLLM 0.10.2 setup predates Qwen3.5 support, and its calibration is synthetic. Do not use it for measurements.

For CPU development only, `config/models-contract-cpu.json` pins `Qwen/Qwen3.5-2B` at `15852e8c16360a2fea060d615a32b45270f8a8fc`. In a separate environment install `pip install . -r config/requirements-cpu.txt`, stage that exact snapshot under `$MODELS_DIR/Qwen--Qwen3.5-2B/15852e8c16360a2fea060d615a32b45270f8a8fc` with `.checkpoint-complete` containing the revision, and run `python scripts/dev.py --cpu`. This uses a real CPU model, not simulation; it has not yet been tested with the model weights. CPU inference is not a measured benchmark. Both contract catalogs use synthetic routing estimates, not measured GPU calibration.

### Contract deployment (experimental)

`./sut` starts one SQLite-owning gateway/state container, one controller, and one restartable worker container per requested GPU. The database is in a Docker volume, not copied between gateways. `down` removes only resources labeled for this checkout, including its state volume; the externally staged, read-only model files are never deleted. This deployment and its recovery paths have **not** been validated with Docker or NVIDIA hardware.

Before trying it, choose the agreed GPU type and a Qwen3.5-compatible, version-pinned vLLM image; use that same vLLM version for the plain-vLLM baseline. Stage the 9B snapshot at `$SUT_MODELS_DIR/Qwen--Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a` with `.checkpoint-complete` containing that revision.

```bash
export SUT_GPU_TYPE='<agreed GPU model>'
export SUT_VLLM_IMAGE='<Qwen3.5-compatible vLLM image and exact version>'
export SUT_MODELS_DIR='<absolute path to staged model directory>'
./sut up --gpu-ids 0,1
./sut describe
./sut down
```

An existing deployment or state volume is not overwritten by `up`. Workers report actual NVML energy counters when available; unavailable GPU readings are exposed as `NaN`, not synthesized. Request counters and latency histograms are stored in SQLite and locally tested across gateway reconstruction; Docker fault recovery and system-wide hardware metrics remain unverified. The cloud GPU, hardware measurements, compatible vLLM image, and baseline still need agreement and validation.

For a Docker smoke test with the already staged local Qwen2.5-1.5B model, select the local profile instead. It uses `config/models.json` and requires no Qwen3.5 download:

```bash
export SUT_MODEL_PROFILE=local
export SUT_GPU_TYPE=rtx-3050-6gb
export SUT_VLLM_IMAGE='<pinned vLLM image compatible with Qwen2.5>'
export SUT_MODELS_DIR='/media/mahesh/New Volume/models'
./sut up --gpu-ids 0
./sut describe
curl -i http://127.0.0.1:8000/health
```

`./sut` still defaults to the contract Qwen3.5-9B profile when `SUT_MODEL_PROFILE` is unset. The shared acceptance suite pins Qwen3.5 model IDs and tokenizers, so a Qwen2.5 local smoke test does **not** establish contract conformance. Docker image storage must have enough space on the external volume before building images. `./sut down` removes this checkout's contract containers and state volume.

For installation on this machine, `bash scripts/setup_local_gpu.sh` creates a Python 3.12 environment and downloads the pinned model. This is a substantial download. All models, dependencies, caches, and temporary download data use the external volume:

| Data | Location |
|---|---|
| Model snapshots | `/media/mahesh/New Volume/models/<repository>/<revision>` |
| Hugging Face and GPU caches | `/media/mahesh/New Volume/huggingface-cache` |
| GPU Python environment | `/media/mahesh/New Volume/huggingface-cache/ai-inference-gpu/venv` |

The repository slash becomes `--` in the model directory. The launcher requires the external volume. Serving uses local model files offline. Docker image storage is independent: Docker builds are guarded by a preflight requiring its data root on the external volume. The host launcher avoids Docker image storage entirely.

## Behavior

The playground accepts a prompt, model, output limit, temperature, TTFT and TPOT targets, and an optional conversation. Enter a user API key in the sidebar for private history, request details, conversation continuation, and owner-only cancellation. The first authenticated prompt starts a conversation; select a saved conversation to see its turns and continue it, or start a new one. Messages and the current streamed response appear together in a scrollable panel beside the composer, with the selected replica and predicted/observed latency trace. Starting a new conversation clears the draft; changing keys clears the selection, draft, and displayed response. The optional user-creation panel accepts an admin key as a masked input and shows a newly generated user key only after creation. Simulation mode is explicitly labeled synthetic and does not demonstrate model memory. The public overview keeps aggregate metrics, replicas, telemetry freshness, and lifecycle events and adds the signed-in user's paginated request history. Enter the admin key to inspect recent authenticated routing traces, latency charts, and cache estimates.

For context, completed turns are replayed in order; failed, cancelled, and incomplete turns are omitted. If the initial turn fails, its system messages are retained, but its other messages are omitted. The contract supports the system, user, and assistant roles; it does not define a developer role.

Authenticated request cancellation and request-detail access use Bearer API keys stored as hashes in the local SQLite user store. Create users with the admin-only `/v1/org/users` endpoint; the generated key is returned once and can be revoked by deleting its user. Anonymous inference remains available, but anonymous requests cannot be cancelled by ID or read through the request-detail endpoint. Never put API keys in client logs or responses.

Requests enter a bounded EDF queue ordered by `arrival + TTFT target`. Each candidate is a ready model-compatible **replica**, not a node. The router predicts remaining TTFT as queue + cache lookup + transfer + prefill + overhead, adding elapsed gateway time when checking the original target. It selects lowest TTFT among candidates satisfying both targets; otherwise it minimizes the maximum normalized violation. Serving is best effort. Dispatch reserves workload immediately.

Real local inference uses vLLM's GPU-local prefix cache. Distributed Mooncake transfer is **disabled by default and not hardware-validated**; one replica cannot demonstrate cross-replica reuse. The router conservatively treats unobserved cache state as unknown. Optional Mooncake integration is documented in [GPU details](docs/gpu.md).

Reactive scaling samples every five seconds. Three pressure samples request one more replica; 120 seconds of low demand permit draining one. Pending replicas count toward capacity, and stale telemetry prevents scale-down. Real laptop bounds are one replica; the explicit simulation profile has four synthetic worker slots for scaling tests. Kubernetes uses ordinary `nvidia.com/gpu` allocation and checkpoint-locality node preferences.

## Code structure

The diagram's boxes are separate responsibilities inside three running applications. Stable entry points remain `inference.gateway:app`, `inference.controller:app`, and `inference.worker:app`.

| Area | Modules | Responsibility |
|---|---|---|
| Gateway | `gateway/api.py`, `scheduler.py`, `router.py`, `prediction.py` | Request API and streaming, EDF queue, replica choice, TTFT/TPOT estimates |
| Controller | `controller/api.py`, `registry.py`, `autoscaler.py`, `placement.py`, `lifecycle.py` | Demand and events, worker discovery, scaling, checkpoint locality, start/drain/stop |
| Worker | `worker/api.py`, `engine.py`, `telemetry.py` | Readiness and drain API, vLLM streaming, workload metrics |
| Cache and capacity | `cache/simulated.py`, `lookup.py`, `mooncake.py`, `infrastructure/allocation.py` | Synthetic prefix index, optional Mooncake lookup/connector, local or Kubernetes worker creation |

Checkpoint placement is a soft Kubernetes node preference derived from the model revision; Kubernetes still assigns whole GPUs. The top-level `prediction.py`, `allocation.py`, and `mooncake_bridge.py` preserve existing import paths.

## API

```bash
curl -N http://127.0.0.1:8000/v1/infer \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen2.5-1.5B-Instruct","prompt":"Explain distributed systems","max_tokens":80,"slo":{"ttft_ms":500,"tpot_ms":50}}'
```

- `GET /v1/models`: OpenAI-compatible model list. `?details=true` adds context and output limits for the playground.
- `POST /v1/chat/completions`: OpenAI-compatible streaming and non-streaming chat responses. Authenticated requests are persisted and create or continue a conversation; anonymous requests are not persisted. Optional `slo: {ttft_ms, tpot_ms}` targets the EDF router; optional `include_routing_metadata: true` adds routing SSE events for the playground. Ordinary streams keep the contract chunk format.
- `GET /v1/history`: authenticated, user-scoped request history with cursor pagination.
- `GET /v1/conversations`: authenticated, user-scoped conversation list ordered by last accepted turn, newest first, with ID as a tie-breaker. Each item contains `id`, `created_at`, `updated_at`, and `preview` (up to 100 characters of the first prompt, or null). `limit` (default 50, maximum 200) and `before` (the previous page's `next_before` ID) page through `{"items": [...], "next_before": ...}`. Optional `include=<id>` adds a `selected` summary for an owned conversation, even outside the page; an unknown or foreign ID returns 404. Updates between pages can reorder conversations, so return to the newest page to see them.
- `GET /v1/conversations/{id}`: authenticated conversation turns.
- `POST /v1/infer`: legacy SSE metadata, token, completion, and error events. Anonymous requests or user Bearer keys are accepted. Queue saturation returns 429; no available worker within 30 seconds returns 503.
- `GET /v1/dashboard`: public aggregate metrics, replicas, and operational events; no per-request details.
- `GET /v1/admin/dashboard`: admin-key-only recent authenticated routing traces and aggregate dashboard data; no prompts or outputs.
- `GET /v1/requests/{id}`: authenticated owner-only request status and result; anonymous requests are not readable.
- `POST /v1/requests/{id}/cancel`: authenticated owner-only cancellation for active requests. Anonymous requests cannot be cancelled by request ID.
- `/metrics`: Prometheus metrics on gateway, controller, and workers.

To show load-test requests in the admin latency and cache charts, create a user in Streamlit, then provide that user's API key to the load test without putting it on the command line:

```bash
read -rsp 'User API key: ' INFERENCE_LOADTEST_API_KEY; echo
export INFERENCE_LOADTEST_API_KEY
"/media/mahesh/New Volume/huggingface-cache/ai-inference-gpu/venv/bin/python" scripts/load_test.py --requests 12 --concurrency 6 --tokens 100
unset INFERENCE_LOADTEST_API_KEY
```

Enter the admin key in Streamlit's sidebar and open **Overview** while the gateway is still running. The charts use recent in-memory authenticated traces; anonymous load tests and traces from before a gateway restart will not appear there. The aggregate counters include anonymous traffic.
The load test uses a readable distributed-systems scenario: the first half of requests have distinct cold prefixes, while the second half share a prefix and ask different questions to exercise KV reuse. Generated answers are for inspection; the script scores latency and throughput, not answer quality.

### API authentication and state storage

The local development default stores authenticated users, hashed API keys, conversations, and owned inference requests in SQLite at `data/inference.db`; `INFERENCE_DB_PATH` changes that path. `INFERENCE_DATABASE_URL`, if set, must use `sqlite+aiosqlite`. SQLite uses WAL and a busy timeout, but this alone does not provide the required shared state service or cross-gateway fault recovery; those are not yet implemented or validated. `scripts/run_local.sh` applies the migrations before startup. Set `GATEWAY_ADMIN_API_KEY` yourself, or let the launcher generate it once in the ignored, owner-readable `data/admin.key`. To create a user in Streamlit, read that file locally and enter its value in the masked admin field; the key is not printed in service logs. The API returns each new user key only once.

Install the project dependencies, then run migrations before starting the gateway (from the repository root):

```bash
pip install .
export INFERENCE_DB_PATH="$PWD/data/inference.db"
export GATEWAY_ADMIN_API_KEY="replace-with-a-local-secret"
alembic upgrade head
```

`POST /v1/org/users` and `DELETE /v1/org/users/{user_id}` require `Authorization: Bearer $GATEWAY_ADMIN_API_KEY`. A new user's generated API key is returned only by the creation response; pass it as `Authorization: Bearer <api_key>` for authenticated inference, history, conversation, request retrieval, and cancellation of that user's requests. Requests without an Authorization header can still use `POST /v1/chat/completions` or `/v1/infer`, but their prompts and results are not persisted, and their request IDs cannot be used to cancel or retrieve them.

TTFT is measured from gateway receipt to first streamed output. Average TPOT uses engine completion-token counts; one-token TPOT is undefined. SSE chunks can contain multiple tokens, so `inter_chunk_ms` is chunk timing, not a claim of per-token timestamps.

## Calibration and validation

For VS Code notebook support, install the optional kernel dependency into the selected Python environment, then select that same environment as the notebook kernel:

```bash
python -m pip install -e ".[notebook]"
```

This keeps Jupyter tooling out of normal application installs. If VS Code is still using a different interpreter, choose the environment you installed into from the notebook's kernel picker.

```bash
source scripts/storage.sh
source "$HF_HOME/ai-inference-gpu/venv/bin/activate"
python -m pytest -q
# With the real application running:
python -m scripts.verify_real
# With no other inference traffic:
python -m scripts.benchmark_local
```

The benchmark measures engine prefill histogram deltas separately from client TTFT, with cold prompts of 128/512/1024/1536 tokens. It records calibration provenance and rejects concurrent traffic. Restart the application after updating calibration. These measurements cover isolated single-request execution, not distributed transfers or multi-request batching.

For explicit synthetic testing, run the development environment's Python with `scripts/dev.py --simulation`. This produces synthetic output and latency, clearly labeled in the UI. It uses `config/models-simulation.json`; real mode uses `config/models.json`. Never use synthetic measurements as GPU results.

Additional models have independent revisions, context limits, profiles, calibration, concurrency, and replica bounds in the catalog. `ROUTING_POLICY=round-robin` enables a comparison baseline; meaningful routing comparisons need multiple replicas. See [Kubernetes deployment](docs/kubernetes.md). This demo has one gateway/controller and no production HA. Authenticated users, API keys, and inference request results are stored locally in SQLite; live scheduling summaries remain in memory. A local SQLite file is not shared multi-gateway state, so this topology does not claim cross-gateway consistency or the contract's component-fault recovery behavior.

Validated on this RTX 3050: real Qwen streaming and cancellation passed, Streamlit was exercised against the live GPU backend, and local prefix reuse was confirmed by engine-reported cached tokens. The local calibration now contains measured cold-prefill timings. See [validation results and limitations](docs/validation-local.md) and [raw benchmark observations](docs/benchmark-local.json). This validation does not establish distributed Mooncake reuse or a live Kubernetes deployment.
