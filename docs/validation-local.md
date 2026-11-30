# Local GPU validation — 2026-11-29

Validated on NVIDIA GeForce RTX 3050 6GB Laptop GPU, driver 580.178.04, Python 3.12.3, vLLM 0.10.2, and Qwen/Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

## Checks that passed

- 25 automated tests in the GPU environment, including API validation, queue behavior, model isolation, routing/cache decisions, scaling policy, Streamlit streaming/cancellation/error states, and Helm rendering.
- Real gateway inference: the model returned `4` for `2 + 2`. Two concurrent requests completed through the single GPU replica.
- Cancellation released the worker slot.
- Streamlit AppTest against the live GPU gateway submitted a prompt, displayed `4`, used measured calibration, and rendered the dashboard.
- Engine-reported local prefix reuse: repeated prompt increased cached tokens from 16 to 432. TTFT fell from 452.7 ms to 94.0 ms; the cache claim is supported by token instrumentation, not latency alone.
- Model storage and runtime dependencies stayed on the external volume. Root disk free space remained approximately 2.1 GB.

## Observed request timings

| Request | Gateway TTFT | Average TPOT |
|---|---:|---:|
| Arithmetic, first concurrent request | 129.0 ms | Undefined: one visible output chunk |
| Distributed systems, second concurrent request | 253.5 ms | 39.8 ms |
| Repeated-prefix request, first execution | 452.7 ms | 42.2 ms |
| Repeated-prefix request, second execution | 94.0 ms | 42.1 ms |

These are individual validation observations, not latency guarantees or a load-test percentile report. Engine usage may include an invisible EOS token; a single visible chunk does not provide a measurable inter-token interval.

## Measured cold calibration

Two trials per prompt size, unique prefixes, and zero additional native cache-hit counter increments. Prefill comes from vLLM's scheduled-to-first-token interval, not total HTTP TTFT. The table uses the larger prefill observation per size. Median observed decode latency was 42.0 ms. Raw observations are in [benchmark-local.json](benchmark-local.json).

| Prompt tokens | Prefill used in table |
|---|---:|
| 128 | 128.6 ms |
| 512 | 497.7 ms |
| 1024 | 1010.6 ms |
| 1536 | 1538.7 ms |

Scope: one active request, FP16, eager execution, whole GPU, cold prefixes. The overhead estimate is measured at the engine HTTP boundary. Shorter prompts, other workloads, and gateway overhead can produce prediction error. This does not calibrate distributed transfer bandwidth, multiple concurrent sequences, other GPUs, or other models.

## Not established by these checks

Real cross-replica Mooncake transfers, multi-GPU scaling, a live Kubernetes rollout, Docker image execution, browser-level WebSocket behavior, and round-robin versus SLO routing across multiple real replicas remain unvalidated. The local runtime uses one real replica and GPU-local prefix caching; optional Mooncake is disabled. DAS/MIG is not required or deployed.

Exact host package versions are recorded in `config/requirements-gpu.lock.txt`. To rerun: start `bash scripts/run_local.sh`, then use the external GPU Python environment to run `python -m scripts.verify_real` and `python -m scripts.verify_ui_live`. Run `python -m scripts.benchmark_local` only without other inference traffic; restart after calibration changes.
