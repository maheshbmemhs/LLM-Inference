# Real GPU inference

The local runtime uses Python 3.12, vLLM 0.10.2, Transformers 4.55.2, and the revision-pinned Qwen2.5-1.5B-Instruct snapshot in `config/models.json`. The target laptop has an RTX 3050 6GB. No MIG capability or DAS operator is needed.

Run `bash scripts/setup_local_gpu.sh` for external-drive installation and staging, then `bash scripts/run_local.sh`. The default uses eager execution, FP16, one sequence, a 2,048-token context, and GPU memory utilization 0.8. `GPU_MEMORY_UTILIZATION` may override that fraction. Other GPU applications can reduce available memory.

The gateway applies the model's chat template and sends exact token IDs to vLLM. A bounded EDF queue and immediate reservations keep the single worker from being oversubscribed. Streamed outputs and usage come from the real engine. Local GPU prefix caching is enabled, but the router does not infer a cache hit from latency alone.

## Calibration

`python -m scripts.benchmark_local` runs isolated cold-cache prompts, uses unique prefixes and verifies zero engine-reported cached tokens, and uses `vllm:request_prefill_time_seconds` histogram deltas for prefill. It separately measures HTTP TTFT and average TPOT. The resulting `config/calibration-local.json` identifies the hardware profile, model revision, and limited measurement scope. Restart the gateway after calibration.

This initial table does not establish performance for concurrent decode loads, remote transfers, or other models/hardware. For those, collect separate cells using `scripts/calibrate.py`; do not relabel extrapolated or synthetic samples as measurements.

## Optional Mooncake extension

The repository retains an experimental integration for the [vLLM Mooncake Store connector](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/docs/features/mooncake_store_connector_usage.md), pinned to that separate source revision. It is **not enabled in the vLLM 0.10.2 laptop runtime**. Do not enable `MOONCAKE_ENABLED` on that runtime and assume connector compatibility.

`Dockerfile.mooncake` and `scripts/build_mooncake.sh` are separate experimental build targets. They require an external Docker data root and a heavyweight source build. Set the GPU image to the resulting image and `mooncake.enabled=true` only when testing that integration.

The custom connector exposes native block lookup through a loopback endpoint, preserving vLLM block identity. Model revisions and KV layouts remain isolated. Transfer-versus-recomputation routing uses cache observations, and stale/missing blocks fall back to recomputation. This interface has not been validated with real cross-replica transfers.

Acceptance requires two real replicas: store a prefix on A, reuse it on previously unused B, and confirm successful positive transfer bytes from native connector instrumentation. Cached-token counts or faster latency alone are insufficient. Then exercise stale entries, store failure, draining, and identical cold/warm workload replay. The single-GPU laptop configuration cannot demonstrate distributed reuse or additional physical GPU capacity.

## Containers

`bash scripts/build_gpu.sh` builds ordinary GPU images based on `vllm/vllm-openai:v0.10.2`; it does not install DAS. Model files are mounted, not embedded. Docker storage must be moved to the external volume before running builds. Kubernetes deployment and optional Mooncake builds require separate validation; host inference does not establish their correctness.
