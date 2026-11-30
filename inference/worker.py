import asyncio
import json
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, Response
from prometheus_client.parser import text_string_to_metric_families

MODE = os.getenv("INFERENCE_MODE", "gpu")
MOONCAKE = os.getenv("MOONCAKE_ENABLED", "0") == "1"
VLLM_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8001")
active = 0
draining = False
client = None


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@asynccontextmanager
async def lifespan(app):
    global client
    client = httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5))
    yield
    await client.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    if draining:
        raise HTTPException(503, "draining")
    if MODE == "gpu":
        try:
            (await client.get(VLLM_URL + "/health")).raise_for_status()
        except httpx.HTTPError:
            raise HTTPException(503, "vLLM not ready")
    return {"ready": True, "mode": MODE}


@app.get("/telemetry")
async def telemetry():
    ready = not draining
    if MODE == "gpu":
        try:
            ready = ready and (await client.get(VLLM_URL + "/health")).is_success
        except httpx.HTTPError:
            ready = False
    measurements = {}
    if MODE == "gpu" and ready:
        try:
            response = await client.get(VLLM_URL + "/metrics", timeout=2)
            response.raise_for_status()
            for family in text_string_to_metric_families(response.text):
                for sample in family.samples:
                    if sample.name in ("vllm:num_requests_running", "vllm:num_requests_waiting") or "mooncake_store_operation" in sample.name and sample.name.endswith(("_bytes_total", "_failed_keys_total")):
                        key = sample.name + ":" + sample.labels.get("operation", "") + ":" + sample.labels.get("status", "")
                        measurements[key] = measurements.get(key, 0) + sample.value
        except (httpx.HTTPError, ValueError):
            pass
    return {"active": active, "queue_ms": 0, "heartbeat": time.time(), "ready": ready,
            "mode": MODE, "cache_observations": "simulated" if MODE == "simulation" else "native-lookup" if MOONCAKE else "engine-local-only", "engine_metrics": measurements}


@app.post("/cache/lookup")
async def cache_lookup(request: Request):
    if MODE != "gpu" or not MOONCAKE:
        return {"cached_tokens": 0, "location": "unknown", "lookup_ms": 0}
    started = time.monotonic()
    try:
        response = await client.post("http://127.0.0.1:8120/lookup", json=await request.json(), timeout=.5)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return {"cached_tokens": 0, "location": "unknown", "lookup_ms": (time.monotonic()-started)*1000,
                "source": "lookup-unavailable"}


@app.post("/drain")
async def drain():
    global draining
    draining = True
    return {"active": active}


@app.post("/generate")
async def generate(request: Request):
    global active
    if draining:
        raise HTTPException(503, "draining")
    body = await request.json()
    active += 1

    async def output():
        global active
        try:
            if MODE == "simulation":
                prediction = body["prediction"]
                await asyncio.sleep(sum(prediction["parts_ms"].values()) / 1000)
                words = ("This is a simulated inference response. Distributed systems coordinate independent "
                         "workers through communication, scheduling, shared state, and fault recovery. ").split()
                for i in range(body["max_tokens"]):
                    if await request.is_disconnected():
                        break
                    if i:
                        await asyncio.sleep(prediction["tpot_ms"] / 1000)
                    yield sse("token", {"text": words[i % len(words)] + " ", "tokens": 1})
                yield sse("end", {"cache_observations": "simulated"})
            else:
                payload = {"model": body["model"], "prompt": body.get("token_ids", body["prompt"]),
                           "max_tokens": body["max_tokens"], "stream": True,
                           "stream_options": {"include_usage": True}, "temperature": 0}
                if MOONCAKE:
                    payload["kv_transfer_params"] = {"skip_remote": body["prediction"]["cached_tokens"] == 0}
                async with client.stream("POST", VLLM_URL + "/v1/completions", json=payload) as upstream:
                    upstream.raise_for_status()
                    async for line in upstream.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        item = json.loads(line[6:])
                        for choice in item.get("choices", []):
                            if choice.get("text"):
                                yield sse("token", {"text": choice["text"], "tokens": None})
                        if item.get("usage"):
                            yield sse("usage", item["usage"])
                yield sse("end", {"cache_observations": "unknown"})
        except (httpx.HTTPError, ValueError) as exc:
            yield sse("error", {"message": "Worker inference failed", "type": type(exc).__name__})
        finally:
            active -= 1
    return StreamingResponse(output(), media_type="text/event-stream")


@app.get("/metrics")
async def metrics():
    return Response(f'inference_worker_active {active}\ninference_worker_draining {int(draining)}\n',
                    media_type="text/plain")
