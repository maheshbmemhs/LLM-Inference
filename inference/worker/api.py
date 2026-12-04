import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, Response
from ..cache.lookup import lookup_mooncake
from ..events import sse
from .engine import stream_generation
from .telemetry import engine_measurements

MODE = os.getenv("INFERENCE_MODE", "gpu")
MOONCAKE = os.getenv("MOONCAKE_ENABLED", "0") == "1"
VLLM_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8001")
active = 0
draining = False
client = None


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
    measurements = await engine_measurements(client, VLLM_URL) if MODE == "gpu" and ready else {}
    return {"active": active, "queue_ms": 0, "heartbeat": time.time(), "ready": ready,
            "mode": MODE, "cache_observations": "simulated" if MODE == "simulation" else "native-lookup" if MOONCAKE else "engine-local-only", "engine_metrics": measurements}


@app.post("/cache/lookup")
async def cache_lookup(request: Request):
    if MODE != "gpu" or not MOONCAKE:
        return {"cached_tokens": 0, "location": "unknown", "lookup_ms": 0}
    return await lookup_mooncake(client, await request.json())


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
            async for event in stream_generation(body, request, client, MODE, MOONCAKE, VLLM_URL):
                yield event
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            yield sse("error", {"message": "Worker inference failed", "type": type(exc).__name__})
        finally:
            active -= 1
    return StreamingResponse(output(), media_type="text/event-stream")


@app.get("/metrics")
async def metrics():
    return Response(f'inference_worker_active {active}\ninference_worker_draining {int(draining)}\n',
                    media_type="text/plain")
