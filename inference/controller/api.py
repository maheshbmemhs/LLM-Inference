import asyncio
import os
import time
from collections import deque
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response

from ..infrastructure import KubernetesAllocation, LocalAllocation
from ..settings import catalog
from .autoscaler import ScalingPolicy
from .lifecycle import ReplicaLifecycle
from .registry import WorkerRegistry


class Controller:
    def __init__(self):
        self.models = catalog()
        self.provider = KubernetesAllocation() if os.getenv("ALLOCATION_BACKEND") == "kubernetes" else LocalAllocation()
        self.events = deque(maxlen=1000)
        self.demands = {}
        self.policy = ScalingPolicy()
        self.client = httpx.AsyncClient(timeout=2)
        self.registry = WorkerRegistry(self.provider, self.client, self.event)
        self.replicas = self.registry.replicas
        self.lifecycle = ReplicaLifecycle(self)

    def event(self, kind, message, **extra):
        self.events.append({"timestamp": time.time(), "kind": kind, "message": message, **extra})

    async def poll(self, replica):
        await self.registry.poll(replica)

    async def tick(self):
        await self.registry.reconcile()
        await self.lifecycle.reconcile(time.time())

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception as exc:
                self.event("error", f"Reconciliation failed: {type(exc).__name__}")
            await asyncio.sleep(float(os.getenv("CONTROLLER_TICK_SECONDS", "5")))


@asynccontextmanager
async def lifespan(app):
    app.state.controller = Controller()
    task = asyncio.create_task(app.state.controller.run())
    yield
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    await app.state.controller.client.aclose()
    if hasattr(app.state.controller.provider, "close"):
        await app.state.controller.provider.close()


app = FastAPI(lifespan=lifespan)


@app.get("/registry")
async def registry(request: Request):
    c = request.app.state.controller
    return {"replicas": list(c.replicas.values()), "events": list(c.events),
            "allocation_backend": os.getenv("ALLOCATION_BACKEND", "local-gpu" if os.getenv("INFERENCE_MODE", "gpu") == "gpu" else "local-simulation")}


@app.post("/demand")
async def demand(request: Request):
    body = await request.json()
    for model, value in body.items():
        if model in request.app.state.controller.models:
            request.app.state.controller.demands[model] = {**value, "timestamp": time.time()}
    return {"ok": True}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/metrics")
async def metrics(request: Request):
    c = request.app.state.controller
    return Response("\n".join(f'inference_replicas{{model="{m}",state="{s}"}} {sum(r["model"] == m and r["state"] == s for r in c.replicas.values())}'
                              for m in c.models for s in ["ready", "pending", "draining"]) + "\n", media_type="text/plain")
