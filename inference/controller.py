import asyncio
import os
import time
from collections import deque
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response

from .allocation import KubernetesAllocation, LocalAllocation
from .settings import catalog


class ScalingPolicy:
    def __init__(self):
        self.pressure = {}
        self.idle_since = {}

    def decide(self, model, replicas, demand, now):
        count = len(replicas)
        if count < model["min_replicas"]:
            return 1
        stale = any(r["state"] == "ready" and now - r["heartbeat"] > 15 for r in replicas)
        fresh_demand = now - demand.get("timestamp", 0) < 15
        overloaded = fresh_demand and (demand.get("pressure", False) or demand.get("outstanding", 0) >
                                       count * model["safe_concurrency"])
        self.pressure[model["id"]] = self.pressure.get(model["id"], 0) + 1 if overloaded else 0
        if overloaded:
            self.idle_since.pop(model["id"], None)
        if self.pressure[model["id"]] >= 3 and count < model["max_replicas"]:
            self.pressure[model["id"]] = 0
            return 1
        idle = fresh_demand and not stale and not overloaded and demand.get("outstanding", 0) <= (count - 1) * model["safe_concurrency"]
        if idle:
            self.idle_since.setdefault(model["id"], now)
            if now - self.idle_since[model["id"]] >= 120 and count > model["min_replicas"]:
                self.idle_since[model["id"]] = now
                return -1
        else:
            self.idle_since.pop(model["id"], None)
        return 0


class Controller:
    def __init__(self):
        self.models = catalog()
        self.provider = KubernetesAllocation() if os.getenv("ALLOCATION_BACKEND") == "kubernetes" else LocalAllocation()
        self.replicas = {}
        self.events = deque(maxlen=1000)
        self.demands = {}
        self.policy = ScalingPolicy()
        self.client = httpx.AsyncClient(timeout=2)

    def event(self, kind, message, **extra):
        self.events.append({"timestamp": time.time(), "kind": kind, "message": message, **extra})

    async def poll(self, replica):
        try:
            response = await self.client.get(replica["endpoint"] + "/telemetry")
            response.raise_for_status()
            telemetry = response.json()
            replica.update({k: telemetry[k] for k in ("active", "queue_ms", "heartbeat")})
            replica["engine_metrics"] = telemetry.get("engine_metrics", {})
            if replica["state"] != "draining":
                if telemetry["ready"]:
                    if replica["state"] != "ready":
                        replica["ready_at"] = time.time()
                        self.event("readiness", "Replica ready", replica_id=replica["id"], model=replica["model"],
                                   startup_ms=(time.time() - replica["created_at"]) * 1000)
                    replica["state"] = "ready"
                else:
                    replica["state"] = "pending"
        except (httpx.HTTPError, ValueError, KeyError):
            if replica["state"] != "draining" and time.time() - replica["heartbeat"] > 15:
                replica["state"] = "pending"

    async def tick(self):
        now = time.time()
        discovered = {r["id"]: r for r in await self.provider.discover()}
        for rid in list(self.replicas):
            if rid not in discovered:
                self.event("failure", "Replica disappeared", replica_id=rid)
                del self.replicas[rid]
        for rid, replica in discovered.items():
            if rid not in self.replicas:
                self.replicas[rid] = replica
            else:
                self.replicas[rid].update({k: replica[k] for k in ("endpoint", "node")})
        await asyncio.gather(*(self.poll(r) for r in self.replicas.values()))
        for rid, replica in list(self.replicas.items()):
            # Fresh telemetry after the drain barrier ensures no in-flight work is deleted.
            if replica["state"] == "draining" and now >= replica.get("drain_after", float("inf")) and replica["active"] == 0 and now - replica["heartbeat"] < 15:
                await self.provider.delete(replica)
                del self.replicas[rid]
                self.event("released", "Replica capacity released", replica_id=rid)
            elif replica["state"] == "pending" and now - replica["created_at"] > float(os.getenv("STARTUP_TIMEOUT", "600")):
                await self.provider.delete(replica)
                del self.replicas[rid]
                self.event("failure", "Replica startup timed out", replica_id=rid)
        for model in self.models.values():
            replicas = [r for r in self.replicas.values() if r["model"] == model["id"]]
            action = self.policy.decide(model, replicas, self.demands.get(model["id"], {}), now)
            if len(replicas) >= model["max_replicas"] and self.policy.pressure.get(model["id"], 0) == 3:
                self.event("capacity", "SLO/workload pressure at configured replica limit; additional GPU capacity unavailable",
                           model=model["id"], desired=len(replicas), limit=model["max_replicas"])
            if action == 1:
                try:
                    replica = await self.provider.create(model, list(self.replicas.values()))
                    self.replicas[replica["id"]] = replica
                    self.event("allocation", "Requested replica capacity", model=model["id"],
                               replica_id=replica["id"], desired=len(replicas) + 1)
                except (RuntimeError, httpx.HTTPError) as exc:
                    self.event("capacity", str(exc), model=model["id"])
            elif action == -1:
                ready = [r for r in replicas if r["state"] == "ready"]
                if ready:
                    replica = min(ready, key=lambda r: r["active"])
                    replica.update(state="draining", drain_after=now + 10)
                    # Local slots are long-lived simulation servers; registry exclusion is their drain barrier.
                    if isinstance(self.provider, KubernetesAllocation):
                        try:
                            (await self.client.post(replica["endpoint"] + "/drain")).raise_for_status()
                        except httpx.HTTPError:
                            replica["drain_after"] = float("inf")
                    self.event("draining", "Stopped routing to replica", replica_id=replica["id"], model=model["id"])

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception as exc:
                self.event("error", f"Reconciliation failed: {type(exc).__name__}")
            await asyncio.sleep(5)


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
