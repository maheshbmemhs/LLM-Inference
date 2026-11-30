"""Replica discovery, readiness, and worker telemetry."""

import asyncio
import time

import httpx


class WorkerRegistry:
    def __init__(self, provider, client, event):
        self.provider = provider
        self.client = client
        self.event = event
        self.replicas = {}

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

    async def reconcile(self):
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
