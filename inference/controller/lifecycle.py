"""Replica creation, draining, timeout, and release."""

import os
import time

import httpx

from ..infrastructure import KubernetesAllocation
from .placement import checkpoint_preference


class ReplicaLifecycle:
    def __init__(self, controller):
        self.controller = controller

    async def reconcile(self, now):
        c = self.controller
        for rid, replica in list(c.replicas.items()):
            # Fresh telemetry after the drain barrier ensures no in-flight work is deleted.
            if replica["state"] == "draining" and now >= replica.get("drain_after", float("inf")) and replica["active"] == 0 and now - replica["heartbeat"] < 15:
                await c.provider.delete(replica)
                del c.replicas[rid]
                c.event("released", "Replica capacity released", replica_id=rid)
            elif replica["state"] == "pending" and now - replica["created_at"] > float(os.getenv("STARTUP_TIMEOUT", "600")):
                await c.provider.delete(replica)
                del c.replicas[rid]
                c.event("failure", "Replica startup timed out", replica_id=rid)
        for model in c.models.values():
            replicas = [r for r in c.replicas.values() if r["model"] == model["id"]]
            action = c.policy.decide(model, replicas, c.demands.get(model["id"], {}), now)
            if len(replicas) >= model["max_replicas"] and c.policy.pressure.get(model["id"], 0) == 3:
                c.event("capacity", "SLO/workload pressure at configured replica limit; additional GPU capacity unavailable",
                        model=model["id"], desired=len(replicas), limit=model["max_replicas"])
            if action == 1:
                try:
                    replica = await c.provider.create(model, list(c.replicas.values()),
                                                      checkpoint_preference(model))
                    c.replicas[replica["id"]] = replica
                    c.event("allocation", "Requested replica capacity", model=model["id"],
                            replica_id=replica["id"], desired=len(replicas) + 1)
                except (RuntimeError, httpx.HTTPError) as exc:
                    c.event("capacity", str(exc), model=model["id"])
            elif action == -1:
                ready = [r for r in replicas if r["state"] == "ready"]
                if ready:
                    replica = min(ready, key=lambda r: r["active"])
                    replica.update(state="draining", drain_after=now + 10)
                    # Local slots are long-lived simulation servers; registry exclusion is their drain barrier.
                    if isinstance(c.provider, KubernetesAllocation):
                        try:
                            (await c.client.post(replica["endpoint"] + "/drain")).raise_for_status()
                        except httpx.HTTPError:
                            replica["drain_after"] = float("inf")
                    c.event("draining", "Stopped routing to replica", replica_id=replica["id"], model=model["id"])
