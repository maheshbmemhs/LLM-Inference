"""SLO and KV-cache aware replica selection for one queued request."""

import asyncio
import os
import time

import httpx

from .prediction import choose


class Router:
    def __init__(self, gateway):
        self.gateway = gateway
        self.round_robin_index = 0

    async def select(self, job):
        g = self.gateway
        model = g.models[job.body.model]
        replicas = [r for r in g.registry["replicas"] if r["state"] == "ready" and
                    r["model"] == model["id"] and r["revision"] == model["revision"] and
                    time.time() - r["heartbeat"] < 15 and
                    g.reservations[r["id"]] < model["safe_concurrency"]]
        if not replicas:
            return None

        namespace = model["id"] + ":" + model["revision"]
        caches = {}
        if g.mode != "simulation":
            async def lookup(replica):
                try:
                    response = await g.client.post(replica["endpoint"] + "/cache/lookup",
                                                   json={"token_ids": job.tokens}, timeout=.6)
                    response.raise_for_status()
                    caches[replica["id"]] = response.json()
                except (httpx.HTTPError, ValueError):
                    caches[replica["id"]] = {"cached_tokens": 0, "location": "unknown", "lookup_ms": 0}
            await asyncio.gather(*(lookup(replica) for replica in replicas))
            if job.cancelled or job.assigned.done():
                return None

        predictions = []
        for replica in replicas:
            cache = (g.cache.lookup(namespace, job.tokens, replica["id"])
                     if g.mode == "simulation" else caches[replica["id"]])
            elapsed_ms = (time.monotonic() - job.arrival) * 1000
            # The measured lookup is already inside elapsed gateway time.
            accounted_ms = elapsed_ms if g.mode == "simulation" else max(0, elapsed_ms - cache["lookup_ms"])
            predictions.append(g.predictors[model["id"]].estimate(
                replica, model, len(job.tokens), cache, accounted_ms,
                job.body.slo, g.reservations[replica["id"]]))

        if os.getenv("ROUTING_POLICY", "slo") == "round-robin":
            selected = predictions[self.round_robin_index % len(predictions)]
            self.round_robin_index += 1
            reason = "Round-robin baseline"
        else:
            selected = choose(predictions)
            reason = ("Lowest TTFT meeting both SLOs" if selected["meets_slo"]
                      else "Best effort: no candidate meets both targets")
        replica = next(r for r in replicas if r["id"] == selected["replica_id"])
        return replica, selected, predictions, reason
