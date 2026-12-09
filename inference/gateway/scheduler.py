"""Earliest-deadline-first admission to ready replicas."""

import asyncio
import heapq
import logging
from dataclasses import dataclass, field


@dataclass(order=True)
class Job:
    deadline: float
    sequence: int
    id: str = field(compare=False)
    body: object = field(compare=False)
    tokens: list = field(compare=False)
    arrival: float = field(compare=False)
    assigned: asyncio.Future = field(compare=False)
    cancelled: bool = field(default=False, compare=False)
    reserved: bool = field(default=False, compare=False)
    worker_failed: bool = field(default=False, compare=False)


class EDFScheduler:
    def __init__(self, gateway):
        self.gateway = gateway

    async def run(self):
        g = self.gateway
        while True:
            held = []
            while g.queue:
                job = heapq.heappop(g.queue)
                if job.cancelled or job.assigned.cancelled() or job.id not in g.live:
                    continue
                try:
                    route = await g.router.select(job)
                except Exception:
                    logging.getLogger(__name__).exception("Could not route request %s", job.id)
                    job.cancelled = True
                    if not job.assigned.done():
                        job.assigned.set_exception(RuntimeError("Request routing failed"))
                    continue
                if job.cancelled or job.assigned.done():
                    continue
                if route is None:
                    held.append(job)
                    continue
                replica, selected, predictions, reason = route
                # Reserve before considering the next EDF job in this pass.
                g.reservations[replica["id"]] += 1
                job.reserved = True
                g.live[job.id].update(status="executing", candidates=predictions,
                                      selected=selected, reason=reason)
                job.assigned.set_result((replica, selected))
            for job in held:
                heapq.heappush(g.queue, job)
            await asyncio.sleep(.01)
