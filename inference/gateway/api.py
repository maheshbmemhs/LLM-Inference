import asyncio
import heapq
import hmac
import json
import os
import time
import uuid
from collections import Counter, OrderedDict, deque
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..cache import SimulatedCache, token_ids
from .prediction import Predictor
from .router import Router
from .scheduler import EDFScheduler, Job
from ..schemas import InferenceRequest
from ..settings import catalog, model_path
from ..events import sse


class Gateway:
    def __init__(self):
        self.models = catalog()
        self.mode = os.getenv("INFERENCE_MODE", "gpu")
        self.predictors = {key: Predictor(m["calibration"]) for key, m in self.models.items()}
        for key, predictor in self.predictors.items():
            table, model = predictor.table, self.models[key]
            if table["source"] == "measured" and (table.get("model_revision") != model["revision"] or any(p != table["profile"] for p in model["profiles"])):
                raise ValueError("Measured calibration must match the configured model revision and profile")
        self.tokenizers = {}
        if self.mode == "gpu":
            from transformers import AutoTokenizer
            for key, model in self.models.items():
                self.tokenizers[key] = AutoTokenizer.from_pretrained(str(model_path(model)), local_files_only=True)
        self.queue = []
        self.sequence = 0
        self.limit = int(os.getenv("QUEUE_LIMIT", "64"))
        self.queue_timeout = float(os.getenv("QUEUE_TIMEOUT", "30"))
        self.registry = {"replicas": [], "events": []}
        self.controller_url = os.getenv("CONTROLLER_URL", "http://127.0.0.1:8200")
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(300, connect=2))
        self.reservations = Counter()
        self.requests = OrderedDict()
        self.request_owners = {}
        self.live = {}
        self.jobs = {}
        self.executions = {}
        self.cache = SimulatedCache()
        self.arrivals = deque(maxlen=10000)
        self.counts = Counter()
        self.registry_error = None
        self.router = Router(self)
        self.scheduler = EDFScheduler(self)

    def record(self, record, owner):
        self.requests[record["id"]] = record
        self.request_owners[record["id"]] = owner
        while len(self.requests) > 1000:
            request_id, _ = self.requests.popitem(last=False)
            self.request_owners.pop(request_id, None)

    async def refresh(self):
        while True:
            try:
                response = await self.client.get(self.controller_url + "/registry", timeout=2)
                response.raise_for_status()
                self.registry = response.json()
                self.registry_error = None
                demand = {}
                for model in self.models:
                    current = [r for r in self.live.values() if r["model"] == model]
                    demand[model] = {"outstanding": len(current),
                                     "pressure": any(r.get("selected", {}).get("meets_slo") is False or
                                                     (r["status"] == "queued" and (time.time() - r["arrival"]) * 1000 > r["slo"]["ttft_ms"])
                                                     for r in current)}
                (await self.client.post(self.controller_url + "/demand", json=demand, timeout=2)).raise_for_status()
            except (httpx.HTTPError, ValueError):
                self.registry_error = "Controller unavailable; stale replicas are excluded"
            await asyncio.sleep(1)

    async def dispatch(self):
        await self.scheduler.run()


@asynccontextmanager
async def lifespan(app):
    g = app.state.gateway = Gateway()
    tasks = [asyncio.create_task(g.refresh()), asyncio.create_task(g.dispatch())]
    yield
    for task in tasks:
        task.cancel()
    for task in tasks:
        with suppress(asyncio.CancelledError):
            await task
    await g.client.aclose()


app = FastAPI(lifespan=lifespan)


def request_not_found():
    return JSONResponse(
        status_code=404,
        content={"error": {"code": "not_found", "message": "Request not found"}},
    )


def authenticated_user(request: Request, required=False):
    authorization = request.headers.get("authorization")
    if authorization is None:
        if required:
            raise HTTPException(401, "Authentication required")
        return None

    scheme, separator, api_key = authorization.partition(" ")
    if scheme.lower() != "bearer" or not separator or not api_key:
        raise HTTPException(401, "Invalid API key")

    try:
        users = json.loads(os.getenv("INFERENCE_API_KEYS", "{}"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("INFERENCE_API_KEYS must be valid JSON") from exc
    if not isinstance(users, dict) or any(
        not isinstance(user, str) or not user or not isinstance(key, str) or not key
        for user, key in users.items()
    ):
        raise RuntimeError("INFERENCE_API_KEYS must map non-empty user names to non-empty keys")

    for user, configured_key in users.items():
        if hmac.compare_digest(api_key.encode(), configured_key.encode()):
            return user
    raise HTTPException(401, "Invalid API key")


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/v1/models")
async def models(request: Request):
    g = request.app.state.gateway
    return {"mode": g.mode, "models": [{k: m[k] for k in ("id", "context_limit", "max_output_tokens")} for m in g.models.values()]}


@app.post("/v1/infer")
async def infer(body: InferenceRequest, request: Request):
    g = request.app.state.gateway
    owner = authenticated_user(request)
    arrival = time.monotonic()
    model = g.models.get(body.model)
    if not model:
        raise HTTPException(404, "Unknown model")
    if not body.prompt.strip():
        raise HTTPException(422, "Prompt is blank")
    tokens = token_ids(body.prompt) if g.mode == "simulation" else await asyncio.to_thread(
        g.tokenizers[body.model].apply_chat_template,
        [{"role": "user", "content": body.prompt}], tokenize=True, add_generation_prompt=True)
    if not tokens or body.max_tokens > model["max_output_tokens"] or len(tokens) + body.max_tokens > model["context_limit"]:
        raise HTTPException(422, "Prompt/output exceeds model limits or prompt is blank")
    if sum(not j.cancelled for j in g.queue) >= g.limit:
        g.counts["rejected"] += 1
        raise HTTPException(429, "Request queue full", headers={"Retry-After": "1"})
    try:
        rid = uuid.UUID(request.headers.get("X-Request-ID", uuid.uuid4().hex)).hex
    except ValueError:
        raise HTTPException(422, "X-Request-ID must be a UUID")
    if rid in g.requests:
        raise HTTPException(409, "Duplicate request ID")
    g.sequence += 1
    job = Job(arrival + body.slo.ttft_ms / 1000, g.sequence, rid, body, tokens, arrival, asyncio.get_running_loop().create_future())
    record = {"id": rid, "model": body.model, "arrival": time.time(), "status": "queued", "mode": g.mode,
              "slo": body.slo.model_dump(), "prompt_tokens": len(tokens), "max_tokens": body.max_tokens}
    g.live[rid] = record
    g.jobs[rid] = job
    g.record(record, owner)
    g.arrivals.append(time.time())
    g.counts["accepted"] += 1
    heapq.heappush(g.queue, job)
    # Wait before sending HTTP headers so admission timeout can remain an HTTP 503.
    try:
        while not job.assigned.done():
            if await request.is_disconnected():
                raise asyncio.CancelledError()
            if time.monotonic() - arrival > g.queue_timeout:
                record["status"] = "failed"
                record["error"] = "No worker available before queue timeout"
                g.counts["rejected"] += 1
                raise HTTPException(503, record["error"])
            await asyncio.sleep(.02)
        replica, prediction = job.assigned.result()
    except (asyncio.CancelledError, HTTPException):
        job.cancelled = True
        # A dispatch may race a disconnect during the await above.
        if job.assigned.done() and not job.assigned.cancelled() and job.assigned.exception() is None:
            r, _ = job.assigned.result()
            g.reservations[r["id"]] -= 1
        if record["status"] != "failed":
            record["status"] = "cancelled"
        g.live.pop(rid, None)
        g.jobs.pop(rid, None)
        raise

    async def output():
        g.executions[rid] = asyncio.current_task()
        first = last = None
        token_count = 0
        gaps = []
        usage_count = None
        try:
            if job.cancelled:
                raise asyncio.CancelledError()
            yield sse("metadata", {**record, "queue_ms": (time.monotonic() - arrival) * 1000})
            payload = {**body.model_dump(), "prediction": prediction, "token_ids": tokens}
            async with g.client.stream("POST", replica["endpoint"] + "/generate", json=payload) as upstream:
                upstream.raise_for_status()
                event = "message"
                async for line in upstream.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        item = json.loads(line[6:])
                        if event == "error":
                            raise RuntimeError(item.get("message", "Worker failed"))
                        if event == "usage":
                            usage_count = item.get("completion_tokens")
                            record["observed_cached_tokens"] = (item.get("prompt_tokens_details") or {}).get("cached_tokens")
                        if event == "token":
                            now = time.monotonic()
                            if first is None:
                                first = now
                                record["actual_ttft_ms"] = (now - arrival) * 1000
                            if last is not None:
                                gaps.append((now - last) * 1000)
                            last = now
                            token_count += item.get("tokens") or 1
                            yield sse("token", item)
            total_tokens = usage_count if usage_count is not None else token_count
            if first is None:
                raise RuntimeError("Worker returned no output tokens")
            # A single visible chunk has no observable inter-token interval (even
            # when engine usage also counts an invisible EOS token).
            tpot = (last - first) * 1000 / (total_tokens - 1) if total_tokens > 1 and gaps else None
            record.update(status="completed", completion_tokens=total_tokens, actual_tpot_ms=tpot,
                          inter_chunk_ms=gaps[-1000:], token_timing="tokens" if g.mode == "simulation" else "stream chunks; TPOT uses usage count",
                          completed_at=time.time())
            record["slo_met"] = first is not None and record["actual_ttft_ms"] <= body.slo.ttft_ms and (tpot is None or tpot <= body.slo.tpot_ms)
            record["prediction_error_ms"] = record.get("actual_ttft_ms", 0) - prediction["ttft_ms"]
            if g.mode == "simulation" and first is not None:
                g.cache.put(model["id"] + ":" + model["revision"], tokens, replica["id"])
            g.counts["completed"] += 1
            g.counts["slo_met"] += int(record["slo_met"])
            yield sse("complete", record)
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            if job.cancelled:
                yield sse("cancelled", {"id": rid, "status": "cancelled"})
            else:
                raise
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            record.update(status="failed", error=f"Inference failed: {type(exc).__name__}")
            yield sse("error", {"id": rid, "message": record["error"]})
        finally:
            g.reservations[replica["id"]] -= 1
            g.live.pop(rid, None)
            g.jobs.pop(rid, None)
            g.executions.pop(rid, None)
    return StreamingResponse(output(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": rid})


@app.post("/v1/requests/{rid}/cancel")
async def cancel(rid: str, request: Request):
    g = request.app.state.gateway
    owner = authenticated_user(request, required=True)
    try:
        rid = uuid.UUID(rid).hex
    except ValueError:
        raise HTTPException(422, "Request ID must be a UUID")
    if rid not in g.requests or g.request_owners.get(rid) != owner:
        return request_not_found()
    job = g.jobs.get(rid)
    if job:
        job.cancelled = True
        g.live[rid]["status"] = "cancelled"
        if not job.assigned.done():
            job.assigned.set_exception(HTTPException(409, "Request cancelled"))
        task = g.executions.get(rid)
        if task:
            task.cancel()
    return {"id": rid, "status": "cancelled", "was_active": job is not None}


@app.get("/v1/dashboard")
async def dashboard(request: Request):
    g = request.app.state.gateway
    now = time.time()
    replicas = [{**r, "telemetry_stale": now - r["heartbeat"] > 15} for r in g.registry["replicas"]]
    return {"mode": g.mode, "timestamp": now, "warning": g.registry_error,
            "allocation_backend": g.registry.get("allocation_backend", "unknown"),
            "metrics": {**g.counts, "queue_depth": sum(not j.cancelled for j in g.queue),
                        "request_rate": sum(t > now - 60 for t in g.arrivals) / 60,
                        "ready_replicas": sum(r["state"] == "ready" and not r["telemetry_stale"] for r in replicas),
                        "pending_replicas": sum(r["state"] == "pending" for r in replicas),
                        "slo_attainment": g.counts["slo_met"] / g.counts["completed"] if g.counts["completed"] else None},
            "replicas": replicas, "events": g.registry["events"][-100:][::-1]}


@app.get("/v1/requests/{rid}")
async def request_detail(rid: str, request: Request):
    g = request.app.state.gateway
    owner = authenticated_user(request, required=True)
    record = g.requests.get(rid)
    if record is None or g.request_owners.get(rid) != owner:
        return request_not_found()
    return record


@app.get("/metrics")
async def metrics(request: Request):
    g = request.app.state.gateway
    lines = [f"inference_{k}_total {v}" for k, v in g.counts.items()]
    lines.append(f"inference_queue_depth {sum(not j.cancelled for j in g.queue)}")
    return Response("\n".join(lines) + "\n", media_type="text/plain")
