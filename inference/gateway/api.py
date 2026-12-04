import asyncio
import hmac
import heapq
import json
import logging
import os
import re
import secrets
import time
import uuid
from collections import Counter, OrderedDict, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import NoReturn

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError

from ..cache import SimulatedCache, token_ids
from ..persistence import ApiKey, Database, InferenceRequestRecord, User, api_key_hash, timestamp, utcnow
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
        self.db = Database()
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
    await g.db.close()


app = FastAPI(lifespan=lifespan)
logger = logging.getLogger(__name__)
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CreateUserBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)


@dataclass(frozen=True)
class Principal:
    user_id: str | None = None
    admin: bool = False
    key_hash: str | None = None


def raise_api_error(status_code: int, code: str, message: str) -> NoReturn:
    raise HTTPException(status_code, detail={"code": code, "message": message})


async def authenticate(request: Request, *, optional: bool = False) -> Principal | None:
    if hasattr(request.state, "principal"):
        return request.state.principal
    authorization = request.headers.get("authorization")
    if authorization is None:
        if optional:
            return None
        raise_api_error(401, "unauthorized", "A Bearer API key is required")
    scheme, separator, api_key = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not api_key.strip():
        raise_api_error(401, "unauthorized", "Invalid Bearer API key")
    api_key = api_key.strip()
    admin_key = os.getenv("GATEWAY_ADMIN_API_KEY")
    if admin_key and hmac.compare_digest(api_key, admin_key):
        return Principal(admin=True)
    user_id = await request.app.state.gateway.db.resolve_user(api_key)
    if user_id is None:
        raise_api_error(401, "unauthorized", "Invalid or revoked API key")
    return Principal(user_id=user_id, key_hash=api_key_hash(api_key))


@app.exception_handler(HTTPException)
async def contract_http_error(request, exc):
    status_code = 400 if exc.status_code == 422 else exc.status_code
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        code = detail["code"]
        message = detail["message"]
    else:
        message = str(detail)
        code = {
            400: "invalid_request",
            401: "unauthorized",
            403: "forbidden",
            404: "model_not_found" if request.url.path == "/v1/infer" else "not_found",
            409: "invalid_request",
            422: "invalid_request",
            429: "overloaded",
            503: "unavailable",
        }.get(exc.status_code, "internal")
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def contract_validation_error(_request, exc):
    return JSONResponse(
        status_code=400,
        content={"error": {"code": "invalid_request", "message": "Malformed request body"}},
    )


@app.exception_handler(Exception)
async def contract_internal_error(_request, exc):
    logger.exception("Unhandled gateway error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal", "message": "Internal server error"}},
    )


@app.middleware("http")
async def validate_supplied_api_key(request, call_next):
    if request.headers.get("authorization") is not None:
        try:
            request.state.principal = await authenticate(request)
        except HTTPException as exc:
            return await contract_http_error(request, exc)
    return await call_next(request)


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
    principal = await authenticate(request, optional=True)
    owner_user_id = principal.user_id if principal is not None else None
    owner_key_hash = principal.key_hash if principal is not None else None
    if principal is not None and owner_user_id is None:
        raise_api_error(401, "unauthorized", "Inference requires a user API key")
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
    rid = request.headers.get("X-Request-ID", uuid.uuid4().hex)
    if not REQUEST_ID_PATTERN.fullmatch(rid):
        raise HTTPException(400, "X-Request-ID must be URL-safe and at most 64 characters")
    if rid in g.requests or rid in g.live:
        raise HTTPException(409, "Duplicate request ID")
    g.sequence += 1
    job = Job(arrival + body.slo.ttft_ms / 1000, g.sequence, rid, body, tokens, arrival, asyncio.get_running_loop().create_future())
    record = {"id": rid, "model": body.model, "arrival": time.time(), "status": "queued", "mode": g.mode,
              "slo": body.slo.model_dump(), "prompt_tokens": len(tokens), "max_tokens": body.max_tokens}
    g.live[rid] = record
    g.jobs[rid] = job
    if owner_user_id is not None:
        g.record(record, owner_user_id)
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

    if owner_user_id is not None:
        try:
            async with g.db.sessions() as session:
                async with session.begin():
                    active_owner = await session.scalar(
                        select(User.id)
                        .join(ApiKey, ApiKey.user_id == User.id)
                        .where(
                            ApiKey.key_hash == owner_key_hash,
                            ApiKey.revoked_at.is_(None),
                            User.deleted_at.is_(None),
                        )
                    )
                    if active_owner != owner_user_id:
                        raise_api_error(401, "unauthorized", "Invalid or revoked API key")
                    session.add(InferenceRequestRecord(
                        id=rid,
                        user_id=owner_user_id,
                        model=body.model,
                        prompt=body.prompt,
                        status="queued",
                        attempts=1,
                        created_at=utcnow(),
                    ))
        except HTTPException:
            job.cancelled = True
            g.reservations[replica["id"]] -= 1
            g.live.pop(rid, None)
            g.jobs.pop(rid, None)
            g.requests.pop(rid, None)
            g.counts["accepted"] -= 1
            raise
        except SQLAlchemyError:
            job.cancelled = True
            g.reservations[replica["id"]] -= 1
            g.live.pop(rid, None)
            g.jobs.pop(rid, None)
            g.requests.pop(rid, None)
            g.counts["accepted"] -= 1
            raise_api_error(500, "internal", "Could not persist the accepted request")

    async def output():
        events = asyncio.Queue()

        async def persist(**values):
            if owner_user_id is None:
                return
            async with g.db.sessions() as session:
                async with session.begin():
                    await session.execute(
                        update(InferenceRequestRecord)
                        .where(InferenceRequestRecord.id == rid)
                        .values(**values)
                    )

        async def produce():
            g.executions[rid] = asyncio.current_task()
            first = last = None
            token_count = 0
            gaps = []
            usage_count = None
            output_text = []
            try:
                if job.cancelled:
                    raise asyncio.CancelledError()
                record["status"] = "running"
                if owner_user_id is not None:
                    await persist(status="running", started_at=utcnow())
                await events.put(sse("metadata", {**record, "queue_ms": (time.monotonic() - arrival) * 1000}))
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
                                output_text.append(item.get("text", ""))
                                await events.put(sse("token", item))
                total_tokens = usage_count if usage_count is not None else token_count
                if first is None:
                    raise RuntimeError("Worker returned no output tokens")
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
                if owner_user_id is not None:
                    await persist(status="completed", finished_at=utcnow(), result_content="".join(output_text),
                                  finish_reason="length" if total_tokens >= body.max_tokens else "stop",
                                  output_tokens=total_tokens, error_code=None, error_message=None)
                await events.put(sse("complete", record))
            except asyncio.CancelledError:
                record["status"] = "cancelled"
                if owner_user_id is not None:
                    await persist(status="failed", finished_at=utcnow(), error_code="cancelled",
                                  error_message="Request was cancelled")
                if job.cancelled:
                    await events.put(sse("cancelled", {"id": rid, "status": "cancelled"}))
                else:
                    raise
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                record.update(status="failed", error=f"Inference failed: {type(exc).__name__}")
                if owner_user_id is not None:
                    await persist(status="failed", finished_at=utcnow(), error_code="internal",
                                  error_message=record["error"])
                await events.put(sse("error", {"id": rid, "message": record["error"]}))
            except SQLAlchemyError:
                record.update(status="failed", error="Inference result could not be persisted")
                logger.exception("Could not persist inference result %s", rid)
                await events.put(sse("error", {"id": rid, "message": record["error"]}))
            finally:
                g.reservations[replica["id"]] -= 1
                g.live.pop(rid, None)
                g.jobs.pop(rid, None)
                g.executions.pop(rid, None)
                await events.put(None)

        producer = asyncio.create_task(produce())
        try:
            while True:
                event = await events.get()
                if event is None:
                    break
                yield event
        except asyncio.CancelledError:
            if owner_user_id is None:
                producer.cancel()
            raise
        finally:
            if owner_user_id is None and not producer.done():
                producer.cancel()
    return StreamingResponse(output(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": rid})


@app.post("/v1/requests/{rid}/cancel")
async def cancel(rid: str, request: Request):
    g = request.app.state.gateway
    if not REQUEST_ID_PATTERN.fullmatch(rid):
        raise_api_error(400, "invalid_request", "Request ID must be URL-safe and at most 64 characters")
    principal = await authenticate(request)
    owner_user_id = principal.user_id
    if owner_user_id is None:
        raise_api_error(404, "not_found", "Request not found")
    # Queued requests may not have a database row yet. Their owner is recorded
    # in memory at admission; completed or otherwise persisted requests fall
    # back to the durable ownership query.
    if g.request_owners.get(rid) != owner_user_id:
        owned_record = await g.db.get_owned_request(rid, owner_user_id)
        if owned_record is None:
            raise_api_error(404, "not_found", "Request not found")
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
    principal = await authenticate(request)
    if principal.user_id is None:
        raise_api_error(404, "not_found", "Request not found")
    record = await request.app.state.gateway.db.get_owned_request(rid, principal.user_id)
    if record is None:
        raise_api_error(404, "not_found", "Request not found")
    return {
        "id": record.id,
        "status": record.status,
        "model": record.model,
        "conversation_id": record.conversation_id,
        "attempts": record.attempts,
        "created_at": timestamp(record.created_at),
        "started_at": timestamp(record.started_at),
        "finished_at": timestamp(record.finished_at),
        "result": (
            {"content": record.result_content, "finish_reason": record.finish_reason,
             "output_tokens": record.output_tokens}
            if record.status == "completed" else None
        ),
        "error": (
            {"code": record.error_code, "message": record.error_message}
            if record.status == "failed" else None
        ),
    }


@app.post("/v1/org/users", status_code=201)
async def create_user(body: CreateUserBody, request: Request):
    principal = await authenticate(request)
    if not principal.admin:
        raise_api_error(403, "forbidden", "Admin key required")
    name = body.name.strip()
    if not name:
        raise_api_error(400, "invalid_request", "User name must not be blank")
    user_id = uuid.uuid4().hex
    api_key = secrets.token_urlsafe(32)
    now = utcnow()
    async with request.app.state.gateway.db.sessions() as session:
        async with session.begin():
            session.add(User(id=user_id, name=name, created_at=now))
            session.add(ApiKey(key_hash=api_key_hash(api_key), user_id=user_id, created_at=now))
    return {"user_id": user_id, "api_key": api_key}


@app.delete("/v1/org/users/{user_id}", status_code=204)
async def delete_user(user_id: str, request: Request):
    principal = await authenticate(request)
    if not principal.admin:
        raise_api_error(403, "forbidden", "Admin key required")
    async with request.app.state.gateway.db.sessions() as session:
        async with session.begin():
            user = await session.get(User, user_id)
            if user is None or user.deleted_at is not None:
                raise_api_error(404, "not_found", "User not found")
            now = utcnow()
            user.deleted_at = now
            await session.execute(
                update(ApiKey)
                .where(ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
                .values(revoked_at=now)
            )
    return Response(status_code=204)


@app.get("/metrics")
async def metrics(request: Request):
    g = request.app.state.gateway
    lines = [f"inference_{k}_total {v}" for k, v in g.counts.items()]
    lines.append(f"inference_queue_depth {sum(not j.cancelled for j in g.queue)}")
    return Response("\n".join(lines) + "\n", media_type="text/plain")
