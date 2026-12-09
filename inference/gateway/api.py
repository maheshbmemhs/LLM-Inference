import asyncio
import hmac
import heapq
import json
import logging
import math
import os
import re
import secrets
import time
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import NoReturn

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..cache import SimulatedCache, token_ids
from ..persistence import (
    ApiKey,
    Conversation,
    ConversationContext,
    ConversationTurn,
    Database,
    HISTOGRAM_BUCKETS,
    InferenceRequestRecord,
    User,
    api_key_hash,
    increment_metrics,
    metric_observation,
    timestamp,
    utcnow,
)
from .prediction import Predictor
from .router import Router
from .scheduler import EDFScheduler, Job
from ..schemas import InferenceRequest, SLO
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
        if self.mode in {"gpu", "cpu"}:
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
    await g.db.create_schema()
    await g.db.recover_interrupted_requests()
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


@app.exception_handler(StarletteHTTPException)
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
            response = await contract_http_error(request, exc)
        else:
            response = await call_next(request)
    else:
        response = await call_next(request)
    if request.url.path in ("/v1/chat/completions", "/v1/infer") and (
        400 <= response.status_code < 500 or response.status_code == 503
    ):
        gateway = request.app.state.gateway
        await gateway.db.increment_metrics({"rejected": 1})
        gateway.counts["rejected"] += 1
    return response


@app.get("/health")
async def health(request: Request):
    gateway = request.app.state.gateway
    replicas = gateway.registry.get("replicas", [])
    now = time.time()
    if gateway.registry_error or not replicas or any(
        replica.get("state") != "ready"
        or now - replica.get("heartbeat", 0) > 10
        for replica in replicas
    ) or any(
        sum(replica.get("model") == model_id for replica in replicas) < model["min_replicas"]
        for model_id, model in gateway.models.items()
    ):
        raise_api_error(503, "unavailable", "Not all configured workers are ready")
    return {"status": "ready"}

@app.get("/v1/models")
async def models(request: Request, details: bool = False):
    g = request.app.state.gateway
    return JSONResponse({
        "object": "list",
        "data": [
            {"id": model["id"], "object": "model", "owned_by": "inference",
             **({"context_limit": model["context_limit"],
                 "max_output_tokens": model["max_output_tokens"]} if details else {})}
            for model in g.models.values()
        ],
    }, headers={"X-Inference-Mode": g.mode})


async def watch_worker(gateway, job, replica, producer):
    failures = 0
    while True:
        await asyncio.sleep(1)
        try:
            response = await gateway.client.get(replica["endpoint"] + "/health", timeout=3)
            response.raise_for_status()
            failures = 0
        except httpx.HTTPError:
            failures += 1
            if failures >= 2:
                job.worker_failed = True
                producer.cancel()
                return


def _chat_error(status_code: int, code: str, message: str) -> NoReturn:
    raise_api_error(status_code, code, message)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except (ValueError, json.JSONDecodeError):
        _chat_error(400, "invalid_request", "Malformed request body")
    if not isinstance(body, dict):
        _chat_error(400, "invalid_request", "Request body must be an object")

    g = request.app.state.gateway
    model_id = body.get("model")
    if not isinstance(model_id, str) or not model_id:
        _chat_error(400, "invalid_request", "model must be a non-empty string")
    model = g.models.get(model_id) if isinstance(model_id, str) else None
    if model is None:
        _chat_error(404, "model_not_found", "The requested model is not available")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        _chat_error(400, "invalid_request", "messages must be a non-empty array")
    parsed_messages = []
    for message in messages:
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or message["role"] not in {"system", "user", "assistant"}
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            or len(message["content"]) > 100000
        ):
            _chat_error(400, "invalid_request", "Each message needs a supported role and string content")
        parsed_messages.append({"role": message["role"], "content": message["content"]})

    stream = body.get("stream", False)
    ignore_eos = body.get("ignore_eos", False)
    max_tokens = body.get("max_tokens", min(200, model["max_output_tokens"]))
    temperature = body.get("temperature")
    top_p = body.get("top_p")
    seed = body.get("seed")
    routing_metadata = body.get("include_routing_metadata", False)
    if not isinstance(stream, bool) or not isinstance(ignore_eos, bool):
        _chat_error(400, "invalid_request", "stream and ignore_eos must be booleans")
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or not 1 <= max_tokens <= min(model["max_output_tokens"], 32768)
    ):
        _chat_error(400, "invalid_request", "max_tokens is outside the supported range")
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2
    ):
        _chat_error(400, "invalid_request", "temperature must be between 0 and 2")
    if top_p is not None and (
        isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1
    ):
        _chat_error(400, "invalid_request", "top_p must be greater than 0 and at most 1")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        _chat_error(400, "invalid_request", "seed must be an integer")
    if not isinstance(routing_metadata, bool) or (routing_metadata and not stream):
        _chat_error(400, "invalid_request", "include_routing_metadata requires streaming")
    try:
        slo = SLO.model_validate(body.get("slo", {"ttft_ms": 300000, "tpot_ms": 30000}))
    except ValueError:
        _chat_error(400, "invalid_request", "slo requires positive ttft_ms and tpot_ms targets")

    principal = await authenticate(request, optional=True)
    conversation_id = body.get("conversation_id")
    if conversation_id is not None and (
        not isinstance(conversation_id, str) or not REQUEST_ID_PATTERN.fullmatch(conversation_id)
    ):
        _chat_error(400, "invalid_request", "conversation_id must be URL-safe and at most 64 characters")
    if conversation_id is not None and principal is None:
        _chat_error(401, "unauthorized", "Conversations require an API key")
    if principal is not None and principal.user_id is None:
        _chat_error(401, "unauthorized", "A user API key is required for chat")
    if conversation_id is not None and (
        len(parsed_messages) != 1 or parsed_messages[0]["role"] != "user"
    ):
        _chat_error(400, "invalid_request", "A conversation turn must contain exactly one user message")

    user_message = next(
        (message["content"] for message in reversed(parsed_messages) if message["role"] == "user"),
        None,
    )
    if user_message is None:
        _chat_error(400, "invalid_request", "At least one user message is required")
    context_messages = parsed_messages
    context_turn_count = None
    if conversation_id is not None:
        async with g.db.sessions() as session:
            conversation = await session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == principal.user_id,
                )
            )
            if conversation is None:
                _chat_error(404, "not_found", "Conversation not found")
            turns = (
                await session.execute(
                    select(ConversationTurn, ConversationContext.initial_messages)
                    .outerjoin(ConversationContext, ConversationContext.turn_id == ConversationTurn.id)
                    .where(ConversationTurn.conversation_id == conversation_id)
                    .order_by(ConversationTurn.turn_index)
                )
            ).all()
            if any(turn.status in {"queued", "running"} for turn, _ in turns):
                _chat_error(409, "conversation_busy", "A turn in this conversation is still active")
            context_turn_count = len(turns)
            context_messages = []
            for turn, initial_messages in turns:
                if turn.status != "completed" or turn.assistant_message is None:
                    if initial_messages:
                        context_messages.extend(
                            message for message in json.loads(initial_messages)
                            if message["role"] == "system"
                        )
                    continue
                if initial_messages:
                    context_messages.extend(json.loads(initial_messages))
                else:
                    context_messages.append({"role": "user", "content": turn.user_message})
                context_messages.append({"role": "assistant", "content": turn.assistant_message})
            context_messages.extend(parsed_messages)
    prompt = "\n".join(f"{message['role']}: {message['content']}" for message in context_messages)
    if len(prompt) > 100000:
        _chat_error(400, "invalid_request", "Combined message context is too long")

    new_conversation = False
    if conversation_id is None and principal is not None:
        conversation_id = uuid.uuid4().hex
        new_conversation = True

    legacy_body = InferenceRequest(
        model=model_id,
        prompt=prompt,
        max_tokens=max_tokens,
        slo=slo,
    )
    request.state.contract_chat = True
    request.state.chat_conversation_id = conversation_id
    request.state.chat_user_message = user_message or prompt
    request.state.chat_messages = context_messages
    request.state.chat_initial_messages = parsed_messages if new_conversation else None
    request.state.chat_new_conversation = new_conversation
    request.state.chat_context_turn_count = context_turn_count
    request.state.chat_generation = {
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "ignore_eos": ignore_eos,
    }
    response = await infer(legacy_body, request)
    if response.status_code != 200:
        return response

    request_id = response.headers["X-Request-ID"]
    async def openai_events():
        event_name = "message"
        pending = None
        completed = False

        def chunk(text, finish_reason):
            result = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}],
            }
            if conversation_id:
                result["conversation_id"] = conversation_id
            return f"data: {json.dumps(result)}\n\n"

        async for raw in response.body_iterator:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            for line in raw.splitlines():
                if line.startswith("event: "):
                    event_name = line[7:]
                elif line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        continue
                    try:
                        item = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if event_name in {"metadata", "complete"} and routing_metadata:
                        yield f"event: routing\ndata: {json.dumps(item)}\n\n"
                    if event_name == "token":
                        if pending is not None:
                            yield chunk(pending, None)
                        pending = item.get("text", "")
                    elif event_name == "complete":
                        finish_reason = item.get(
                            "finish_reason",
                            "length" if item.get("completion_tokens", 0) >= max_tokens else "stop",
                        )
                        yield chunk(pending or "", finish_reason)
                        pending = None
                        completed = True
                    elif event_name == "error":
                        yield f"data: {json.dumps({'error': {'code': 'internal', 'message': item.get('message', 'Inference failed')}})}\n\n"
                        return
                    elif event_name == "cancelled":
                        yield f"data: {json.dumps({'error': {'code': 'internal', 'message': 'Request cancelled'}})}\n\n"
                        return
        if completed:
            yield "data: [DONE]\n\n"
        else:
            yield f"data: {json.dumps({'error': {'code': 'internal', 'message': 'Inference stream ended unexpectedly'}})}\n\n"

    if stream:
        return StreamingResponse(
            openai_events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-ID": request_id,
                **({"X-Conversation-Id": conversation_id} if conversation_id else {}),
            },
        )

    async def non_streaming_body():
        collected = []
        finish_reason = "length"
        async for event in openai_events():
            data = event.removeprefix("data: ").strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                yield json.dumps(chunk)
                return
            choice = chunk["choices"][0]
            collected.append(choice["delta"].get("content", ""))
            if choice["finish_reason"] is not None:
                finish_reason = choice["finish_reason"]
        yield json.dumps({
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(collected)}, "finish_reason": finish_reason}],
        })

    return StreamingResponse(
        non_streaming_body(),
        media_type="application/json",
        headers={
            "X-Request-ID": request_id,
            **({"X-Conversation-Id": conversation_id} if conversation_id else {}),
        },
    )


@app.post("/v1/infer")
async def infer(body: InferenceRequest, request: Request):
    g = request.app.state.gateway
    contract_chat = bool(getattr(request.state, "contract_chat", False))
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
    messages = (
        request.state.chat_messages if contract_chat
        else [{"role": "user", "content": body.prompt}]
    )
    tokens = token_ids(body.prompt) if g.mode == "simulation" else await asyncio.to_thread(
        g.tokenizers[body.model].apply_chat_template,
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if isinstance(tokens, Mapping):
        tokens = tokens["input_ids"]
    if not tokens or body.max_tokens > model["max_output_tokens"] or len(tokens) + body.max_tokens > model["context_limit"]:
        raise HTTPException(422, "Prompt/output exceeds model limits or prompt is blank")
    if contract_chat:
        candidates = [
            replica for replica in g.registry["replicas"]
            if replica["state"] == "ready" and replica["model"] == model["id"]
            and replica["revision"] == model["revision"]
            and time.time() - replica["heartbeat"] < 10
        ]

        async def worker_ready(replica):
            try:
                response = await g.client.get(replica["endpoint"] + "/health", timeout=2)
                response.raise_for_status()
                return True
            except httpx.HTTPError:
                replica["state"] = "pending"
                return False

        if g.registry_error or not candidates or not any(await asyncio.gather(
            *(worker_ready(replica) for replica in candidates)
        )):
            raise_api_error(503, "unavailable", "No model worker is ready")
    if sum(record["status"] == "queued" for record in g.live.values()) >= g.limit:
        raise HTTPException(429, "Request queue full", headers={"Retry-After": "1"})
    rid = request.headers.get("X-Request-ID", uuid.uuid4().hex)
    if not REQUEST_ID_PATTERN.fullmatch(rid):
        raise HTTPException(400, "X-Request-ID must be URL-safe and at most 64 characters")
    if rid in g.requests or rid in g.live:
        raise HTTPException(409, "Duplicate request ID")
    g.sequence += 1
    job = Job(arrival + body.slo.ttft_ms / 1000, g.sequence, rid, body, tokens, arrival, asyncio.get_running_loop().create_future())
    created_at = utcnow()
    conversation_id = getattr(request.state, "chat_conversation_id", None)
    user_prompt = getattr(request.state, "chat_user_message", body.prompt)
    record = {"id": rid, "model": body.model, "conversation_id": conversation_id,
              "arrival": time.time(), "status": "queued", "mode": g.mode,
              "slo": body.slo.model_dump(), "prompt_tokens": len(tokens), "max_tokens": body.max_tokens}
    g.live[rid] = record
    g.jobs[rid] = job
    if owner_user_id is not None:
        g.record(record, owner_user_id)
    g.arrivals.append(time.time())
    g.counts["accepted"] += 1
    g.counts["input_tokens"] += len(tokens)
    if not contract_chat:
        heapq.heappush(g.queue, job)
    async def persist_acceptance():
        try:
            async with g.db.sessions() as session:
                async with session.begin():
                    await session.execute(text("BEGIN IMMEDIATE"))
                    if owner_user_id is not None:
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
                        if conversation_id:
                            if getattr(request.state, "chat_new_conversation", False):
                                session.add(Conversation(
                                    id=conversation_id, user_id=owner_user_id,
                                    created_at=created_at, updated_at=created_at,
                                ))
                                await session.flush()
                            active_turn = await session.scalar(
                                select(ConversationTurn.id).where(
                                    ConversationTurn.conversation_id == conversation_id,
                                    ConversationTurn.status.in_(("queued", "running")),
                                ).limit(1)
                            )
                            if active_turn is not None:
                                raise_api_error(409, "conversation_busy", "A turn in this conversation is still active")
                            expected_count = getattr(request.state, "chat_context_turn_count", None)
                            if expected_count is not None:
                                current_count = await session.scalar(
                                    select(func.count()).select_from(ConversationTurn).where(
                                        ConversationTurn.conversation_id == conversation_id
                                    )
                                )
                                if current_count != expected_count:
                                    raise_api_error(409, "conversation_busy", "Conversation changed; retry the turn")
                        session.add(InferenceRequestRecord(
                            id=rid,
                            user_id=owner_user_id,
                            conversation_id=conversation_id,
                            model=body.model,
                            prompt=user_prompt,
                            status="queued",
                            attempts=1,
                            created_at=created_at,
                        ))
                        if conversation_id:
                            await session.flush()
                            turn_index = await session.scalar(
                                select(func.count()).select_from(ConversationTurn).where(
                                    ConversationTurn.conversation_id == conversation_id
                                )
                            )
                            turn_id = uuid.uuid4().hex
                            session.add(
                                ConversationTurn(
                                    id=turn_id,
                                    conversation_id=conversation_id,
                                    request_id=rid,
                                    turn_index=turn_index or 0,
                                    user_message=user_prompt,
                                    assistant_message=None,
                                    status="queued",
                                )
                            )
                            if contract_chat and request.state.chat_initial_messages is not None:
                                await session.flush()
                                session.add(ConversationContext(
                                    turn_id=turn_id,
                                    initial_messages=json.dumps(request.state.chat_initial_messages),
                                ))
                            await session.execute(
                                update(Conversation)
                                .where(Conversation.id == conversation_id)
                                .values(updated_at=created_at)
                            )
                    await increment_metrics(session, {"input_tokens": len(tokens), "inflight": 1})
        except HTTPException:
            job.cancelled = True
            if (
                job.reserved
                and job.assigned.done()
                and not job.assigned.cancelled()
                and job.assigned.exception() is None
            ):
                reserved_replica, _ = job.assigned.result()
                g.reservations[reserved_replica["id"]] -= 1
                job.reserved = False
            g.live.pop(rid, None)
            g.jobs.pop(rid, None)
            g.requests.pop(rid, None)
            g.request_owners.pop(rid, None)
            g.counts["accepted"] -= 1
            g.counts["input_tokens"] -= len(tokens)
            raise
        except SQLAlchemyError:
            job.cancelled = True
            if (
                job.reserved
                and job.assigned.done()
                and not job.assigned.cancelled()
                and job.assigned.exception() is None
            ):
                reserved_replica, _ = job.assigned.result()
                g.reservations[reserved_replica["id"]] -= 1
                job.reserved = False
            g.live.pop(rid, None)
            g.jobs.pop(rid, None)
            g.requests.pop(rid, None)
            g.request_owners.pop(rid, None)
            g.counts["accepted"] -= 1
            g.counts["input_tokens"] -= len(tokens)
            raise_api_error(500, "internal", "Could not persist the accepted request")

    if contract_chat:
        await persist_acceptance()
        heapq.heappush(g.queue, job)
        replica = prediction = None
    else:
        # Keep the legacy endpoint's admission timeout semantics.
        try:
            while not job.assigned.done():
                if await request.is_disconnected():
                    raise asyncio.CancelledError()
                if time.monotonic() - arrival > g.queue_timeout:
                    record["status"] = "failed"
                    record["error"] = "No worker available before queue timeout"
                    raise HTTPException(503, record["error"])
                await asyncio.sleep(.02)
            replica, prediction = job.assigned.result()
        except (asyncio.CancelledError, HTTPException):
            job.cancelled = True
            if job.assigned.done() and not job.assigned.cancelled() and job.assigned.exception() is None:
                r, _ = job.assigned.result()
                g.reservations[r["id"]] -= 1
                job.reserved = False
            if record["status"] != "failed":
                record["status"] = "cancelled"
            g.live.pop(rid, None)
            g.jobs.pop(rid, None)
            raise
        await persist_acceptance()

    async def output():
        events = asyncio.Queue()

        async def persist(*, metric_changes=None, **values):
            async with g.db.sessions() as session:
                async with session.begin():
                    if owner_user_id is not None:
                        status = values.get("status")
                        allowed = ("queued", "running") if status == "running" else ("running",)
                        result = await session.execute(
                            update(InferenceRequestRecord)
                            .where(
                                InferenceRequestRecord.id == rid,
                                InferenceRequestRecord.status.in_(allowed),
                            )
                            .values(**values)
                        )
                        if result.rowcount != 1:
                            raise RuntimeError("Illegal request status transition")
                        if conversation_id:
                            turn_values = {"status": values["status"]} if "status" in values else {}
                            if "result_content" in values:
                                turn_values["assistant_message"] = values["result_content"]
                            if turn_values:
                                await session.execute(
                                    update(ConversationTurn)
                                    .where(ConversationTurn.request_id == rid)
                                    .values(**turn_values)
                                )
                    await increment_metrics(session, metric_changes)

        async def produce():
            nonlocal replica, prediction
            g.executions[rid] = asyncio.current_task()
            watchdog = None
            first = last = None
            token_count = 0
            gaps = []
            usage_count = None
            worker_finish_reason = None
            worker_finished = False
            output_text = []
            started_persisted = False
            try:
                if job.cancelled:
                    raise asyncio.CancelledError()
                if contract_chat:
                    while not job.assigned.done():
                        if owner_user_id is None and await request.is_disconnected():
                            raise asyncio.CancelledError()
                        if time.monotonic() - arrival > g.queue_timeout:
                            job.cancelled = True
                            record["status"] = "running"
                            if owner_user_id is not None:
                                await persist(status="running", started_at=utcnow())
                                started_persisted = True
                            raise RuntimeError("No worker available before queue timeout")
                        await asyncio.sleep(.02)
                    if job.cancelled:
                        raise asyncio.CancelledError()
                    replica, prediction = job.assigned.result()
                record["status"] = "running"
                if owner_user_id is not None:
                    await persist(status="running", started_at=utcnow())
                    started_persisted = True
                watchdog = asyncio.create_task(watch_worker(g, job, replica, asyncio.current_task()))
                await events.put(sse("metadata", {**record, "queue_ms": (time.monotonic() - arrival) * 1000}))
                payload = {**body.model_dump(), "prediction": prediction, "token_ids": tokens}
                if contract_chat:
                    payload.update(request.state.chat_generation)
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
                            if event == "end":
                                worker_finished = True
                                worker_finish_reason = item.get("finish_reason")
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
                if not worker_finished:
                    raise RuntimeError("Worker stream ended before completion")
                total_tokens = usage_count if usage_count is not None else token_count
                tpot = (last - first) * 1000 / (total_tokens - 1) if first is not None and total_tokens > 1 and gaps else None
                record.update(status="completed", completion_tokens=total_tokens, actual_tpot_ms=tpot,
                              inter_chunk_ms=gaps[-1000:], token_timing="tokens" if g.mode == "simulation" else "stream chunks; TPOT uses usage count",
                              completed_at=time.time(),
                              finish_reason=(
                                  worker_finish_reason
                                  if worker_finish_reason in {"stop", "length"}
                                  else "length" if total_tokens >= body.max_tokens else "stop"
                              ))
                record["slo_met"] = first is not None and record["actual_ttft_ms"] <= body.slo.ttft_ms and (tpot is None or tpot <= body.slo.tpot_ms)
                record["prediction_error_ms"] = record.get("actual_ttft_ms", 0) - prediction["ttft_ms"]
                elapsed = time.monotonic() - arrival
                changes = {
                    "completed": 1, "inflight": -1, "output_tokens": total_tokens,
                    **metric_observation("e2e", elapsed),
                }
                if first is not None:
                    changes.update(metric_observation("ttft", first - arrival))
                await persist(status="completed", finished_at=utcnow(), result_content="".join(output_text),
                              finish_reason=record["finish_reason"], output_tokens=total_tokens,
                              error_code=None, error_message=None, metric_changes=changes)
                g.counts["output_tokens"] += total_tokens
                if g.mode == "simulation" and first is not None:
                    g.cache.put(model["id"] + ":" + model["revision"], tokens, replica["id"])
                g.counts["completed"] += 1
                g.counts["slo_met"] += int(record["slo_met"])
                await events.put(sse("complete", record))
            except asyncio.CancelledError:
                record["status"] = "failed" if job.worker_failed else "cancelled"
                g.counts["failed"] += 1
                if owner_user_id is not None and not started_persisted:
                    await persist(status="running", started_at=utcnow())
                    started_persisted = True
                await persist(status="failed", finished_at=utcnow(),
                              error_code="internal" if job.worker_failed else "cancelled",
                              error_message="Worker became unavailable" if job.worker_failed else "Request was cancelled",
                              metric_changes={"failed": 1, "inflight": -1})
                if job.worker_failed:
                    await events.put(sse("error", {"id": rid, "message": "Worker became unavailable"}))
                elif job.cancelled:
                    await events.put(sse("cancelled", {"id": rid, "status": "cancelled"}))
                else:
                    raise
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                logger.exception("Inference request %s failed", rid)
                record.update(status="failed", error=f"Inference failed: {type(exc).__name__}")
                g.counts["failed"] += 1
                if owner_user_id is not None and not started_persisted:
                    await persist(status="running", started_at=utcnow())
                await persist(status="failed", finished_at=utcnow(), error_code="internal",
                              error_message=record["error"], metric_changes={"failed": 1, "inflight": -1})
                await events.put(sse("error", {"id": rid, "message": record["error"]}))
            except SQLAlchemyError:
                record.update(status="failed", error="Inference result could not be persisted")
                g.counts["failed"] += 1
                logger.exception("Could not persist inference result %s", rid)
                await events.put(sse("error", {"id": rid, "message": record["error"]}))
            finally:
                if watchdog is not None:
                    watchdog.cancel()
                    with suppress(asyncio.CancelledError):
                        await watchdog
                if (
                    job.reserved
                    and job.assigned.done()
                    and not job.assigned.cancelled()
                    and job.assigned.exception() is None
                ):
                    reserved_replica, _ = job.assigned.result()
                    g.reservations[reserved_replica["id"]] -= 1
                    job.reserved = False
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
        elif (
            job.reserved
            and job.assigned.done()
            and not job.assigned.cancelled()
            and job.assigned.exception() is None
        ):
            replica, _ = job.assigned.result()
            g.reservations[replica["id"]] -= 1
            job.reserved = False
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


@app.get("/v1/admin/dashboard")
async def admin_dashboard(request: Request):
    principal = await authenticate(request)
    if not principal.admin:
        raise_api_error(403, "forbidden", "Admin key required")
    gateway = request.app.state.gateway
    overview = await dashboard(request)
    # Only authenticated requests enter this bounded in-memory trace index.
    # Prompts, outputs and API keys are never included in these records.
    overview["requests"] = list(gateway.requests.values())[-1000:][::-1]
    return overview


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


@app.get("/v1/history")
async def history(request: Request, limit: int = 50, before: str | None = None):
    principal = await authenticate(request)
    if principal.user_id is None:
        raise_api_error(401, "unauthorized", "A user API key is required")
    if not 1 <= limit <= 200:
        _chat_error(400, "invalid_request", "limit must be between 1 and 200")

    async with request.app.state.gateway.db.sessions() as session:
        query = select(InferenceRequestRecord).where(
            InferenceRequestRecord.user_id == principal.user_id
        )
        if before is not None:
            cursor = await session.scalar(
                select(InferenceRequestRecord).where(
                    InferenceRequestRecord.id == before,
                    InferenceRequestRecord.user_id == principal.user_id,
                )
            )
            if cursor is None:
                _chat_error(404, "not_found", "Request not found")
            query = query.where(
                (InferenceRequestRecord.created_at < cursor.created_at)
                | (
                    (InferenceRequestRecord.created_at == cursor.created_at)
                    & (InferenceRequestRecord.id < cursor.id)
                )
            )
        records = (
            await session.execute(
                query.order_by(
                    InferenceRequestRecord.created_at.desc(),
                    InferenceRequestRecord.id.desc(),
                ).limit(limit + 1)
            )
        ).scalars().all()

    has_more = len(records) > limit
    records = records[:limit]
    return {
        "items": [
            {
                "id": record.id,
                "conversation_id": record.conversation_id,
                "status": record.status,
                "created_at": timestamp(record.created_at),
                "finished_at": timestamp(record.finished_at),
                "prompt": record.prompt,
                "result": record.result_content if record.status == "completed" else None,
            }
            for record in records
        ],
        "next_before": records[-1].id if has_more and records else None,
    }


@app.get("/v1/conversations")
async def list_conversations(
    request: Request, limit: int = 50, before: str | None = None, include: str | None = None,
):
    principal = await authenticate(request)
    if principal.user_id is None:
        raise_api_error(401, "unauthorized", "A user API key is required")
    if not 1 <= limit <= 200:
        _chat_error(400, "invalid_request", "limit must be between 1 and 200")
    async with request.app.state.gateway.db.sessions() as session:
        first_prompt = (
            select(func.substr(ConversationTurn.user_message, 1, 100))
            .where(ConversationTurn.conversation_id == Conversation.id)
            .order_by(ConversationTurn.turn_index)
            .limit(1)
            .scalar_subquery()
        )
        query = select(Conversation, first_prompt).where(Conversation.user_id == principal.user_id)
        if before is not None:
            cursor = await session.scalar(
                select(Conversation).where(
                    Conversation.id == before, Conversation.user_id == principal.user_id,
                )
            )
            if cursor is None:
                _chat_error(404, "not_found", "Conversation not found")
            query = query.where(
                (Conversation.updated_at < cursor.updated_at)
                | ((Conversation.updated_at == cursor.updated_at) & (Conversation.id < cursor.id))
            )
        conversations = (await session.execute(
            query.order_by(Conversation.updated_at.desc(), Conversation.id.desc()).limit(limit + 1)
        )).all()
        selected = None
        if include is not None:
            selected = (await session.execute(
                select(Conversation, first_prompt).where(
                    Conversation.user_id == principal.user_id, Conversation.id == include,
                )
            )).one_or_none()
            if selected is None:
                _chat_error(404, "not_found", "Conversation not found")
    has_more = len(conversations) > limit
    conversations = conversations[:limit]

    def summary(row):
        conversation, preview = row
        return {"id": conversation.id, "created_at": timestamp(conversation.created_at),
                "updated_at": timestamp(conversation.updated_at), "preview": preview}

    response = {
        "items": [summary(row) for row in conversations],
        "next_before": conversations[-1][0].id if has_more else None,
    }
    if selected is not None:
        response["selected"] = summary(selected)
    return response


@app.get("/v1/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request):
    principal = await authenticate(request)
    if principal.user_id is None:
        _chat_error(404, "not_found", "Conversation not found")
    async with request.app.state.gateway.db.sessions() as session:
        conversation = await session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == principal.user_id,
            )
        )
        if conversation is None:
            _chat_error(404, "not_found", "Conversation not found")
        turns = (
            await session.execute(
                select(ConversationTurn)
                .where(ConversationTurn.conversation_id == conversation_id)
                .order_by(ConversationTurn.turn_index)
            )
        ).scalars().all()
    return {
        "id": conversation_id,
        "turns": [
            {
                "request_id": turn.request_id,
                "user_message": turn.user_message,
                "assistant_message": turn.assistant_message,
                "status": turn.status,
            }
            for turn in turns
        ],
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
            await session.flush()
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
    values = await g.db.metrics()
    lines = [
        "# HELP llm_requests_total Requests by outcome.",
        "# TYPE llm_requests_total counter",
        f'llm_requests_total{{outcome="completed"}} {values.get("completed", 0):g}',
        f'llm_requests_total{{outcome="failed"}} {values.get("failed", 0):g}',
        f'llm_requests_total{{outcome="rejected"}} {values.get("rejected", 0):g}',
        "# HELP llm_input_tokens_total Input tokens accepted for inference.",
        "# TYPE llm_input_tokens_total counter",
        f'llm_input_tokens_total {values.get("input_tokens", 0):g}',
        "# HELP llm_output_tokens_total Output tokens generated.",
        "# TYPE llm_output_tokens_total counter",
        f'llm_output_tokens_total {values.get("output_tokens", 0):g}',
    ]

    for metric_name, key, help_text in (
        ("llm_ttft_seconds", "ttft", "Time to first generated token."),
        ("llm_e2e_latency_seconds", "e2e", "End-to-end inference latency."),
    ):
        lines.extend((f"# HELP {metric_name} {help_text}", f"# TYPE {metric_name} histogram"))
        for bound in HISTOGRAM_BUCKETS:
            count = values.get(f"{key}.bucket.{bound:g}", 0)
            lines.append(f'{metric_name}_bucket{{le="{bound:g}"}} {count:g}')
        count = values.get(f"{key}.count", 0)
        lines.append(f'{metric_name}_bucket{{le="+Inf"}} {count:g}')
        lines.append(f'{metric_name}_sum {values.get(f"{key}.sum", 0):.9f}')
        lines.append(f"{metric_name}_count {count:g}")

    lines.extend(
        (
            "# HELP llm_queue_depth Number of queued requests.",
            "# TYPE llm_queue_depth gauge",
            f"llm_queue_depth {sum(not job.cancelled for job in g.queue)}",
            "# HELP llm_worker_up Whether a worker is ready to serve.",
            "# TYPE llm_worker_up gauge",
        )
    )
    now = time.time()
    for replica in g.registry.get("replicas", []):
        worker_up = int(
            replica.get("state") == "ready"
            and now - replica.get("heartbeat", 0) <= 10
        )
        component_id = str(replica.get("component_id", replica.get("id", "unknown"))).replace('"', '\\"')
        lines.append(f'llm_worker_up{{component="{component_id}"}} {worker_up}')

    lines.extend(
        (
            "# HELP llm_gpu_energy_joules_total GPU energy consumed in joules.",
            "# TYPE llm_gpu_energy_joules_total counter",
        )
    )
    if os.getenv("SUT_GPU_METRICS") == "1":
        async def energy_sample(replica):
            try:
                response = await g.client.get(replica["endpoint"] + "/gpu-energy", timeout=2)
                response.raise_for_status()
                sample = response.json()
                if (
                    not str(sample["gpu"]).isascii() or not str(sample["gpu"]).isdigit()
                    or isinstance(sample["joules"], bool)
                    or not isinstance(sample["joules"], (int, float))
                    or not math.isfinite(sample["joules"]) or sample["joules"] < 0
                ):
                    raise ValueError("Invalid GPU energy sample")
                return str(sample["gpu"]), sample["joules"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                logger.warning("GPU energy sample unavailable for %s: %s", replica.get("id"), exc)
                return None

        samples = await asyncio.gather(*(energy_sample(r) for r in g.registry.get("replicas", [])))
        readings = dict(sample for sample in samples if sample is not None)
        for gpu in os.getenv("SUT_GPU_IDS", "").split(","):
            if gpu:
                if not gpu.isascii() or not gpu.isdigit():
                    raise ValueError("Invalid GPU index in SUT_GPU_IDS")
                readings.setdefault(gpu, "NaN")
        lines.extend(
            f'llm_gpu_energy_joules_total{{gpu="{gpu}"}} {value}'
            for gpu, value in readings.items()
        )
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
    nvml_initialized = False
    try:
        import pynvml

        pynvml.nvmlInit()
        nvml_initialized = True
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
        gpu_labels = [value.strip() for value in visible.split(",") if value.strip()]
        for index in range(pynvml.nvmlDeviceGetCount()):
            label = gpu_labels[index] if index < len(gpu_labels) else str(index)
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            try:
                energy_joules = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000
            except pynvml.NVMLError as exc:
                logger.warning("GPU energy counter unavailable for GPU %s: %s", label, exc)
                continue
            lines.append(f'llm_gpu_energy_joules_total{{gpu="{label}"}} {energy_joules:.3f}')
    except ImportError:
        logger.info("NVML is unavailable; GPU energy samples are not exported")
    except pynvml.NVMLError as exc:
        logger.warning("Could not read GPU energy counters: %s", exc)
    finally:
        if nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError as exc:
                logger.warning("Could not shut down NVML: %s", exc)
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
