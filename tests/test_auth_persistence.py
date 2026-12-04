import asyncio
import json
import time

import httpx
import pytest
from alembic import command
from alembic.config import Config

from inference.gateway import Gateway, app
from inference.persistence import ApiKey, Conversation, Database, InferenceRequestRecord, api_key_hash, database_url
from sqlalchemy import select


def test_database_url_rejects_non_sqlite_backend(monkeypatch, tmp_path):
    configured_url = "postgresql+asyncpg://test-user@state:5432/inference"
    monkeypatch.setenv("INFERENCE_DATABASE_URL", configured_url)
    monkeypatch.setenv("INFERENCE_DB_PATH", str(tmp_path / "unused.db"))

    with pytest.raises(ValueError, match="sqlite\\+aiosqlite"):
        database_url()


def test_database_url_defaults_to_local_sqlite(monkeypatch, tmp_path):
    monkeypatch.delenv("INFERENCE_DATABASE_URL", raising=False)
    path = tmp_path / "inference.db"
    monkeypatch.setenv("INFERENCE_DB_PATH", str(path))

    assert database_url() == f"sqlite+aiosqlite:///{path}"


async def test_existing_database_gains_new_tables_without_losing_data(monkeypatch, tmp_path):
    monkeypatch.delenv("INFERENCE_DATABASE_URL", raising=False)
    monkeypatch.setenv("INFERENCE_DB_PATH", str(tmp_path / "existing.db"))
    config = Config("alembic.ini")
    command.upgrade(config, "0001_local_user_inference")
    database = Database()
    try:
        await database.create_schema()
        await database.increment_metrics({"completed": 1})
        command.upgrade(config, "head")
        assert (await database.metrics())["completed"] == 1
    finally:
        await database.close()


@pytest.fixture
async def auth_setup(tmp_path, monkeypatch):
    monkeypatch.delenv("INFERENCE_DATABASE_URL", raising=False)
    monkeypatch.setenv("INFERENCE_DB_PATH", str(tmp_path / "inference.db"))
    monkeypatch.setenv("GATEWAY_ADMIN_API_KEY", "test-admin-key")
    g = Gateway()
    await g.db.create_schema()
    app.state.gateway = g
    model = next(iter(g.models.values()))
    g.registry["replicas"] = [{
        "id": "r1", "model": model["id"], "revision": model["revision"], "node": "n1",
        "profile": "1g.10gb", "endpoint": "http://worker", "state": "ready", "active": 0,
        "queue_ms": 0, "heartbeat": time.time(),
    }]

    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        body = json.loads(request.content)
        events = "".join(
            "event: token\ndata: " + json.dumps({"text": f"token{i} ", "tokens": 1}) + "\n\n"
            for i in range(body["max_tokens"])
        )
        return httpx.Response(200, text=events + "event: end\ndata: {}\n\n")

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    dispatcher = asyncio.create_task(g.dispatch())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield g, client, {
            "model": model["id"], "prompt": "remember this prompt", "max_tokens": 2,
            "slo": {"ttft_ms": 500, "tpot_ms": 50},
        }
    dispatcher.cancel()
    with pytest.raises(asyncio.CancelledError):
        await dispatcher
    await g.client.aclose()
    await g.db.close()


async def create_user(client, *, key="test-admin-key", name="Alice"):
    return await client.post(
        "/v1/org/users",
        headers={"Authorization": f"Bearer {key}"},
        json={"name": name},
    )


async def test_user_creation_and_admin_authorization(auth_setup):
    _g, client, _body = auth_setup
    response = await create_user(client)
    assert response.status_code == 201
    created = response.json()
    assert created["user_id"]
    assert len(created["api_key"]) > 30
    async with _g.db.sessions() as session:
        stored_key = await session.get(ApiKey, api_key_hash(created["api_key"]))
        assert stored_key is not None
        assert stored_key.key_hash != created["api_key"]

    forbidden = await create_user(client, key=created["api_key"], name="Bob")
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"
    assert (await create_user(client, key="invalid")).status_code == 401


async def test_authenticated_request_is_persisted_and_survives_gateway_restart(auth_setup):
    g, client, body = auth_setup
    created = (await create_user(client)).json()
    key = created["api_key"]

    response = await client.post("/v1/infer", json=body, headers={"Authorization": f"Bearer {key}"})
    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    detail = await client.get(f"/v1/requests/{request_id}", headers={"Authorization": f"Bearer {key}"})
    assert detail.status_code == 200
    assert detail.json()["status"] == "completed"
    assert detail.json()["result"] == {
        "content": "token0 token1 ", "finish_reason": "length", "output_tokens": 2,
    }

    async with g.db.sessions() as session:
        record = await session.get(InferenceRequestRecord, request_id)
        assert record.prompt == body["prompt"]
        assert record.user_id == created["user_id"]
        assert record.started_at is not None and record.finished_at is not None

    await g.db.close()
    restarted_gateway = Gateway()
    app.state.gateway = restarted_gateway
    restored = await client.get(
        f"/v1/requests/{request_id}", headers={"Authorization": f"Bearer {key}"},
    )
    assert restored.status_code == 200
    assert restored.json() == detail.json()
    await restarted_gateway.db.close()
    app.state.gateway = g


async def test_anonymous_inference_is_never_stored_or_retrievable(auth_setup):
    g, client, body = auth_setup
    response = await client.post("/v1/infer", json=body)
    assert response.status_code == 200
    request_id = response.headers["x-request-id"]

    key = (await create_user(client)).json()["api_key"]
    another_key = (await create_user(client, name="Another user")).json()["api_key"]
    for headers in (
        {"Authorization": f"Bearer {key}"},
        {"Authorization": f"Bearer {another_key}"},
    ):
        hidden = await client.get(f"/v1/requests/{request_id}", headers=headers)
        assert hidden.status_code == 404
        assert hidden.json() == {"error": {"code": "not_found", "message": "Request not found"}}
    async with g.db.sessions() as session:
        records = await session.execute(select(InferenceRequestRecord))
        assert records.scalars().all() == []


async def test_metrics_survive_restart_and_include_anonymous_requests(auth_setup):
    g, client, body = auth_setup
    assert (await client.post("/v1/infer", json=body)).status_code == 200
    assert (await client.post(
        "/v1/infer", json=body, headers={"Authorization": "Bearer invalid"}
    )).status_code == 401
    before = (await client.get("/metrics")).text
    assert 'llm_requests_total{outcome="completed"} 1\n' in before
    assert 'llm_requests_total{outcome="rejected"} 1\n' in before
    assert "llm_output_tokens_total 2\n" in before
    assert "llm_ttft_seconds_count 1\n" in before
    assert "llm_e2e_latency_seconds_count 1\n" in before
    async with g.db.sessions() as session:
        assert (await session.execute(select(InferenceRequestRecord))).scalars().all() == []

    restarted = Gateway()
    try:
        await restarted.db.recover_interrupted_requests()
        app.state.gateway = restarted
        after = (await client.get("/metrics")).text
        for line in before.splitlines():
            if line.startswith(("llm_requests_total", "llm_input_tokens_total", "llm_output_tokens_total",
                                "llm_ttft_seconds_", "llm_e2e_latency_seconds_")):
                assert line in after.splitlines()
    finally:
        app.state.gateway = g
        await restarted.db.close()


async def test_rejected_oversized_chat_does_not_create_conversation(auth_setup):
    g, client, body = auth_setup
    user = (await create_user(client)).json()
    response = await client.post("/v1/chat/completions", headers={
        "Authorization": f"Bearer {user['api_key']}",
    }, json={
        "model": body["model"],
        "messages": [{"role": "user", "content": "x" * 100000}],
    })
    assert response.status_code == 400
    async with g.db.sessions() as session:
        assert (await session.execute(select(Conversation))).scalars().all() == []


async def test_metric_updates_and_recovery_are_atomic(auth_setup):
    g, _, _ = auth_setup
    await asyncio.gather(*(g.db.increment_metrics({"rejected": 1}) for _ in range(20)))
    await g.db.increment_metrics({"inflight": 2})
    await g.db.recover_interrupted_requests()
    await g.db.recover_interrupted_requests()
    values = await g.db.metrics()
    assert values["rejected"] == 20
    assert values["failed"] == 2
    assert values["inflight"] == 0


async def test_revocation_and_cross_user_request_isolation(auth_setup):
    _g, client, body = auth_setup
    user_a = (await create_user(client, name="A")).json()
    user_b = (await create_user(client, name="B")).json()
    headers_a = {"Authorization": f"Bearer {user_a['api_key']}"}
    headers_b = {"Authorization": f"Bearer {user_b['api_key']}"}

    invalid = await client.post("/v1/infer", json=body, headers={"Authorization": "Bearer invalid"})
    assert invalid.status_code == 401
    assert (await client.get("/v1/models", headers={"Authorization": "Bearer invalid"})).status_code == 401
    accepted = await client.post("/v1/infer", json=body, headers=headers_a)
    request_id = accepted.headers["x-request-id"]
    own = await client.get(f"/v1/requests/{request_id}", headers=headers_a)
    other = await client.get(f"/v1/requests/{request_id}", headers=headers_b)
    unknown = await client.get("/v1/requests/not-a-real-id", headers=headers_b)
    assert own.status_code == 200
    assert other.status_code == unknown.status_code == 404
    assert other.content == unknown.content

    removed = await client.delete(
        f"/v1/org/users/{user_a['user_id']}",
        headers={"Authorization": "Bearer test-admin-key"},
    )
    assert removed.status_code == 204
    revoked = await client.post("/v1/infer", json=body, headers=headers_a)
    assert revoked.status_code == 401
    assert (await client.get(f"/v1/requests/{request_id}", headers=headers_a)).status_code == 401
    assert (await client.get("/v1/models", headers=headers_a)).status_code == 401
    assert (await client.delete(
        f"/v1/org/users/{user_a['user_id']}",
        headers={"Authorization": "Bearer test-admin-key"},
    )).status_code == 404
