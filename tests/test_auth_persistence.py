import asyncio
import json
import time

import httpx
import pytest

from inference.gateway import Gateway, app
from inference.persistence import ApiKey, InferenceRequestRecord, api_key_hash, database_url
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
