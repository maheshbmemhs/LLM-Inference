import asyncio
import json
import time
from datetime import timedelta

import httpx
import pytest
from sqlalchemy import select

from inference.gateway import Gateway, app
from inference.persistence import Conversation, ConversationTurn, utcnow


def configure_users(monkeypatch):
    monkeypatch.setenv("INFERENCE_API_KEYS", json.dumps({
        "alice": "alice-test-key",
        "bob": "bob-test-key",
    }))


def auth_headers(user):
    return {"Authorization": f"Bearer {user}-test-key"}


def replica(model):
    return {"id":"r1","model":model["id"],"revision":model["revision"],"node":"n1","profile":"1g.10gb",
            "endpoint":"http://worker","state":"ready","active":0,"queue_ms":0,"heartbeat":time.time()}


@pytest.fixture
async def setup(tmp_path, monkeypatch):
    monkeypatch.setenv('INFERENCE_DB_PATH', str(tmp_path / 'inference.db'))
    monkeypatch.setenv('GATEWAY_ADMIN_API_KEY', 'test-admin-key')
    g = Gateway()
    await g.db.create_schema()
    app.state.gateway = g
    model = next(iter(g.models.values()))
    g.registry["replicas"] = [replica(model)]
    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        body = json.loads(request.content)
        text = ''.join('event: token\ndata: '+json.dumps({"text":"test ","tokens":1})+'\n\n' for _ in range(body["max_tokens"]))
        return httpx.Response(200, text=text+'event: end\ndata: {}\n\n')
    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    dispatcher = asyncio.create_task(g.dispatch())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield g, client, {"model":model["id"],"prompt":"hello world","max_tokens":2,"slo":{"ttft_ms":500,"tpot_ms":50}}
    dispatcher.cancel()
    try:
        await dispatcher
    except asyncio.CancelledError:
        pass
    await g.client.aclose()
    await g.db.close()


async def create_test_user(client, name):
    response = await client.post('/v1/org/users', headers={
        'Authorization': 'Bearer test-admin-key',
    }, json={'name': name})
    assert response.status_code == 201
    return response.json()


def auth_headers(api_key):
    return {'Authorization': f'Bearer {api_key}'}


async def test_stream_and_privacy(setup):
    g, client, body = setup
    response = await client.post('/v1/infer',json=body)
    assert response.status_code == 200
    assert 'event: metadata' in response.text and 'event: complete' in response.text
    snapshot = (await client.get('/v1/dashboard')).json()
    assert 'requests' not in snapshot
    assert response.headers['x-request-id'] not in json.dumps(snapshot)
    assert snapshot['metrics']['completed'] == 1
    assert snapshot['replicas']
    assert not g.requests
    assert g.reservations['r1']==0


async def test_one_token_tpot_undefined(setup):
    g, client, body = setup
    body['max_tokens']=1
    response = await client.post('/v1/infer',json=body)
    assert response.status_code == 200
    assert 'event: token' in response.text
    assert not g.requests


async def test_validation_and_unavailable_worker(setup):
    g, client, body = setup
    assert (await client.post('/v1/infer',json={**body,'model':'missing'})).status_code==404
    assert (await client.post('/v1/infer',json={**body,'prompt':' '})).status_code==400
    assert (await client.post('/v1/infer',json={**body,'slo':{'ttft_ms':-1,'tpot_ms':50}})).status_code==400
    g.registry['replicas']=[]
    g.queue_timeout=.03
    assert (await client.post('/v1/infer',json=body)).status_code==503
    assert not g.live


async def test_health_rejects_missing_configured_worker_and_stale_controller(setup):
    g, client, body = setup
    assert (await client.get("/health")).status_code == 200
    g.models[body["model"]]["min_replicas"] = 2
    assert (await client.get("/health")).status_code == 503
    g.models[body["model"]]["min_replicas"] = 1
    g.registry_error = "Controller unavailable"
    assert (await client.get("/health")).status_code == 503


async def test_system_gpu_metrics_include_real_worker_samples(setup, monkeypatch):
    g, client, _body = setup
    monkeypatch.setenv("SUT_GPU_METRICS", "1")
    g.registry["replicas"][0]["component_id"] = "worker-0"
    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"gpu": "3", "joules": 123.5})
    ))
    metrics = await client.get("/metrics")
    assert 'llm_worker_up{component="worker-0"} 1' in metrics.text
    assert 'llm_gpu_energy_joules_total{gpu="3"} 123.5' in metrics.text


async def test_unavailable_gpu_energy_is_reported_as_nan(setup, monkeypatch):
    g, client, _body = setup
    monkeypatch.setenv("SUT_GPU_METRICS", "1")
    monkeypatch.setenv("SUT_GPU_IDS", "3,7")
    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(503)
    ))
    metrics = (await client.get("/metrics")).text
    assert 'llm_gpu_energy_joules_total{gpu="3"} NaN' in metrics
    assert 'llm_gpu_energy_joules_total{gpu="7"} NaN' in metrics


async def test_unknown_route_and_method_use_contract_error_envelope(setup):
    _, client, _body = setup
    missing = await client.get("/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    method = await client.put("/v1/models")
    assert method.status_code == 405
    assert set(method.json()) == {"error"}


async def test_queue_limit(setup):
    g, client, body = setup
    g.limit=0
    assert (await client.post('/v1/infer',json=body)).status_code==429


async def test_unknown_model_replica_never_selected(setup):
    g, client, body = setup
    g.registry['replicas'][0]['model']='other'
    g.queue_timeout=.02
    assert (await client.post('/v1/infer',json=body)).status_code==503


async def test_cancel_own_queued_request(setup):
    g, client, body = setup
    user = await create_test_user(client, 'Alice')
    g.registry['replicas']=[]
    rid='0123456789abcdef0123456789abcdef'
    pending=asyncio.create_task(client.post('/v1/infer',json=body,headers={
        'X-Request-ID':rid, **auth_headers(user['api_key']),
    }))
    await asyncio.sleep(.03)
    cancelled = await client.post(f'/v1/requests/{rid}/cancel', headers=auth_headers(user['api_key']))
    assert cancelled.status_code == 200
    assert (await pending).status_code==409
    assert g.request_owners[rid] == user['user_id']
    assert not g.live and not g.jobs


async def test_cross_user_and_unknown_cancellation_are_identical_404(setup):
    g, client, body = setup
    user_a = await create_test_user(client, 'Alice')
    user_b = await create_test_user(client, 'Bob')
    headers_a = auth_headers(user_a['api_key'])
    headers_b = auth_headers(user_b['api_key'])
    g.registry['replicas'] = []
    rid = '2123456789abcdef0123456789abcdef'
    pending = asyncio.create_task(client.post('/v1/infer', json=body, headers={
        'X-Request-ID': rid, **headers_a,
    }))
    await asyncio.sleep(.03)

    foreign = await client.post(f'/v1/requests/{rid}/cancel', headers=headers_b)
    unknown = await client.post(
        '/v1/requests/3123456789abcdef0123456789abcdef/cancel',
        headers=headers_b,
    )
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.content == unknown.content
    assert foreign.json() == {'error': {'code': 'not_found', 'message': 'Request not found'}}
    assert g.requests[rid]['status'] == 'queued'
    assert (await client.get(f'/v1/requests/{rid}', headers=headers_b)).status_code == 404

    assert (await client.post(f'/v1/requests/{rid}/cancel', headers=headers_a)).status_code == 200
    assert (await pending).status_code == 409


async def test_anonymous_inference_cannot_be_cancelled_by_id(setup):
    g, client, body = setup
    user = await create_test_user(client, 'Alice')
    user_headers = auth_headers(user['api_key'])
    g.registry['replicas'] = []
    rid = '4123456789abcdef0123456789abcdef'
    pending = asyncio.create_task(client.post('/v1/infer', json=body, headers={'X-Request-ID': rid}))
    await asyncio.sleep(.03)

    unauthenticated = await client.post(f'/v1/requests/{rid}/cancel')
    authenticated = await client.post(f'/v1/requests/{rid}/cancel', headers=user_headers)
    anonymous_detail = await client.get(f'/v1/requests/{rid}', headers=user_headers)
    assert unauthenticated.status_code == 401
    assert authenticated.status_code == 404
    assert anonymous_detail.status_code == 404
    assert user['api_key'] not in authenticated.text
    assert rid not in g.requests
    assert rid not in g.request_owners

    g.registry['replicas'] = [replica(next(iter(g.models.values())))]
    assert (await pending).status_code == 200


async def test_chat_completions_conversation_and_history(setup):
    _, client, body = setup
    user = await create_test_user(client, "Chat user")
    headers = auth_headers(user["api_key"])
    model = body["model"]

    first = await client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Remember the word pelican."}],
            "max_tokens": 2,
            "ignore_eos": True,
            "stream": True,
        },
    )
    assert first.status_code == 200
    request_id = first.headers["x-request-id"]
    conversation_id = first.headers["x-conversation-id"]
    assert f'"id": "{request_id}"' in first.text
    assert f'"conversation_id": "{conversation_id}"' in first.text
    assert "data: [DONE]" in first.text
    content_chunks = [
        json.loads(line[6:])
        for line in first.text.splitlines()
        if line.startswith("data: {") and '"choices"' in line
    ]
    assert len(content_chunks) == 2
    assert [chunk["choices"][0]["finish_reason"] for chunk in content_chunks] == [None, "length"]
    assert content_chunks[-1]["choices"][0]["delta"]["content"] == "test "

    record = (await client.get(f"/v1/requests/{request_id}", headers=headers)).json()
    assert record["status"] == "completed"
    assert record["result"]["output_tokens"] == 2
    history = (await client.get("/v1/history", headers=headers)).json()
    assert history["items"][0]["id"] == request_id
    assert history["items"][0]["prompt"] == "Remember the word pelican."
    assert history["items"][0]["result"] == record["result"]["content"]

    second = await client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [{"role": "user", "content": "What was the word?"}],
            "conversation_id": conversation_id,
            "max_tokens": 2,
            "stream": False,
        },
    )
    assert second.status_code == 200
    assert second.headers["x-conversation-id"] == conversation_id
    assert second.json()["object"] == "chat.completion"

    turns = (await client.get(f"/v1/conversations/{conversation_id}", headers=headers)).json()["turns"]
    assert len(turns) == 2
    assert [turn["status"] for turn in turns] == ["completed", "completed"]
    assert [turn["user_message"] for turn in turns] == [
        "Remember the word pelican.",
        "What was the word?",
    ]


async def test_conversation_retains_initial_multi_message_context(setup):
    g, client, body = setup
    user = await create_test_user(client, "Context user")
    seen = []

    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        seen.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, text=(
            'event: token\ndata: {"text": "answer", "tokens": 1}\n\n'
            'event: end\ndata: {"finish_reason": "stop"}\n\n'
        ))

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    headers = auth_headers(user["api_key"])
    first = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"], "max_tokens": 1, "messages": [
            {"role": "system", "content": "Use a secret context."},
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Current question"},
        ],
    })
    assert first.status_code == 200
    second = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"], "max_tokens": 1,
        "conversation_id": first.headers["x-conversation-id"],
        "messages": [{"role": "user", "content": "Next question"}],
    })
    assert second.status_code == 200
    assert seen[1] == (
        "system: Use a secret context.\nuser: Earlier question\n"
        "assistant: Earlier answer\nuser: Current question\n"
        "assistant: answer\nuser: Next question"
    )


async def test_conversation_context_survives_gateway_restart(setup):
    g, client, body = setup
    user = await create_test_user(client, "Restart")
    headers = auth_headers(user["api_key"])
    first = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"], "max_tokens": 1,
        "messages": [{"role": "user", "content": "before restart"}],
    })
    cid = first.headers["x-conversation-id"]
    restarted = Gateway()
    restarted.registry = g.registry
    seen = []

    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        seen.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, text='event: end\ndata: {"finish_reason": "stop"}\n\n')

    await restarted.client.aclose()
    restarted.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    await restarted.db.recover_interrupted_requests()
    app.state.gateway = restarted
    dispatcher = asyncio.create_task(restarted.dispatch())
    try:
        response = await client.post("/v1/chat/completions", headers=headers, json={
            "model": body["model"], "max_tokens": 1, "conversation_id": cid,
            "messages": [{"role": "user", "content": "after restart"}],
        })
        assert response.status_code == 200
        assert seen == ["user: before restart\nassistant: test \nuser: after restart"]
    finally:
        app.state.gateway = g
        dispatcher.cancel()
        await asyncio.gather(dispatcher, return_exceptions=True)
        await restarted.client.aclose()
        await restarted.db.close()


async def test_contract_models_and_anonymous_conversation_auth(setup):
    _, client, body = setup
    models = (await client.get("/v1/models")).json()
    assert models["object"] == "list"
    assert models["data"] == [
        {"id": body["model"], "object": "model", "owned_by": "inference"}
    ]
    detailed = (await client.get("/v1/models?details=true")).json()["data"][0]
    assert detailed["max_output_tokens"] == 1024
    assert detailed["context_limit"] == 4096
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": body["model"],
            "messages": [{"role": "user", "content": "hello"}],
            "conversation_id": "not-owned",
        },
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    unknown = await client.post(
        "/v1/chat/completions",
        json={
            "model": "not-a-model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "model_not_found"
    missing = await client.post("/v1/chat/completions", json={"messages": []})
    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == "invalid_request"


async def test_chat_slo_routing_stream_and_admin_only_traces(setup):
    gateway, client, body = setup
    user = await create_test_user(client, "Routing user")
    headers = auth_headers(user["api_key"])
    payload = {
        "model": body["model"],
        "messages": [{"role": "user", "content": "short prompt"}],
        "max_tokens": 2,
        "stream": True,
        "slo": {"ttft_ms": 123, "tpot_ms": 17},
        "include_routing_metadata": True,
    }
    response = await client.post("/v1/chat/completions", json=payload, headers=headers)
    assert response.status_code == 200
    assert "event: routing\n" in response.text
    assert "data: [DONE]" in response.text
    record = gateway.requests[response.headers["x-request-id"]]
    assert record["slo"] == payload["slo"]
    assert record["selected"]["replica_id"] == "r1"
    assert "parts_ms" in record["selected"]

    assert "requests" not in (await client.get("/v1/dashboard")).json()
    assert (await client.get("/v1/admin/dashboard")).status_code == 401
    assert (await client.get("/v1/admin/dashboard", headers=headers)).status_code == 403
    admin = await client.get("/v1/admin/dashboard", headers=auth_headers("test-admin-key"))
    assert admin.status_code == 200
    assert admin.json()["requests"][0]["id"] == record["id"]
    assert "prompt" not in admin.json()["requests"][0]
    assert "output" not in admin.json()["requests"][0]

    ordinary = await client.post("/v1/chat/completions", json={
        "model": body["model"], "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2, "stream": True,
    })
    assert ordinary.status_code == 200
    assert "event: routing" not in ordinary.text
    assert len((await client.get("/v1/admin/dashboard", headers=auth_headers("test-admin-key"))).json()["requests"]) == 1

    invalid = await client.post("/v1/chat/completions", json={
        **payload, "slo": {"ttft_ms": -1, "tpot_ms": 17},
    })
    assert invalid.status_code == 400


async def test_concurrent_conversation_turns_admit_only_one(setup):
    g, client, body = setup
    user = await create_test_user(client, "Concurrent user")
    headers = auth_headers(user["api_key"])
    chat = {
        "model": body["model"],
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2,
        "stream": True,
    }
    first = await client.post("/v1/chat/completions", headers=headers, json=chat)
    conversation_id = first.headers["x-conversation-id"]

    async def slow_worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        await asyncio.sleep(.2)
        return httpx.Response(200, text=(
            'event: token\ndata: {"text": "test ", "tokens": 1}\n\n'
            'event: end\ndata: {"finish_reason": "stop"}\n\n'
        ))

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(slow_worker))
    turn = {**chat, "conversation_id": conversation_id}
    responses = await asyncio.gather(*(
        client.post("/v1/chat/completions", headers=headers, json=turn) for _ in range(2)
    ))
    assert sorted(response.status_code for response in responses) == [200, 409]
    rejected = next(response for response in responses if response.status_code == 409)
    assert rejected.json()["error"]["code"] == "conversation_busy"
    assert "x-request-id" not in rejected.headers
    conversation = await client.get(f"/v1/conversations/{conversation_id}", headers=headers)
    assert len(conversation.json()["turns"]) == 2


async def test_conversation_list_paging_restart_and_isolation(setup):
    g, client, _ = setup
    owner = await create_test_user(client, "List owner")
    other = await create_test_user(client, "List other")
    now = utcnow()
    async with g.db.sessions() as session:
        async with session.begin():
            session.add_all([
                Conversation(id=f"conversation-{i:03}", user_id=owner["user_id"],
                             created_at=now, updated_at=now)
                for i in range(65)
            ])
            session.add(Conversation(id="foreign", user_id=other["user_id"],
                                     created_at=now, updated_at=now))
    headers = auth_headers(owner["api_key"])
    ids = []
    before = None
    for _ in range(4):
        response = await client.get("/v1/conversations", headers=headers, params={
            "limit": 20, **({"before": before} if before else {}),
        })
        assert response.status_code == 200
        page = response.json()
        assert all(item["preview"] is None for item in page["items"])
        ids.extend(item["id"] for item in page["items"])
        before = page["next_before"]
    assert before is None
    assert ids == [f"conversation-{i:03}" for i in reversed(range(65))]
    assert (await client.get("/v1/conversations")).status_code == 401
    foreign = await client.get("/v1/conversations", headers=headers, params={"before": "foreign"})
    missing = await client.get("/v1/conversations", headers=headers, params={"before": "missing"})
    assert foreign.status_code == missing.status_code == 404
    assert foreign.content == missing.content
    restarted = Gateway()
    try:
        app.state.gateway = restarted
        restored = await client.get("/v1/conversations", headers=headers, params={"limit": 200})
        assert [item["id"] for item in restored.json()["items"]] == ids
    finally:
        app.state.gateway = g
        await restarted.client.aclose()
        await restarted.db.close()


async def test_conversation_list_previews_and_updated_order_with_ties(setup):
    g, client, body = setup
    owner = await create_test_user(client, "Preview owner")
    other = await create_test_user(client, "Preview other")
    headers = auth_headers(owner["api_key"])
    prompts = ["old " + "x" * 150, "middle prompt", "newest prompt"]
    ids = []
    for prompt in prompts:
        response = await client.post("/v1/chat/completions", headers=headers, json={
            "model": body["model"], "max_tokens": 1,
            "messages": [{"role": "user", "content": prompt}],
        })
        ids.append(response.headers["x-conversation-id"])
    foreign = await client.post("/v1/chat/completions", headers=auth_headers(other["api_key"]), json={
        "model": body["model"], "max_tokens": 1,
        "messages": [{"role": "user", "content": "foreign secret"}],
    })
    # Continuing an older conversation moves it to the front without changing its preview.
    before = (await client.get("/v1/conversations", headers=headers)).json()["items"]
    assert [item["id"] for item in before] == list(reversed(ids))
    continuation = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"], "max_tokens": 1, "conversation_id": ids[0],
        "messages": [{"role": "user", "content": "follow up"}],
    })
    assert continuation.status_code == 200
    after = (await client.get("/v1/conversations", headers=headers)).json()["items"]
    assert after[0]["id"] == ids[0]
    assert after[0]["preview"] == prompts[0][:100]
    now = utcnow()
    async with g.db.sessions() as session:
        async with session.begin():
            (await session.get(Conversation, ids[0])).updated_at = now + timedelta(seconds=1)
            for cid in ids[1:]:
                (await session.get(Conversation, cid)).updated_at = now
    items = []
    before = None
    while True:
        response = await client.get("/v1/conversations", headers=headers, params={
            "limit": 1, **({"before": before} if before else {}),
        })
        assert response.status_code == 200
        page = response.json()
        items.extend(page["items"])
        before = page["next_before"]
        if before is None:
            break
    assert [item["id"] for item in items] == [ids[0], *sorted(ids[1:], reverse=True)]
    assert items[0]["preview"] == prompts[0][:100]
    assert items[0]["updated_at"] > items[1]["updated_at"]
    assert all(item["id"] != foreign.headers["x-conversation-id"] for item in items)
    assert "foreign secret" not in str(items)
    included = await client.get("/v1/conversations", headers=headers, params={
        "limit": 1, "include": ids[2],
    })
    assert included.json()["selected"]["preview"] == prompts[2]
    assert included.json()["selected"]["updated_at"]
    hidden = await client.get("/v1/conversations", headers=headers, params={
        "include": foreign.headers["x-conversation-id"],
    })
    missing = await client.get("/v1/conversations", headers=headers, params={"include": "missing"})
    assert hidden.status_code == missing.status_code == 404
    assert hidden.content == missing.content


async def test_failed_and_cancelled_turns_are_not_replayed(setup):
    g, client, body = setup
    user = await create_test_user(client, "Failures")
    headers = auth_headers(user["api_key"])
    seen = []
    blocked = asyncio.Event()

    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        prompt = json.loads(request.content)["prompt"]
        seen.append(prompt)
        if "first failure" in prompt:
            return httpx.Response(200, text='event: token\ndata: {"text": "partial"}\n\n')
        if "cancel this" in prompt:
            blocked.set()
            await asyncio.Event().wait()
        return httpx.Response(200, text=(
            'event: token\ndata: {"text": "answer", "tokens": 1}\n\n'
            'event: end\ndata: {"finish_reason": "stop"}\n\n'
        ))

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    first = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"], "max_tokens": 1, "messages": [
            {"role": "system", "content": "Keep this instruction"},
            {"role": "user", "content": "first failure"},
        ],
    })
    cid = first.headers["x-conversation-id"]
    turn = {"model": body["model"], "max_tokens": 1, "conversation_id": cid}
    pending = asyncio.create_task(client.post(
        "/v1/chat/completions", headers={**headers, "X-Request-ID": "cancel-turn"},
        json={**turn, "messages": [{"role": "user", "content": "cancel this"}]},
    ))
    await asyncio.wait_for(blocked.wait(), 2)
    assert (await client.post("/v1/requests/cancel-turn/cancel", headers=headers)).status_code == 200
    await asyncio.wait_for(pending, 2)
    last = await client.post("/v1/chat/completions", headers=headers, json={
        **turn, "messages": [{"role": "user", "content": "try again"}],
    })
    assert last.status_code == 200
    assert seen[-1] == "system: Keep this instruction\nuser: try again"
    turns = (await client.get(f"/v1/conversations/{cid}", headers=headers)).json()["turns"]
    assert [turn["status"] for turn in turns] == ["failed", "failed", "completed"]
    assert [turn["assistant_message"] for turn in turns] == [None, None, "answer"]
    detail = (await client.get("/v1/requests/cancel-turn", headers=headers)).json()
    assert detail["error"]["code"] == "cancelled"
    await client.post("/v1/chat/completions", headers=headers, json={
        **turn, "messages": [{"role": "user", "content": "follow up"}],
    })
    assert seen[-1] == (
        "system: Keep this instruction\nuser: try again\n"
        "assistant: answer\nuser: follow up"
    )


async def test_context_snapshot_is_rejected_if_another_turn_finishes_during_admission(setup):
    g, client, body = setup
    user = await create_test_user(client, "Snapshot")
    headers = auth_headers(user["api_key"])
    initial = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"], "max_tokens": 1,
        "messages": [{"role": "user", "content": "initial"}],
    })
    cid = initial.headers["x-conversation-id"]
    waiting = asyncio.Event()
    release = asyncio.Event()
    checks = 0

    async def worker(request):
        nonlocal checks
        if request.url.path == "/health":
            checks += 1
            if checks == 1:
                waiting.set()
                await release.wait()
            return httpx.Response(200, json={"ready": True})
        return httpx.Response(200, text='event: end\ndata: {"finish_reason": "stop"}\n\n')

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    turn = {"model": body["model"], "max_tokens": 1, "conversation_id": cid,
            "messages": [{"role": "user", "content": "next"}]}
    stale = asyncio.create_task(client.post("/v1/chat/completions", headers=headers, json=turn))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert (await client.post("/v1/chat/completions", headers=headers, json=turn)).status_code == 200
        release.set()
        response = await asyncio.wait_for(stale, 2)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "conversation_busy"
        async with g.db.sessions() as session:
            turns = (await session.execute(select(ConversationTurn).where(
                ConversationTurn.conversation_id == cid))).scalars().all()
            assert len(turns) == 2
    finally:
        release.set()
        if not stale.done():
            stale.cancel()
            await asyncio.gather(stale, return_exceptions=True)


async def test_conversation_ownership_for_read_and_continue(setup):
    _, client, body = setup
    owner = await create_test_user(client, "Conversation owner")
    other = await create_test_user(client, "Conversation other")
    first = await client.post("/v1/chat/completions", headers=auth_headers(owner["api_key"]), json={
        "model": body["model"], "max_tokens": 1,
        "messages": [{"role": "user", "content": "private"}],
    })
    cid = first.headers["x-conversation-id"]
    headers = auth_headers(other["api_key"])
    foreign = await client.get(f"/v1/conversations/{cid}", headers=headers)
    missing = await client.get("/v1/conversations/missing", headers=headers)
    assert foreign.status_code == missing.status_code == 404
    assert foreign.content == missing.content
    payload = {"model": body["model"], "messages": [{"role": "user", "content": "intrude"}]}
    foreign = await client.post("/v1/chat/completions", headers=headers, json={**payload, "conversation_id": cid})
    missing = await client.post("/v1/chat/completions", headers=headers, json={**payload, "conversation_id": "missing"})
    assert foreign.status_code == missing.status_code == 404
    assert foreign.content == missing.content


async def test_authenticated_disconnect_finishes_and_persists_conversation(setup):
    g, client, body = setup
    user = await create_test_user(client, "Disconnected")
    release = asyncio.Event()
    headers_sent = asyncio.Event()
    disconnect = asyncio.Event()
    received = []

    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        await release.wait()
        return httpx.Response(200, text=(
            'event: token\ndata: {"text": "saved answer", "tokens": 1}\n\n'
            'event: end\ndata: {"finish_reason": "stop"}\n\n'
        ))

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    payload = json.dumps({
        "model": body["model"], "max_tokens": 1, "stream": True,
        "messages": [{"role": "user", "content": "save this"}],
    }).encode()
    sent_request = False

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        received.append(message)
        if message["type"] == "http.response.start":
            headers_sent.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions", "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", f"Bearer {user['api_key']}".encode()),
        ],
        "client": ("127.0.0.1", 1), "server": ("test", 80),
    }
    task = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(headers_sent.wait(), 2)
        headers = dict(next(item for item in received if item["type"] == "http.response.start")["headers"])
        rid = headers[b"x-request-id"].decode()
        cid = headers[b"x-conversation-id"].decode()
        disconnect.set()
        await asyncio.wait_for(task, 2)
        release.set()
        for _ in range(100):
            detail = (await client.get(f"/v1/requests/{rid}", headers=auth_headers(user["api_key"]))).json()
            if detail["status"] == "completed":
                break
            await asyncio.sleep(.01)
        assert detail["status"] == "completed"
        assert detail["result"]["content"] == "saved answer"
        conversation = (await client.get(f"/v1/conversations/{cid}", headers=auth_headers(user["api_key"]))).json()
        assert conversation["turns"][0]["assistant_message"] == "saved answer"
    finally:
        disconnect.set()
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_anonymous_chat_is_not_persisted_or_exposed(setup):
    _, client, body = setup
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": body["model"],
            "messages": [{"role": "user", "content": "private anonymous prompt"}],
            "max_tokens": 2,
            "stream": True,
        },
    )
    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    assert "x-conversation-id" not in response.headers

    user = await create_test_user(client, "Reader")
    headers = auth_headers(user["api_key"])
    hidden = await client.get(f"/v1/requests/{request_id}", headers=headers)
    history = await client.get("/v1/history", headers=headers)
    assert hidden.status_code == 404
    assert hidden.content == b'{"error":{"code":"not_found","message":"Request not found"}}'
    assert request_id not in {item["id"] for item in history.json()["items"]}


async def test_history_foreign_and_missing_cursors_are_identical(setup):
    _, client, body = setup
    owner = await create_test_user(client, "Owner")
    other = await create_test_user(client, "Other")
    response = await client.post("/v1/chat/completions", headers=auth_headers(owner["api_key"]), json={
        "model": body["model"],
        "messages": [{"role": "user", "content": "private"}],
        "max_tokens": 2,
    })
    headers = auth_headers(other["api_key"])
    foreign = await client.get("/v1/history", headers=headers, params={"before": response.headers["x-request-id"]})
    missing = await client.get("/v1/history", headers=headers, params={"before": "not-a-real-id"})
    assert foreign.status_code == missing.status_code == 404
    assert foreign.content == missing.content


async def test_chat_acceptance_is_persisted_before_worker_assignment(setup):
    g, client, body = setup
    user = await create_test_user(client, "Queued user")
    request_id = "queued-request-123"
    g.reservations["r1"] = g.models[body["model"]]["safe_concurrency"]
    g.queue_timeout = 0.15
    pending = asyncio.create_task(
        client.post(
            "/v1/chat/completions",
            headers={
                **auth_headers(user["api_key"]),
                "X-Request-ID": request_id,
            },
            json={
                "model": body["model"],
                "messages": [{"role": "user", "content": "wait for a worker"}],
                "max_tokens": 2,
                "stream": True,
            },
        )
    )
    for _ in range(20):
        record = await g.db.get_owned_request(request_id, user["user_id"])
        if record is not None:
            break
        await asyncio.sleep(0.005)
    assert record is not None
    assert record.status == "queued"

    response = await pending
    assert response.status_code == 200
    assert response.headers["x-request-id"] == request_id
    assert '"error"' in response.text
    assert "data: [DONE]" not in response.text
    detail = await client.get(f"/v1/requests/{request_id}", headers=auth_headers(user["api_key"]))
    assert detail.json()["status"] == "failed"


async def test_non_streaming_headers_arrive_while_generation_is_blocked(setup):
    g, client, body = setup
    user = await create_test_user(client, "Non-streaming user")
    release = asyncio.Event()
    headers_sent = asyncio.Event()
    received = []

    async def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        await release.wait()
        return httpx.Response(200, text=(
            'event: token\ndata: {"text": "answer", "tokens": 1}\n\n'
            'event: end\ndata: {"finish_reason": "stop"}\n\n'
        ))

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    payload = json.dumps({
        "model": body["model"],
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 1,
        "stream": False,
    }).encode()
    sent_request = False

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await asyncio.Future()

    async def send(message):
        received.append(message)
        if message["type"] == "http.response.start":
            headers_sent.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions", "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", f"Bearer {user['api_key']}".encode()),
        ],
        "client": ("127.0.0.1", 1), "server": ("test", 80),
    }
    task = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(headers_sent.wait(), timeout=2)
        start = next(message for message in received if message["type"] == "http.response.start")
        request_id = dict(start["headers"])[b"x-request-id"].decode()
        assert start["status"] == 200
        assert await g.db.get_owned_request(request_id, user["user_id"]) is not None
        assert not any(message["type"] == "http.response.body" for message in received)
        release.set()
        await asyncio.wait_for(task, timeout=2)
        result = b"".join(message.get("body", b"") for message in received if message["type"] == "http.response.body")
        assert json.loads(result)["choices"][0]["message"]["content"] == "answer"
    finally:
        release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


async def test_chat_rejects_when_registered_worker_is_unavailable(setup):
    g, client, body = setup
    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(503)
    ))
    response = await client.post("/v1/chat/completions", json={
        "model": body["model"],
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    })
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "unavailable"
    assert "x-request-id" not in response.headers
    assert not g.live
    assert 'llm_requests_total{outcome="rejected"} 1\n' in (await client.get("/metrics")).text


@pytest.mark.parametrize("stream", [True, False])
async def test_chat_worker_truncation_is_failed_not_completed(setup, stream):
    g, client, body = setup
    user = await create_test_user(client, "Truncated stream user")
    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(200, text='event: token\ndata: {"text":"partial","tokens":1}\n\n')
    ))
    headers = auth_headers(user["api_key"])
    response = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"],
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
        "max_tokens": 2,
    })
    assert response.status_code == 200
    assert '"error"' in response.text
    assert "data: [DONE]" not in response.text
    detail = await client.get(f"/v1/requests/{response.headers['x-request-id']}", headers=headers)
    assert detail.json()["status"] == "failed"
    assert detail.json()["result"] is None
    assert 'llm_requests_total{outcome="failed"} 1\n' in (await client.get("/metrics")).text


async def test_chat_worker_can_stop_without_visible_content(setup):
    g, client, body = setup
    user = await create_test_user(client, "Empty completion")
    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _request: httpx.Response(200, text=(
            'event: usage\ndata: {"completion_tokens": 1}\n\n'
            'event: end\ndata: {"finish_reason": "stop"}\n\n'
        ))
    ))
    headers = auth_headers(user["api_key"])
    response = await client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"],
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "max_tokens": 2,
    })
    assert "data: [DONE]" in response.text
    detail = await client.get(f"/v1/requests/{response.headers['x-request-id']}", headers=headers)
    assert detail.json()["status"] == "completed"
    assert detail.json()["result"]["content"] == ""
    assert detail.json()["result"]["finish_reason"] == "stop"


async def test_worker_health_failure_terminates_stalled_request(setup):
    g, client, body = setup
    user = await create_test_user(client, "Worker failure")

    class StalledStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'event: token\ndata: {"text": "partial", "tokens": 1}\n\n'
            await asyncio.sleep(30)

    health_checks = 0

    def worker(request):
        nonlocal health_checks
        if request.url.path == "/health":
            health_checks += 1
            return httpx.Response(200 if health_checks == 1 else 503)
        return httpx.Response(200, stream=StalledStream())

    await g.client.aclose()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(worker))
    headers = auth_headers(user["api_key"])
    response = await asyncio.wait_for(client.post("/v1/chat/completions", headers=headers, json={
        "model": body["model"],
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "max_tokens": 2,
    }), timeout=6)
    assert '"error"' in response.text
    assert "data: [DONE]" not in response.text
    detail = await client.get(f"/v1/requests/{response.headers['x-request-id']}", headers=headers)
    assert detail.json()["status"] == "failed"
    assert detail.json()["error"]["message"] == "Worker became unavailable"
