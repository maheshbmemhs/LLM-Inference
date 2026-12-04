import asyncio
import json
import time

import httpx
import pytest

from inference.gateway import Gateway, app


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
    assert len(content_chunks) == 3
    assert [chunk["choices"][0]["finish_reason"] for chunk in content_chunks] == [None, None, "length"]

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


async def test_contract_models_and_anonymous_conversation_auth(setup):
    _, client, body = setup
    models = (await client.get("/v1/models")).json()
    assert models["object"] == "list"
    assert models["data"] == [
        {"id": body["model"], "object": "model", "owned_by": "inference"}
    ]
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

    async def slow_worker(_request):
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


async def test_chat_acceptance_is_persisted_before_worker_assignment(setup):
    g, client, body = setup
    user = await create_test_user(client, "Queued user")
    request_id = "queued-request-123"
    g.registry["replicas"] = []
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


async def test_chat_worker_truncation_is_failed_not_completed(setup):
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
        "stream": True,
        "max_tokens": 2,
    })
    assert response.status_code == 200
    assert '"error"' in response.text
    assert "data: [DONE]" not in response.text
    detail = await client.get(f"/v1/requests/{response.headers['x-request-id']}", headers=headers)
    assert detail.json()["status"] == "failed"
    assert detail.json()["result"] is None
