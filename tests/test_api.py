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
async def setup():
    g = Gateway()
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
    assert g.reservations['r1']==0


async def test_one_token_tpot_undefined(setup):
    g, client, body = setup
    body['max_tokens']=1
    await client.post('/v1/infer',json=body)
    assert next(iter(g.requests.values()))['actual_tpot_ms'] is None


async def test_validation_and_unavailable_worker(setup):
    g, client, body = setup
    assert (await client.post('/v1/infer',json={**body,'model':'missing'})).status_code==404
    assert (await client.post('/v1/infer',json={**body,'prompt':' '})).status_code==422
    assert (await client.post('/v1/infer',json={**body,'slo':{'ttft_ms':-1,'tpot_ms':50}})).status_code==422
    g.registry['replicas']=[]
    g.queue_timeout=.03
    assert (await client.post('/v1/infer',json=body)).status_code==503
    assert not g.live


async def test_queue_limit(setup):
    g, client, body = setup
    g.limit=0
    assert (await client.post('/v1/infer',json=body)).status_code==429


async def test_unknown_model_replica_never_selected(setup):
    g, client, body = setup
    g.registry['replicas'][0]['model']='other'
    g.queue_timeout=.02
    assert (await client.post('/v1/infer',json=body)).status_code==503


async def test_cancel_own_queued_request(setup, monkeypatch):
    g, client, body = setup
    configure_users(monkeypatch)
    g.registry['replicas']=[]
    rid='0123456789abcdef0123456789abcdef'
    pending=asyncio.create_task(client.post('/v1/infer',json=body,headers={
        'X-Request-ID':rid, **auth_headers('alice'),
    }))
    await asyncio.sleep(.03)
    cancelled = await client.post(f'/v1/requests/{rid}/cancel', headers=auth_headers('alice'))
    assert cancelled.status_code == 200
    assert (await pending).status_code==409
    assert g.requests[rid]['status']=='cancelled'
    assert not g.live and not g.jobs


async def test_cross_user_and_unknown_cancellation_are_identical_404(setup, monkeypatch):
    g, client, body = setup
    configure_users(monkeypatch)
    g.registry['replicas'] = []
    rid = '2123456789abcdef0123456789abcdef'
    pending = asyncio.create_task(client.post('/v1/infer', json=body, headers={
        'X-Request-ID': rid, **auth_headers('alice'),
    }))
    await asyncio.sleep(.03)

    foreign = await client.post(f'/v1/requests/{rid}/cancel', headers=auth_headers('bob'))
    unknown = await client.post(
        '/v1/requests/3123456789abcdef0123456789abcdef/cancel',
        headers=auth_headers('bob'),
    )
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.content == unknown.content
    assert foreign.json() == {'error': {'code': 'not_found', 'message': 'Request not found'}}
    assert g.requests[rid]['status'] == 'queued'
    assert (await client.get(f'/v1/requests/{rid}', headers=auth_headers('bob'))).content == foreign.content
    assert (await client.get(f'/v1/requests/{rid}', headers=auth_headers('alice'))).status_code == 200

    assert (await client.post(f'/v1/requests/{rid}/cancel', headers=auth_headers('alice'))).status_code == 200
    assert (await pending).status_code == 409


async def test_anonymous_inference_cannot_be_cancelled_by_id(setup, monkeypatch):
    g, client, body = setup
    configure_users(monkeypatch)
    g.registry['replicas'] = []
    rid = '4123456789abcdef0123456789abcdef'
    pending = asyncio.create_task(client.post('/v1/infer', json=body, headers={'X-Request-ID': rid}))
    await asyncio.sleep(.03)

    unauthenticated = await client.post(f'/v1/requests/{rid}/cancel')
    authenticated = await client.post(f'/v1/requests/{rid}/cancel', headers=auth_headers('alice'))
    anonymous_detail = await client.get(f'/v1/requests/{rid}', headers=auth_headers('alice'))
    assert unauthenticated.status_code == 401
    assert authenticated.status_code == 404
    assert anonymous_detail.status_code == 404
    assert 'alice-test-key' not in authenticated.text
    assert g.requests[rid]['status'] == 'queued'
    assert g.request_owners[rid] is None

    g.registry['replicas'] = [replica(next(iter(g.models.values())))]
    assert (await pending).status_code == 200
