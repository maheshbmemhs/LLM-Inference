import asyncio
import json
import time

import httpx
import pytest

from inference.gateway import Gateway, app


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
    record = snapshot['requests'][0]
    assert record['status']=='completed'
    assert record['actual_tpot_ms'] is not None
    assert 'prompt' not in record and 'output' not in record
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


async def test_cancel_queued_request(setup):
    g, client, body = setup
    g.registry['replicas']=[]
    rid='0123456789abcdef0123456789abcdef'
    pending=asyncio.create_task(client.post('/v1/infer',json=body,headers={'X-Request-ID':rid}))
    await asyncio.sleep(.03)
    assert (await client.post(f'/v1/requests/{rid}/cancel')).status_code==200
    assert (await pending).status_code==409
    assert g.requests[rid]['status']=='cancelled'
    assert not g.live and not g.jobs


async def test_cancel_before_admission(setup):
    g, client, body = setup
    rid='1123456789abcdef0123456789abcdef'
    await client.post(f'/v1/requests/{rid}/cancel')
    response=await client.post('/v1/infer',json=body,headers={'X-Request-ID':rid})
    assert response.status_code==409
    assert not g.live
