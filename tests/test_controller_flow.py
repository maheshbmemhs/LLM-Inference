import time

import httpx

from inference.controller import Controller


async def test_registry_readiness_and_reactive_scale_up_work_together(monkeypatch):
    monkeypatch.setenv('MODEL_CATALOG', 'config/models-simulation.json')
    monkeypatch.setenv('INFERENCE_MODE', 'simulation')
    monkeypatch.setenv('ALLOCATION_BACKEND', 'local')
    controller = Controller()
    await controller.client.aclose()
    controller.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={
            'active': 0, 'queue_ms': 0, 'heartbeat': time.time(), 'ready': True})))
    controller.registry.client = controller.client
    try:
        await controller.tick()
        assert len(controller.replicas) == 1
        assert next(iter(controller.replicas.values()))['state'] == 'pending'

        await controller.tick()
        assert next(iter(controller.replicas.values()))['state'] == 'ready'

        model_id = next(iter(controller.models))
        controller.demands[model_id] = {'timestamp': time.time(), 'pressure': True, 'outstanding': 10}
        for _ in range(3):
            await controller.tick()
        assert len(controller.replicas) == 2
        assert {r['state'] for r in controller.replicas.values()} == {'ready', 'pending'}
        assert any(event['kind'] == 'allocation' for event in controller.events)
    finally:
        await controller.client.aclose()


async def test_failed_worker_poll_immediately_removes_readiness(monkeypatch):
    monkeypatch.setenv('MODEL_CATALOG', 'config/models-simulation.json')
    controller = Controller()
    await controller.client.aclose()
    controller.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(503)))
    controller.registry.client = controller.client
    replica = {'id': 'worker-1', 'model': 'model', 'endpoint': 'http://worker',
               'state': 'ready', 'heartbeat': time.time(), 'created_at': time.time()}
    try:
        await controller.registry.poll(replica)
        assert replica['state'] == 'pending'
    finally:
        await controller.client.aclose()
