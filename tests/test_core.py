import heapq
import time
from types import SimpleNamespace

import httpx
import pytest

from inference.cache import SimulatedCache, token_ids
from inference.controller import ScalingPolicy
from inference.prediction import Predictor, choose
from inference.settings import catalog


def model():
    return next(iter(catalog().values()))


def test_edf_order_is_deadline_not_arrival():
    from inference.gateway import Job
    jobs = [Job(50, 1, "first", None, [], 0, None), Job(20, 2, "urgent", None, [], 0, None)]
    heapq.heapify(jobs)
    assert heapq.heappop(jobs).id == "urgent"


def test_cache_namespace_prefix_and_eviction():
    cache = SimulatedCache(limit=1)
    tokens = token_ids("a " * 64)
    cache.put("model-a@rev1", tokens, "r1")
    assert cache.lookup("model-a@rev1", tokens, "r2")["location"] == "remote"
    assert cache.lookup("model-b@rev1", tokens, "r2")["cached_tokens"] == 0
    assert cache.lookup("model-a@rev2", tokens, "r2")["cached_tokens"] == 0
    cache.put("model-b@rev1", tokens, "r2")
    assert cache.lookup("model-a@rev1", tokens, "r1")["cached_tokens"] == 0


def test_expired_cache_recomputes():
    cache = SimulatedCache(ttl=-1)
    cache.put("m", [1]*64, "r")
    assert cache.lookup("m", [1]*64, "r")["cached_tokens"] == 0


def test_predictor_prefers_recompute_when_transfer_expensive():
    predictor = Predictor(model()["calibration"])
    predictor.table["bandwidth_bytes_per_ms"] = 1
    replica = {"id": "r", "node": "n", "profile": "1g.10gb", "active": 0}
    estimate = predictor.estimate(replica, model(), 1024, {"cached_tokens":768,"location":"remote"}, 15,
                                  SimpleNamespace(ttft_ms=500,tpot_ms=50))
    assert estimate["cached_tokens"] == 0
    assert estimate["parts_ms"]["transfer"] == 0
    assert estimate["ttft_ms"] == sum(estimate["parts_ms"].values()) + 15


def test_choose_both_slos_and_best_effort():
    a = {"replica_id":"a","meets_slo":False,"ttft_ms":10,"violation":2}
    b = {"replica_id":"b","meets_slo":True,"ttft_ms":20,"violation":.5}
    assert choose([a,b]) == b
    b["meets_slo"] = False
    b["violation"] = 3
    assert choose([a,b]) == a


def test_scale_pressure_pending_and_stale():
    policy, m = ScalingPolicy(), model()
    now = time.time()
    replicas = [{"state":"ready","heartbeat":now}]
    demand = {"timestamp":now,"pressure":True,"outstanding":10}
    assert [policy.decide(m,replicas,demand,now) for _ in range(3)] == [0,0,1]
    replicas += [{"state":"pending","heartbeat":0}]*3
    assert all(policy.decide(m,replicas,demand,now)==0 for _ in range(5))
    replicas = [{"state":"ready","heartbeat":now}]*2
    assert policy.decide(m,replicas,{"timestamp":now,"outstanding":0},now)==0
    # Stale telemetry prevents scale-down even after idle window.
    assert policy.decide(m,replicas,{"timestamp":now+121,"outstanding":0},now+121)==0


def test_scale_down_with_fresh_telemetry():
    policy, m = ScalingPolicy(), model()
    replicas = [{"state":"ready","heartbeat":1000}]*2
    assert policy.decide(m,replicas,{"timestamp":1000,"outstanding":0},1000)==0
    for r in replicas:
        r["heartbeat"] = 1121
    assert policy.decide(m,replicas,{"timestamp":1121,"outstanding":0},1121)==-1


def test_exact_calibration_point():
    predictor = Predictor(model()["calibration"])
    assert predictor.prefill(1024,768,0) == 60


def test_short_measured_cold_prefill_interpolates_nearby_samples():
    predictor = Predictor("config/calibration-local.json")
    at_32 = predictor.prefill(32, 0, 0)
    at_64 = predictor.prefill(64, 0, 0)
    expected = at_32 + (at_64 - at_32) * 6 / 32
    assert predictor.prefill(38, 0, 0) == pytest.approx(expected)
    assert predictor.prefill(38, 0, 0) < predictor.prefill(128, 0, 0)


def test_single_sequence_wait_does_not_double_count_prefill_contention():
    single = {**model(), "safe_concurrency": 1}
    predictor = Predictor(single["calibration"])
    replica = {"id": "r", "node": "n", "profile": "1g.10gb", "active": 1, "queue_ms": 0}
    estimate = predictor.estimate(replica, single, 512, {"cached_tokens": 0, "location": "miss"}, 0,
                                  SimpleNamespace(ttft_ms=1000, tpot_ms=100))
    assert estimate["parts_ms"]["queue"] > 0
    assert estimate["parts_ms"]["prefill"] == predictor.prefill(512, 0, 0)


def test_multi_sequence_prefill_uses_remaining_overlap():
    multi = {**model(), "safe_concurrency": 2}
    predictor = Predictor(multi["calibration"])
    replica = {"id": "r", "node": "n", "profile": "1g.10gb", "active": 2, "queue_ms": 0}
    estimate = predictor.estimate(replica, multi, 512, {"cached_tokens": 0, "location": "miss"}, 0,
                                  SimpleNamespace(ttft_ms=1000, tpot_ms=100))
    assert estimate["parts_ms"]["queue"] > 0
    assert estimate["parts_ms"]["prefill"] == predictor.prefill(512, 0, 1)


async def test_worker_rejects_truncated_model_stream():
    from inference.worker.engine import stream_generation

    transport = httpx.MockTransport(lambda _request: httpx.Response(
        200, text='data: {"choices":[{"text":"partial"}]}\n\n'
    ))
    async with httpx.AsyncClient(transport=transport) as client:
        body = {"model": "model", "prompt": "hello", "max_tokens": 1}
        with pytest.raises(RuntimeError, match="ended before completion"):
            _ = [event async for event in stream_generation(body, None, client, "gpu", False, "http://model")]


async def test_worker_rejects_model_error_stream():
    from inference.worker.engine import stream_generation

    transport = httpx.MockTransport(lambda _request: httpx.Response(
        200, text='data: {"error":{"message":"engine failed"}}\n\ndata: [DONE]\n\n'
    ))
    async with httpx.AsyncClient(transport=transport) as client:
        body = {"model": "model", "prompt": "hello", "max_tokens": 1}
        with pytest.raises(RuntimeError, match="vLLM completion stream failed"):
            _ = [event async for event in stream_generation(body, None, client, "gpu", False, "http://model")]
