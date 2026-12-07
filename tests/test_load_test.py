import json
from argparse import Namespace

import httpx

from scripts import load_test


def test_load_prompts_have_distinct_cold_starts_and_shared_warm_prefix():
    cold_a = load_test.build_prompt(0, 6)
    cold_b = load_test.build_prompt(1, 6)
    warm_a = load_test.build_prompt(3, 6)
    warm_b = load_test.build_prompt(4, 6)
    assert cold_a.startswith("Scenario 0.") and cold_b.startswith("Scenario 1.")
    assert warm_a.startswith(load_test.SHARED_CONTEXT)
    assert warm_b.startswith(load_test.SHARED_CONTEXT)
    assert warm_a != warm_b
    assert "Question" in warm_a and "Answer in two concise sentences." in warm_a


async def test_authenticated_load_test_sends_user_key_and_reports_visibility(monkeypatch, capsys):
    monkeypatch.setenv("INFERENCE_LOADTEST_API_KEY", "user-test-key")
    seen = []

    def handle(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        if request.url.path == "/v1/history":
            return httpx.Response(200, json={"items": []})
        return httpx.Response(200, text='event: complete\ndata: {"status":"completed","slo_met":true,"actual_ttft_ms":42}\n\n')

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(load_test.httpx, "AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs))
    await load_test.run(Namespace(url="http://test", requests=2, concurrency=2, tokens=1, output=None))

    assert seen == [
        ("/v1/history", "Bearer user-test-key"),
        ("/v1/infer", "Bearer user-test-key"),
        ("/v1/infer", "Bearer user-test-key"),
    ]
    summary = json.loads(capsys.readouterr().out)
    assert summary["completed"] == 2
    assert summary["authenticated_requests"] is True
