"""Tier 1: functional requirements under normal operation (contract section 7, C1 and C3-C13)."""

from __future__ import annotations

import json
import re
import secrets
import threading
import time

import httpx
import pytest

from acceptance.client import Api, chat_body, stream_chat
from conftest import METRICS_TOLERANCE, REVOCATION_BOUND

ALLOWED = {("queued", "running"), ("running", "completed"), ("running", "failed"), ("failed", "queued")}


def reachable(a: str, b: str) -> bool:
    seen, frontier = {a}, [a]
    while frontier:
        nxt = [t for s in frontier for (f, t) in ALLOWED if f == s and t not in seen]
        if b in nxt:
            return True
        seen.update(nxt)
        frontier = nxt
    return False


def check_error_body(r: httpx.Response, code: str) -> None:
    body = r.json()
    assert set(body) == {"error"} and body["error"].get("code") == code, f"error body: {r.text}"
    assert isinstance(body["error"].get("message"), str)


def completed(api: Api, s, key: str) -> dict:
    assert s.accepted and s.done, f"stream not completed: status {s.status}, done {s.done}, error {s.error}"
    return api.wait_status(s.request_id, key, {"completed"}, timeout=30)


@pytest.mark.fr("FR-1")
def test_fr1_request_id_and_status_record_exist_when_headers_arrive(api, model, user, max_tokens, evidence):
    """C1: 200 with X-Request-Id arrives before the first token, and GET /v1/requests/{id} returns the record at once."""
    _, key = user
    seen = {}

    def on_headers(s):
        r = api.request(s.request_id, key)
        seen["status_code"] = r.status_code
        seen["record"] = r.json() if r.status_code == 200 else r.text

    s = stream_chat(api.base, chat_body(model, "Name three colours.", max_tokens), key, on_headers=on_headers)
    evidence("request_id", s.request_id)
    evidence("record_at_headers", seen.get("record"))
    assert s.status == 200 and s.request_id, f"not accepted: {s.status} {s.body}"
    assert seen["status_code"] == 200, f"no status record when headers arrived: {seen}"
    assert seen["record"]["id"] == s.request_id
    assert seen["record"]["status"] in {"queued", "running", "completed"}
    assert all(c.get("id") == s.request_id for c in s.chunks), "a chunk id differs from X-Request-Id"


@pytest.mark.fr("FR-2")
def test_fr2_tokens_stream_one_per_event_and_end_with_done(api, model, user, max_tokens, count_tokens, evidence):
    """C3: each event carries at most one token, the stream ends with finish_reason and [DONE], and with ignore_eos the output is exactly max_tokens tokens."""
    _, key = user
    s = stream_chat(api.base, chat_body(model, "Write a short poem about the sea.", max_tokens), key)
    n = count_tokens(s.text)
    evidence("request_id", s.request_id)
    evidence("content_events", len(s.contents))
    evidence("tokens", n)
    evidence("ttft_s", round(s.t_first_token - s.t_sent, 3) if s.t_first_token else None)
    evidence("e2e_s", round(s.t_done - s.t_sent, 3) if s.t_done else None)
    evidence("text", s.text)
    assert s.accepted and s.done, f"status {s.status}, done {s.done}, error {s.error}"
    assert s.finish_reason in {"stop", "length"}
    assert n == max_tokens, f"{n} tokens, expected {max_tokens}"
    assert max_tokens - 2 <= len(s.contents) <= max_tokens, f"{len(s.contents)} content events for {max_tokens} tokens"


@pytest.mark.fr("FR-2")
def test_fr2_result_is_stored_after_client_disconnects(api, model, user, count_tokens, evidence):
    """C4: disconnect after 5 tokens; the request still completes with max_tokens tokens."""
    _, key = user
    max_tokens = 32
    s = stream_chat(api.base, chat_body(model, "Explain what a distributed system is.", max_tokens), key, stop_after_tokens=5)
    assert s.accepted and not s.done
    record = api.wait_status(s.request_id, key, {"completed", "failed"})
    evidence("request_id", s.request_id)
    evidence("record", record)
    assert record["status"] == "completed"
    assert record["result"]["output_tokens"] == max_tokens
    assert count_tokens(record["result"]["content"]) == max_tokens
    assert record["result"]["content"].startswith(s.text)


@pytest.mark.fr("FR-3")
def test_fr3_conversation_keeps_both_turns(api, model, user, max_tokens, evidence):
    """C5 (structure): turn 2 sends only the new message with conversation_id; the conversation then holds both turns."""
    _, key = user
    t1 = stream_chat(api.base, chat_body(model, "My favourite animal is the pelican.", max_tokens), key)
    assert t1.accepted and t1.done
    cid = t1.conversation_id
    assert cid, "no X-Conversation-Id on the first turn"
    assert all(c.get("conversation_id") == cid for c in t1.chunks)
    t2 = stream_chat(api.base, chat_body(model, "And what is yours?", max_tokens, conversation_id=cid), key)
    assert t2.accepted and t2.done, f"turn 2: {t2.status} {t2.body} {t2.error}"
    conv = api.get(f"/v1/conversations/{cid}", key)
    evidence("conversation", conv.text)
    assert conv.status_code == 200
    turns = conv.json()["turns"]
    assert [t["request_id"] for t in turns] == [t1.request_id, t2.request_id]
    assert turns[0]["user_message"] == "My favourite animal is the pelican."
    assert turns[1]["user_message"] == "And what is yours?"
    assert all(t["status"] == "completed" and t["assistant_message"] for t in turns)


@pytest.mark.fr("FR-3")
def test_fr3_model_answers_from_earlier_turn(api, model, user, evidence):
    """C5 (content): a canary word given in turn 1 comes back in turn 2, which does not repeat it. Needs a real model."""
    _, key = user
    canary = f"ZEBRA{secrets.randbelow(900) + 100}"
    body1 = chat_body(model, f"Remember this code word: {canary}. Reply only with OK.", 8, ignore_eos=False)
    t1 = stream_chat(api.base, body1, key)
    assert t1.accepted and t1.done and t1.conversation_id
    body2 = chat_body(
        model, "What was the code word? Reply with the code word only.", 16, ignore_eos=False, conversation_id=t1.conversation_id
    )
    t2 = stream_chat(api.base, body2, key)
    evidence("canary", canary)
    evidence("turn2_answer", t2.text)
    assert t2.accepted and t2.done
    assert canary in t2.text.replace(" ", ""), f"turn 2 answer {t2.text!r} does not contain {canary}"


@pytest.mark.fr("FR-3")
def test_fr3_conversation_rules(api, model, user, other_user, max_tokens):
    """Conversations need a key (401), an unknown or foreign id gets 404, and a busy conversation gets 409."""
    _, key = user
    _, other_key = other_user
    r = api.post("/v1/chat/completions", chat_body(model, "hi", 4, stream=False, conversation_id="nope"))
    assert r.status_code == 401
    check_error_body(r, "unauthorized")
    r = api.post("/v1/chat/completions", chat_body(model, "hi", 4, stream=False, conversation_id="does-not-exist"), key)
    assert r.status_code == 404
    check_error_body(r, "not_found")

    t1 = stream_chat(api.base, chat_body(model, "Hello.", max_tokens), key)
    assert t1.conversation_id
    r = api.post("/v1/chat/completions", chat_body(model, "hi", 4, stream=False, conversation_id=t1.conversation_id), other_key)
    assert r.status_code == 404

    busy = {}

    def on_headers(s):
        r = api.post("/v1/chat/completions", chat_body(model, "hi", 4, stream=False, conversation_id=t1.conversation_id), key)
        busy["status"] = r.status_code

    stream_chat(api.base, chat_body(model, "Count to fifty.", 64, conversation_id=t1.conversation_id), key, on_headers=on_headers)
    assert busy["status"] == 409, f"second turn while the first is running: {busy['status']}"


@pytest.mark.fr("FR-4")
def test_fr4_status_follows_allowed_transitions(api, model, user, evidence):
    """C6: polled every 100 ms, the status only moves along queued -> running -> completed (or running -> failed -> queued)."""
    _, key = user
    observed: list[str] = []
    stop = threading.Event()

    def poll(request_id):
        while not stop.is_set():
            r = api.request(request_id, key)
            if r.status_code == 200:
                status = r.json()["status"]
                if not observed or observed[-1] != status:
                    observed.append(status)
                if status == "completed":
                    return
            time.sleep(0.1)

    poller: list[threading.Thread] = []

    def on_headers(s):
        t = threading.Thread(target=poll, args=(s.request_id,), daemon=True)
        t.start()
        poller.append(t)

    s = stream_chat(api.base, chat_body(model, "List the planets of the solar system.", 32), key, on_headers=on_headers)
    poller[0].join(timeout=30)
    stop.set()
    evidence("observed", " -> ".join(observed))
    assert s.done
    assert observed and observed[-1] == "completed", f"never saw completed: {observed}"
    for a, b in zip(observed, observed[1:]):
        assert a != "completed", "status changed after completed"
        assert reachable(a, b), f"illegal transition {a} -> {b}"
    record = api.request(s.request_id, key).json()
    assert record["result"] is not None and record["error"] is None
    assert record["started_at"] and record["finished_at"] and record["attempts"] >= 1


@pytest.mark.fr("FR-5")
def test_fr5_completed_result_is_identical_on_every_entrypoint(apis, api, model, user, max_tokens, evidence):
    """C7 (no fault): a completed result fetched 5 times through every entrypoint is byte-identical, and equals the streamed text."""
    _, key = user
    s = stream_chat(api.base, chat_body(model, "Give one fact about Amsterdam.", max_tokens), key)
    completed(api, s, key)
    copies = set()
    for a in apis:
        for _ in range(5):
            r = a.request(s.request_id, key)
            assert r.status_code == 200, f"{a.base}: {r.status_code}"
            copies.add(json.dumps(r.json()["result"], sort_keys=True))
    evidence("entrypoints", len(apis))
    evidence("distinct_results", len(copies))
    assert len(copies) == 1
    assert json.loads(copies.pop())["content"] == s.text


@pytest.mark.fr("FR-6")
def test_fr6_history_is_newest_first_and_read_your_writes(api, model, user, other_user, max_tokens, evidence):
    """C8: a request is in the history as soon as its id is returned, shows its result once [DONE] arrives, history is newest first and holds only the caller's requests."""
    _, key = user
    _, other_key = other_user
    at_headers = {}

    def on_headers(s):
        items = api.get("/v1/history", key, limit=50).json()["items"]
        at_headers["found"] = any(i["id"] == s.request_id for i in items)

    first = stream_chat(api.base, chat_body(model, "First history prompt.", max_tokens), key)
    second = stream_chat(api.base, chat_body(model, "Second history prompt.", max_tokens), key, on_headers=on_headers)
    assert at_headers["found"], "request missing from history right after its id was returned"

    items = api.get("/v1/history", key, limit=50).json()["items"]
    ids = [i["id"] for i in items]
    evidence("history_ids", ids[:5])
    assert ids.index(second.request_id) < ids.index(first.request_id), "history is not newest first"
    latest = next(i for i in items if i["id"] == second.request_id)
    assert latest["status"] == "completed" and latest["result"] == second.text
    assert latest["prompt"] == "Second history prompt."
    created = [i["created_at"] for i in items]
    assert created == sorted(created, reverse=True)

    other_ids = {i["id"] for i in api.get("/v1/history", other_key, limit=200).json()["items"]}
    assert not other_ids & set(ids), "another user's history contains this user's requests"

    page = api.get("/v1/history", key, limit=1).json()
    assert len(page["items"]) == 1 and page["next_before"]
    page2 = api.get("/v1/history", key, limit=1, before=page["next_before"]).json()
    assert page2["items"] and page2["items"][0]["id"] != page["items"][0]["id"]


@pytest.mark.fr("FR-7")
def test_fr7_models_lists_the_model_and_rejects_others(api, model, user, evidence):
    """C9: GET /v1/models lists MODEL; a request for any other model gets 404 model_not_found."""
    _, key = user
    r = api.get("/v1/models")
    evidence("models", r.text)
    assert r.status_code == 200
    assert model in [m["id"] for m in r.json()["data"]]
    r = api.post("/v1/chat/completions", chat_body("no-such-model", "hi", 4, stream=False), key)
    assert r.status_code == 404
    check_error_body(r, "model_not_found")


def scrape(url: str) -> dict[str, float]:
    samples: dict[str, float] = {}
    for line in httpx.get(url, timeout=10).text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^(\S+?(?:\{.*\})?)\s+(\S+)", line)
        if m:
            samples[m.group(1)] = float(m.group(2))
    return samples


def settled(url: str, quiet_for: int = 3, timeout: float = 60) -> dict[str, float]:
    """Scrape until the request counters stop moving, so requests from earlier tests are fully counted."""
    deadline = time.monotonic() + timeout
    last, same = None, 0
    while True:
        samples = scrape(url)
        now = (metric(samples, "llm_requests_total"), metric(samples, "llm_output_tokens_total"))
        same = same + 1 if now == last else 0
        if same >= quiet_for or time.monotonic() > deadline:
            return samples
        last = now
        time.sleep(1)


def metric(samples: dict[str, float], name: str, **labels) -> float:
    total = 0.0
    for key, value in samples.items():
        base, _, rest = key.partition("{")
        if base != name:
            continue
        if all(f'{k}="{v}"' in rest for k, v in labels.items()):
            total += value
    return total


@pytest.mark.fr("FR-8")
def test_fr8_metrics_exist_and_match_what_the_client_saw(api, deployment, model, user, max_tokens, evidence):
    """C10 (no fault): every metric in contract section 3.9 exists, and over 5 requests the counters match the client's own counts within 5%."""
    _, key = user
    url = deployment["metrics_url"]
    before = settled(url)
    names = {k.partition("{")[0] for k in before}
    required = [
        "llm_requests_total",
        "llm_input_tokens_total",
        "llm_output_tokens_total",
        "llm_ttft_seconds_bucket",
        "llm_e2e_latency_seconds_bucket",
        "llm_queue_depth",
        "llm_worker_up",
        "llm_gpu_energy_joules_total",
    ]
    missing = [n for n in required if n not in names]
    evidence("missing_metrics", missing)
    workers = [c["id"] for c in deployment["components"] if "worker" in c["roles"]]
    for w in workers:
        assert metric(before, "llm_worker_up", component=w) == 1, f"llm_worker_up for {w} is not 1"

    n = 5
    for i in range(n):
        s = stream_chat(api.base, chat_body(model, f"Say a number: {i}.", max_tokens), key)
        assert s.done
    want_requests = metric(before, "llm_requests_total", outcome="completed") + n
    want_tokens = metric(before, "llm_output_tokens_total") + n * max_tokens
    deadline = time.monotonic() + 30
    while True:
        after = scrape(url)
        got_requests = metric(after, "llm_requests_total", outcome="completed")
        got_tokens = metric(after, "llm_output_tokens_total")
        ok = (
            abs(got_requests - want_requests) <= METRICS_TOLERANCE * n
            and abs(got_tokens - want_tokens) <= METRICS_TOLERANCE * n * max_tokens
        )
        if ok or time.monotonic() > deadline:
            break
        time.sleep(1)
    evidence("completed_delta", got_requests - (want_requests - n))
    evidence("output_tokens_delta", got_tokens - (want_tokens - n * max_tokens))
    assert not missing, f"missing metrics: {missing}"
    assert ok, f"counters off: requests {got_requests} vs {want_requests}, tokens {got_tokens} vs {want_tokens}"


@pytest.mark.fr("FR-9")
def test_fr9_admin_adds_and_removes_users(apis, api, admin_key, new_user, evidence):
    """C11: a created user can make requests; after deletion the key gets 401 on every entrypoint within 5 s; a non-admin key on admin endpoints gets 403."""
    user_id, key = new_user()
    for a in apis:
        assert a.get("/v1/history", key).status_code == 200, f"new key refused on {a.base}"
    r = api.post("/v1/org/users", {"name": "x"}, key)
    assert r.status_code == 403
    check_error_body(r, "forbidden")
    assert api.post("/v1/org/users", {"name": "x"}).status_code == 401
    assert api.delete(f"/v1/org/users/{user_id}", key).status_code == 403

    r = api.delete(f"/v1/org/users/{user_id}", admin_key)
    assert r.status_code == 204
    t0 = time.monotonic()
    revoked = set()
    while len(revoked) < len(apis) and time.monotonic() - t0 < REVOCATION_BOUND:
        for a in apis:
            if a.get("/v1/history", key).status_code == 401:
                revoked.add(a.base)
        time.sleep(0.1)
    evidence("revocation_s", round(time.monotonic() - t0, 2))
    assert len(revoked) == len(apis), f"key still works after {REVOCATION_BOUND}s on {set(a.base for a in apis) - revoked}"
    assert api.delete(f"/v1/org/users/{user_id}", admin_key).status_code == 404


@pytest.mark.fr("FR-10")
def test_fr10_anonymous_request_streams_and_leaves_nothing(api, model, admin_key, user, max_tokens, evidence):
    """C12: an anonymous request streams normally; its id gets 404 for every key during and after the stream, and it never appears in any history."""
    _, key = user
    during = {}

    def on_headers(s):
        if s.request_id:
            during["admin"] = api.request(s.request_id, admin_key).status_code
            during["user"] = api.request(s.request_id, key).status_code

    s = stream_chat(api.base, chat_body(model, "Anonymous question: what is 2+2?", max_tokens), None, on_headers=on_headers)
    evidence("request_id", s.request_id)
    evidence("lookups_during_stream", during)
    assert s.status == 200 and s.done
    assert not s.conversation_id
    if s.request_id:
        assert set(during.values()) <= {404}
        assert api.request(s.request_id, admin_key).status_code == 404
        assert api.request(s.request_id, key).status_code == 404
        items = api.get("/v1/history", key, limit=200).json()["items"]
        assert s.request_id not in {i["id"] for i in items}
    assert "Anonymous question" not in json.dumps(api.get("/v1/history", key, limit=200).json())


@pytest.mark.fr("FR-11")
def test_fr11_other_users_data_looks_like_it_does_not_exist(api, model, user, other_user, max_tokens, evidence):
    """C13: user B asking for user A's request, conversation or history gets a 404 byte-identical to the one for a nonexistent id."""
    _, a_key = user
    _, b_key = other_user
    s = stream_chat(api.base, chat_body(model, "Private prompt of user A.", max_tokens), a_key)
    completed(api, s, a_key)
    fake = "x" * len(s.request_id)

    foreign = api.request(s.request_id, b_key)
    missing = api.request(fake, b_key)
    evidence("foreign_body", foreign.text)
    assert foreign.status_code == missing.status_code == 404
    check_error_body(foreign, "not_found")
    assert foreign.content == missing.content

    foreign_conv = api.get(f"/v1/conversations/{s.conversation_id}", b_key)
    missing_conv = api.get(f"/v1/conversations/{'x' * len(s.conversation_id)}", b_key)
    assert foreign_conv.status_code == missing_conv.status_code == 404
    assert foreign_conv.content == missing_conv.content

    b_items = api.get("/v1/history", b_key, limit=200).json()["items"]
    assert s.request_id not in {i["id"] for i in b_items}


@pytest.mark.fr("FR-11")
def test_fr11_missing_or_unknown_key_is_refused(api):
    """Contract section 2: no key on an authenticated endpoint, or an unknown key anywhere, gets 401."""
    r = api.get("/v1/history")
    assert r.status_code == 401
    check_error_body(r, "unauthorized")
    assert api.get("/v1/history", "sk-not-a-real-key").status_code == 401
    assert api.request("anything", "sk-not-a-real-key").status_code == 401
