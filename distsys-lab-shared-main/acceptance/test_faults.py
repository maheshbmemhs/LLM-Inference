"""Tier 2: the failure steps of the functional requirements, with faults F1-F3 from contract section 5.

The suite cannot see which worker serves a request, so worker faults kill every worker, which is at least as hard as F1.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from acceptance.client import chat_body, stream_chat
from conftest import STALE_RUNNING_BOUND
from test_functional import metric, reachable, scrape

pytestmark = pytest.mark.faults

RECOVERY_TIMEOUT = 900.0


def send_until_accepted(base, body, key, timeout=RECOVERY_TIMEOUT):
    """Resend only requests the system rejected (no X-Request-Id); an accepted request is never resent.

    Returns the accepted request id, whether its stream reached [DONE] within CLIENT_TIMEOUT, and the number of rejections.
    """
    deadline = time.monotonic() + timeout
    rejected = 0
    while True:
        accepted = {}
        try:
            s = stream_chat(base, body, key, on_headers=lambda s, acc=accepted: acc.update(id=s.request_id))
            done = s.done
        except httpx.TransportError:
            done = False
        if accepted.get("id"):
            return accepted["id"], done, rejected
        rejected += 1
        assert time.monotonic() < deadline, f"still rejected after {timeout}s"
        time.sleep(1)


@pytest.mark.fr("FR-3")
def test_fr3_conversation_survives_worker_crash(api, model, user, faults, max_tokens, evidence):
    """C5 with F1: after turn 1, every worker is killed; turn 2 still completes with the earlier turn as context, and the conversation holds exactly the two turns."""
    _, key = user
    t1 = stream_chat(api.base, chat_body(model, "My favourite city is Utrecht.", max_tokens), key)
    assert t1.accepted and t1.done
    for w in faults.with_role("worker"):
        faults.kill(w)
    t2_id, streamed, rejected = send_until_accepted(
        api.base, chat_body(model, "Which city did I name?", max_tokens, conversation_id=t1.conversation_id), key
    )
    record = api.wait_status(t2_id, key, {"completed", "failed"}, timeout=RECOVERY_TIMEOUT)
    evidence("rejected_before_accept", rejected)
    evidence("stream_done_within_client_timeout", streamed)
    evidence("turn2_record", {k: record[k] for k in ("status", "attempts", "created_at", "finished_at")})
    assert record["status"] == "completed", f"turn 2 ended {record['status']}: {record['error']}"
    turns = api.get(f"/v1/conversations/{t1.conversation_id}", key).json()["turns"]
    assert [t["request_id"] for t in turns] == [t1.request_id, t2_id]
    assert turns[0]["assistant_message"] == t1.text


@pytest.mark.fr("FR-4")
def test_fr4_running_request_does_not_stay_running_after_worker_crash(api, model, user, faults, evidence):
    """C6 with F1: while a request runs, every worker is killed; within 10 s the status leaves running (or the stream keeps going), and all transitions stay legal."""
    _, key = user
    holder = {}
    headers = threading.Event()

    def on_headers(s):
        holder["s"] = s
        headers.set()

    def run():
        try:
            holder["result"] = stream_chat(
                api.base, chat_body(model, "Tell a long story about a lighthouse.", 256), key, on_headers=on_headers
            )
        except httpx.HTTPError as e:
            holder["exc"] = repr(e)

    threading.Thread(target=run, daemon=True).start()
    assert headers.wait(60), "request not accepted"
    rid = holder["s"].request_id
    api.wait_status(rid, key, {"running"}, timeout=120)
    kill_t = min(faults.kill(w) for w in faults.with_role("worker"))
    tokens_at_kill = len(holder["s"].contents)

    observed = ["running"]
    left_running_after = None
    stall = None
    last_tokens, last_change = tokens_at_kill, kill_t
    deadline = kill_t + RECOVERY_TIMEOUT
    while time.monotonic() < deadline:
        r = api.request(rid, key)
        now = time.monotonic()
        if r.status_code == 200:
            status = r.json()["status"]
            if status != observed[-1]:
                observed.append(status)
            if status != "running" and left_running_after is None:
                left_running_after = now - kill_t
            stream_over = "result" in holder or "exc" in holder
            if status in {"completed", "failed"} and stream_over:
                break
        n = len(holder["s"].contents)
        if n != last_tokens:
            stall = max(stall or 0, now - last_change)
            last_tokens, last_change = n, now
        time.sleep(0.1)

    continued = len(holder["s"].contents) > tokens_at_kill
    evidence("observed", " -> ".join(observed))
    evidence("left_running_after_s", None if left_running_after is None else round(left_running_after, 2))
    evidence("stream_continued", continued)
    evidence("max_stall_s", None if stall is None else round(stall, 2))
    for a, b in zip(observed, observed[1:]):
        assert a != "completed" and reachable(a, b), f"illegal transition {a} -> {b}"
    if continued and observed == ["running", "completed"]:
        assert stall is not None and stall <= STALE_RUNNING_BOUND, f"stream stalled {stall}s"
    else:
        assert (
            left_running_after is not None and left_running_after <= STALE_RUNNING_BOUND
        ), f"status still running {left_running_after}s after the kill"
    assert observed[-1] in {"completed", "failed"}, f"request never finished: {observed}"


@pytest.mark.fr("FR-8")
def test_fr8_worker_shows_down_after_crash(deployment, faults, evidence):
    """C10 with F1: after a worker is killed, llm_worker_up for it drops to 0 within 10 s."""
    worker = faults.with_role("worker")[0]
    url = deployment["metrics_url"]
    assert metric(scrape(url), "llm_worker_up", component=worker) == 1
    kill_t = faults.kill(worker)
    seen_down = None
    while time.monotonic() - kill_t < STALE_RUNNING_BOUND + 5:
        try:
            if metric(scrape(url), "llm_worker_up", component=worker) == 0:
                seen_down = time.monotonic() - kill_t
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    evidence("down_after_s", None if seen_down is None else round(seen_down, 2))
    assert seen_down is not None and seen_down <= STALE_RUNNING_BOUND, "worker not shown as down within 10 s"


@pytest.mark.fr("FR-5")
@pytest.mark.parametrize("role", ["state", "gateway"])
def test_fr5_result_stays_identical_when_a_component_crashes(apis, api, model, user, faults, max_tokens, role, evidence):
    """C7 with F2 (state) and F3 (gateway): while one component is down and restarting, every read that succeeds returns the same result, on every entrypoint."""
    _, key = user
    s = stream_chat(api.base, chat_body(model, "Give one fact about Rotterdam.", max_tokens), key)
    assert s.accepted and s.done
    api.wait_status(s.request_id, key, {"completed"}, timeout=30)
    expected = json.dumps(api.request(s.request_id, key).json()["result"], sort_keys=True)

    victim = faults.with_role(role)[0]
    kill_t = faults.kill(victim)
    copies, ok, errors = set(), 0, 0
    while time.monotonic() - kill_t < 15:
        for a in apis:
            try:
                r = a.request(s.request_id, key)
            except httpx.HTTPError:
                errors += 1
                continue
            if r.status_code == 200:
                ok += 1
                copies.add(json.dumps(r.json()["result"], sort_keys=True))
            else:
                errors += 1
        time.sleep(0.2)
    evidence("victim", victim)
    evidence("successful_reads", ok)
    evidence("failed_reads", errors)
    assert copies <= {expected}, f"conflicting versions while {victim} was down: {copies}"
    assert ok > 0, "no read succeeded on any entrypoint while the component was down"
