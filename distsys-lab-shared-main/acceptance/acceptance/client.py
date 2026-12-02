"""HTTP client for the system contract (api-contract.md sections 2-3)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

CLIENT_TIMEOUT = 120.0


@dataclass
class Stream:
    status: int
    headers: httpx.Headers
    body: dict | None = None
    request_id: str | None = None
    conversation_id: str | None = None
    t_sent: float = 0.0
    t_headers: float | None = None
    t_first_token: float | None = None
    t_done: float | None = None
    chunks: list[dict] = field(default_factory=list)
    contents: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    done: bool = False
    error: dict | None = None

    @property
    def text(self) -> str:
        return "".join(self.contents)

    @property
    def accepted(self) -> bool:
        return self.status == 200 and self.request_id is not None


def auth(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def chat_body(model: str, prompt: str, max_tokens: int, **extra) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "seed": 1234,
    }
    body.update(extra)
    return body


def stream_chat(
    base: str,
    body: dict,
    key: str | None = None,
    stop_after_tokens: int | None = None,
    on_headers=None,
    timeout: float = CLIENT_TIMEOUT,
) -> Stream:
    """POST /v1/chat/completions and read the SSE stream.

    on_headers(stream) runs once the response headers are in, before any event is read.
    stop_after_tokens closes the connection after that many content events (test C4).
    """
    t_sent = time.monotonic()
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0)) as http:
        with http.stream("POST", f"{base}/v1/chat/completions", json=body, headers=auth(key)) as r:
            s = Stream(status=r.status_code, headers=r.headers, t_sent=t_sent, t_headers=time.monotonic())
            s.request_id = r.headers.get("x-request-id")
            s.conversation_id = r.headers.get("x-conversation-id")
            if r.status_code != 200:
                r.read()
                try:
                    s.body = r.json()
                except ValueError:
                    s.body = {"raw": r.text}
                return s
            if on_headers:
                on_headers(s)
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    s.done = True
                    s.t_done = time.monotonic()
                    break
                event = json.loads(data)
                if "error" in event:
                    s.error = event["error"]
                    break
                s.chunks.append(event)
                for choice in event.get("choices", []):
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        if s.t_first_token is None:
                            s.t_first_token = time.monotonic()
                        s.contents.append(content)
                    if choice.get("finish_reason"):
                        s.finish_reason = choice["finish_reason"]
                if stop_after_tokens is not None and len(s.contents) >= stop_after_tokens:
                    break
            return s


class Api:
    """Plain JSON calls against one entrypoint."""

    def __init__(self, base: str, timeout: float = 30.0):
        self.base = base
        self.http = httpx.Client(base_url=base, timeout=timeout)

    def get(self, path: str, key: str | None = None, **params) -> httpx.Response:
        return self.http.get(path, headers=auth(key), params=params or None)

    def post(self, path: str, body: dict, key: str | None = None) -> httpx.Response:
        return self.http.post(path, json=body, headers=auth(key))

    def delete(self, path: str, key: str | None = None) -> httpx.Response:
        return self.http.delete(path, headers=auth(key))

    def request(self, request_id: str, key: str | None) -> httpx.Response:
        return self.get(f"/v1/requests/{request_id}", key)

    def wait_status(self, request_id: str, key: str, until: set[str], timeout: float = CLIENT_TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            r = self.request(request_id, key)
            if r.status_code == 200 and r.json()["status"] in until:
                return r.json()
            if time.monotonic() > deadline:
                raise AssertionError(f"request {request_id} not in {until} after {timeout}s; last: {r.status_code} {r.text}")
            time.sleep(0.1)
