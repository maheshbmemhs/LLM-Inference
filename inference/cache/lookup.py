"""Worker-side Mooncake prefix observation for routing."""

import time

import httpx


async def lookup_mooncake(client, payload):
    started = time.monotonic()
    try:
        response = await client.post("http://127.0.0.1:8120/lookup", json=payload, timeout=.5)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return {"cached_tokens": 0, "location": "unknown", "lookup_ms": (time.monotonic() - started) * 1000,
                "source": "lookup-unavailable"}
