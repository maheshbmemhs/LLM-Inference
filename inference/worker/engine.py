"""Inference streaming through simulation or a colocated vLLM engine."""

import asyncio
import json

from ..events import sse


async def stream_generation(body, request, client, mode, mooncake, vllm_url):
    if mode == "simulation":
        prediction = body["prediction"]
        await asyncio.sleep(sum(prediction["parts_ms"].values()) / 1000)
        words = ("This is a simulated inference response. Distributed systems coordinate independent "
                 "workers through communication, scheduling, shared state, and fault recovery. ").split()
        for i in range(body["max_tokens"]):
            if await request.is_disconnected():
                break
            if i:
                await asyncio.sleep(prediction["tpot_ms"] / 1000)
            yield sse("token", {"text": words[i % len(words)] + " ", "tokens": 1})
        yield sse("end", {"cache_observations": "simulated", "finish_reason": "length"})
        return

    payload = {
        "model": body["model"],
        "prompt": body.get("token_ids", body["prompt"]),
        "max_tokens": body["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": body.get("temperature") if body.get("temperature") is not None else 0,
    }
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    if body.get("seed") is not None:
        payload["seed"] = body["seed"]
    if body.get("ignore_eos"):
        payload["ignore_eos"] = True
        payload["skip_special_tokens"] = False
    if mooncake:
        payload["kv_transfer_params"] = {"skip_remote": body["prediction"]["cached_tokens"] == 0}
    finish_reason = None
    done = False
    async with client.stream("POST", vllm_url + "/v1/completions", json=payload) as upstream:
        upstream.raise_for_status()
        async for line in upstream.aiter_lines():
            if line == "data: [DONE]":
                done = True
                break
            if not line.startswith("data: "):
                continue
            item = json.loads(line[6:])
            if item.get("error"):
                raise RuntimeError("vLLM completion stream failed")
            for choice in item.get("choices", []):
                if choice.get("finish_reason") in {"stop", "length"}:
                    finish_reason = choice["finish_reason"]
                if choice.get("text"):
                    yield sse("token", {"text": choice["text"], "tokens": None})
            if item.get("usage"):
                yield sse("usage", item["usage"])
    if not done:
        raise RuntimeError("Model stream ended before completion")
    yield sse("end", {"cache_observations": "unknown", "finish_reason": finish_reason or "length"})
