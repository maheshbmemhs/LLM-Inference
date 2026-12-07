"""Replay deterministic cold/warm workloads against either routing-policy deployment."""
import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx


SHARED_CONTEXT = (
    "Context: A replicated key-value service runs on three nodes. Clients send reads and writes "
    "through a gateway. A leader appends updates to a durable log and replicates them to followers. "
    "A write succeeds after a majority acknowledges it. Followers can lag briefly, so reads may be "
    "stale unless clients use the leader or a quorum. If the leader fails, the remaining nodes elect "
    "a new one and replay committed log entries. Operators monitor request latency, queue depth, "
    "cache hit rate, and node health while scaling replicas."
)
QUESTIONS = (
    "How should the service keep writes available after a leader failure?",
    "Why can a follower return a stale read, and how can a client avoid it?",
    "Which signals would show that the gateway queue is becoming a bottleneck?",
    "How does majority acknowledgement protect a committed write?",
)


def build_prompt(index, total):
    question = QUESTIONS[index % len(QUESTIONS)]
    # Cold requests diverge in the first block; warm requests share the same
    # substantial prefix and differ only in the question after that prefix.
    prefix = f"Scenario {index}. " if index < total // 2 else ""
    return f"{prefix}{SHARED_CONTEXT}\nQuestion {index}: {question} Answer in two concise sentences."


async def run(args):
    semaphore = asyncio.Semaphore(args.concurrency)
    results = []
    api_key = os.getenv("INFERENCE_LOADTEST_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=300) as client:
        if api_key:
            check = await client.get(args.url + "/v1/history", headers=headers)
            if check.status_code != 200:
                raise RuntimeError("INFERENCE_LOADTEST_API_KEY must be a valid user API key")
        async def one(index):
            async with semaphore:
                prompt = build_prompt(index, args.requests)
                body = {"model": "Qwen2.5-1.5B-Instruct", "prompt": prompt, "max_tokens": args.tokens,
                        "slo": {"ttft_ms": 500, "tpot_ms": 50}}
                async with client.stream("POST", args.url + "/v1/infer", json=body, headers=headers) as response:
                    if not response.is_success:
                        results.append({"status": response.status_code})
                        return
                    event = ""
                    async for line in response.aiter_lines():
                        if line.startswith("event: "):
                            event = line[7:]
                        if line.startswith("data: ") and event in ("complete", "error"):
                            results.append(json.loads(line[6:]))
        start = time.monotonic()
        await asyncio.gather(*(one(i) for i in range(args.requests)))
    elapsed = time.monotonic() - start
    completed = [r for r in results if r.get("status") == "completed"]
    summary = {"completed": len(completed), "failed_or_rejected": len(results)-len(completed),
               "authenticated_requests": bool(api_key),
               "requests_per_second": len(completed)/elapsed,
               "slo_attainment": statistics.mean(r["slo_met"] for r in completed) if completed else None,
               "mean_ttft_ms": statistics.mean(r["actual_ttft_ms"] for r in completed) if completed else None}
    print(json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps({"summary": summary, "requests": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=30)
    parser.add_argument("--output")
    asyncio.run(run(parser.parse_args()))
