"""Replay deterministic cold/warm workloads against either routing-policy deployment."""
import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx


async def run(args):
    semaphore = asyncio.Semaphore(args.concurrency)
    results = []
    async with httpx.AsyncClient(timeout=300) as client:
        async def one(index):
            async with semaphore:
                prompt = ((f"Topic {index}. " if index < args.requests // 2 else "Shared context. ") + "distributed systems " * 128)
                body = {"model": "Qwen2.5-1.5B-Instruct", "prompt": prompt, "max_tokens": args.tokens,
                        "slo": {"ttft_ms": 500, "tpot_ms": 50}}
                async with client.stream("POST", args.url + "/v1/infer", json=body) as response:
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
