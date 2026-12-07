"""Transparent benchmark interpolation, cache cost comparison, and replica selection."""
import json
import math
from pathlib import Path


class Predictor:
    def __init__(self, calibration):
        self.table = json.loads(Path(calibration).read_text())

    def prefill(self, prompt, cached, concurrency):
        points = self.table["samples"]
        if self.table["source"] == "measured" and cached == 0 and concurrency == 0:
            cold = sorted((p for p in points if p["cached_tokens"] == 0 and p["concurrency"] == 0),
                          key=lambda p: p["prompt_tokens"])
            if cold:
                if prompt <= cold[0]["prompt_tokens"]:
                    return cold[0]["prefill_ms"]
                for lower, upper in zip(cold, cold[1:]):
                    if prompt <= upper["prompt_tokens"]:
                        fraction = (prompt - lower["prompt_tokens"]) / (upper["prompt_tokens"] - lower["prompt_tokens"])
                        return lower["prefill_ms"] + fraction * (upper["prefill_ms"] - lower["prefill_ms"])
                return cold[-1]["prefill_ms"] * prompt / cold[-1]["prompt_tokens"]
        def distance(p):
            return (math.log2((prompt + 1) / (p["prompt_tokens"] + 1)) ** 2
                    + 4 * (cached / max(prompt, 1) - p["cached_tokens"] / p["prompt_tokens"]) ** 2
                    + ((concurrency - p["concurrency"]) / 2) ** 2)
        nearest = sorted(((distance(p), p) for p in points), key=lambda x: x[0])[:4]
        if nearest[0][0] < 1e-10:
            return nearest[0][1]["prefill_ms"]
        weights = [(1 / max(d, 1e-6), p["prefill_ms"]) for d, p in nearest]
        estimate = sum(w * t for w, t in weights) / sum(w for w, _ in weights)
        # Conservative extrapolation beyond measured lengths/concurrency.
        estimate *= max(1, prompt / max(p["prompt_tokens"] for p in points))
        estimate *= max(1, (concurrency + 1) / (max(p["concurrency"] for p in points) + 1))
        return estimate

    def estimate(self, replica, model, tokens, cache, elapsed_ms, slo, reserved=0):
        c = self.table
        if c["source"] == "measured" and (c["profile"] != replica["profile"] or c.get("model_revision") != model["revision"]):
            raise ValueError("Measured calibration does not match the replica profile/model revision")
        active = max(replica["active"], reserved)
        # Queued requests finish waiting before prefill. At most the other
        # available sequence slots can still be busy when this prefill starts.
        prefill_concurrency = min(active, max(0, model["safe_concurrency"] - 1))
        cached = min(cache.get("cached_tokens", 0), max(0, tokens - 1))
        remote = cache.get("location") == "remote"
        transfer = (c["transfer_startup_ms"] + cached * model["kv_bytes_per_token"] /
                    c["bandwidth_bytes_per_ms"]) if remote and cached else 0
        warm = self.prefill(tokens, cached, prefill_concurrency)
        cold = self.prefill(tokens, 0, prefill_concurrency)
        reuse = cached > 0 and warm + transfer < cold
        parts = {"queue": max(replica.get("queue_ms", 0), max(0, active - model["safe_concurrency"] + 1) * c["decode_ms"]),
                 "lookup": cache.get("lookup_ms", c["lookup_ms"]),
                 "transfer": transfer if reuse else 0,
                 "prefill": warm if reuse else cold, "overhead": c["overhead_ms"]}
        tpot = c["decode_ms"] * (1 + active * .25) * (1 + tokens / model["context_limit"] * .1)
        total = elapsed_ms + sum(parts.values())
        return {"replica_id": replica["id"], "node": replica["node"], "profile": replica["profile"],
                "parts_ms": parts, "ttft_ms": total, "tpot_ms": tpot,
                "cached_tokens": cached if reuse else 0,
                "cache_available_tokens": cached,
                "cache_location": cache.get("location", "miss") if reuse else ("unknown" if cache.get("location") == "unknown" else "miss"),
                "cache_decision": "reuse" if reuse else "recompute" if cached else cache.get("location", "miss"),
                "meets_slo": total <= slo.ttft_ms and tpot <= slo.tpot_ms,
                "violation": max(total / slo.ttft_ms, tpot / slo.tpot_ms),
                "calibration_source": c["source"]}


def choose(candidates):
    feasible = [c for c in candidates if c["meets_slo"]]
    return min(feasible, key=lambda c: c["ttft_ms"]) if feasible else min(candidates, key=lambda c: c["violation"])
