"""Read vLLM workload and Mooncake counters for the controller."""

import httpx
from prometheus_client.parser import text_string_to_metric_families


async def engine_measurements(client, vllm_url):
    measurements = {}
    try:
        response = await client.get(vllm_url + "/metrics", timeout=2)
        response.raise_for_status()
        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                if sample.name in ("vllm:num_requests_running", "vllm:num_requests_waiting") or "mooncake_store_operation" in sample.name and sample.name.endswith(("_bytes_total", "_failed_keys_total")):
                    key = sample.name + ":" + sample.labels.get("operation", "") + ":" + sample.labels.get("status", "")
                    measurements[key] = measurements.get(key, 0) + sample.value
    except (httpx.HTTPError, ValueError):
        pass
    return measurements
