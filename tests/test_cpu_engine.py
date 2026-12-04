import json
import sys
import types
from contextlib import nullcontext

import pytest

from inference.worker.cpu import CpuEngine


class TokenValues:
    def __init__(self, values):
        self.values = values

    def reshape(self, _shape):
        return self

    def tolist(self):
        return self.values


async def test_cpu_engine_streams_real_model_output_and_forwards_parameters(monkeypatch):
    class StoppingCriteria:
        pass

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        StoppingCriteria=StoppingCriteria, StoppingCriteriaList=list,
    ))
    options_seen = {}
    engine = CpuEngine.__new__(CpuEngine)
    engine.lock = __import__("asyncio").Lock()
    engine.tokenizer = types.SimpleNamespace(
        decode=lambda ids, **kwargs: "".join({1: "A", 2: "B"}[token] for token in ids)
    )
    engine.torch = types.SimpleNamespace(
        long="long", tensor=lambda values, dtype: values,
        inference_mode=nullcontext, manual_seed=lambda value: options_seen.update(seed=value),
    )

    def generate(**options):
        options_seen.update(options)
        streamer = options["streamer"]
        streamer.put(TokenValues([99]))
        streamer.put(TokenValues([1]))
        streamer.put(TokenValues([2]))
        streamer.end()

    engine.model = types.SimpleNamespace(generate=generate)
    events = [event async for event in engine.stream({
        "token_ids": [99], "max_tokens": 2, "temperature": 0.7,
        "top_p": 0.8, "seed": 42, "ignore_eos": True,
    })]
    assert [json.loads(event.split("data: ")[1])["text"] for event in events[:2]] == ["A", "B"]
    assert '"completion_tokens": 2' in events[2]
    assert '"finish_reason": "length"' in events[3]
    assert options_seen["seed"] == 42
    assert options_seen["eos_token_id"] == []
    assert options_seen["temperature"] == 0.7
    assert options_seen["top_p"] == 0.8


async def test_cpu_engine_surfaces_model_failure(monkeypatch):
    class StoppingCriteria:
        pass

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        StoppingCriteria=StoppingCriteria, StoppingCriteriaList=list,
    ))
    engine = CpuEngine.__new__(CpuEngine)
    engine.lock = __import__("asyncio").Lock()
    engine.tokenizer = None
    engine.torch = types.SimpleNamespace(
        long="long", tensor=lambda values, dtype: values, inference_mode=nullcontext,
    )

    def fail(**_options):
        raise ValueError("model error")

    engine.model = types.SimpleNamespace(generate=fail)
    with pytest.raises(RuntimeError, match="CPU model generation failed"):
        _ = [event async for event in engine.stream({"token_ids": [1], "max_tokens": 1})]
