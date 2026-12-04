"""CPU-only Qwen3.5 development inference; not a measured backend."""

import asyncio
import threading

from ..events import sse
from ..settings import catalog, model_path


class CpuEngine:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        models = catalog()
        if len(models) != 1:
            raise ValueError("CPU mode requires exactly one model")
        model = next(iter(models.values()))
        if (model["id"], model["revision"]) != (
            "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"
        ):
            raise ValueError("CPU mode requires the contract development model and revision")
        path = model_path(model)
        if not (path / ".checkpoint-complete").is_file() or (
            path / ".checkpoint-complete"
        ).read_text().strip() != model["revision"]:
            raise RuntimeError(f"CPU model revision is not staged at {path}")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(path), dtype=torch.float32, local_files_only=True
        ).eval()
        self.lock = asyncio.Lock()

    async def stream(self, body):
        from transformers import StoppingCriteria, StoppingCriteriaList

        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        stop = threading.Event()
        tokenizer = self.tokenizer

        class StopOnDisconnect(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop.is_set()

        class TokenStreamer:
            def __init__(self):
                self.prompt = True
                self.ids = []
                self.emitted = ""

            def put(self, value):
                if self.prompt:
                    self.prompt = False
                    return
                for token in value.reshape(-1).tolist():
                    self.ids.append(token)
                    decoded = tokenizer.decode(
                        self.ids, skip_special_tokens=not body.get("ignore_eos", False),
                        clean_up_tokenization_spaces=False,
                    )
                    if not decoded.startswith(self.emitted):
                        raise RuntimeError("Tokenizer changed previously streamed text")
                    if decoded.endswith("\ufffd"):
                        continue
                    text = decoded[len(self.emitted):]
                    if text:
                        self.emitted = decoded
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", text))

            def end(self):
                pass

        def generate():
            streamer = TokenStreamer()
            try:
                temperature = body.get("temperature")
                options = {
                    "max_new_tokens": body["max_tokens"],
                    "do_sample": temperature is not None and temperature > 0,
                    "streamer": streamer,
                    "stopping_criteria": StoppingCriteriaList([StopOnDisconnect()]),
                }
                if options["do_sample"]:
                    options["temperature"] = temperature
                    if body.get("top_p") is not None:
                        options["top_p"] = body["top_p"]
                if body.get("ignore_eos"):
                    options["eos_token_id"] = []
                if body.get("seed") is not None:
                    self.torch.manual_seed(body["seed"])
                with self.torch.inference_mode():
                    self.model.generate(
                        input_ids=self.torch.tensor([body["token_ids"]], dtype=self.torch.long),
                        **options,
                    )
                if not stop.is_set():
                    reason = "length" if len(streamer.ids) >= body["max_tokens"] else "stop"
                    loop.call_soon_threadsafe(queue.put_nowait, ("end", (len(streamer.ids), reason)))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

        async with self.lock:
            task = asyncio.create_task(asyncio.to_thread(generate))
            try:
                while True:
                    kind, value = await queue.get()
                    if kind == "token":
                        yield sse("token", {"text": value, "tokens": 1})
                    elif kind == "end":
                        count, reason = value
                        yield sse("usage", {"completion_tokens": count})
                        yield sse("end", {"cache_observations": "unknown", "finish_reason": reason})
                        break
                    else:
                        raise RuntimeError("CPU model generation failed") from value
            finally:
                stop.set()
                await asyncio.shield(task)
