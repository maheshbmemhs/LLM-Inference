"""Express checkpoint locality as a soft Kubernetes scheduling preference."""

import os


def checkpoint_preference(model):
    return {"label": model.get("checkpoint_label", os.getenv("CHECKPOINT_LABEL", "inference.local/qwen-checkpoint")),
            "revision": model["revision"], "weight": 70}
