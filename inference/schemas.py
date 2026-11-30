from pydantic import BaseModel, Field


class SLO(BaseModel):
    ttft_ms: float = Field(gt=0, le=300000, allow_inf_nan=False)
    tpot_ms: float = Field(gt=0, le=30000, allow_inf_nan=False)


class InferenceRequest(BaseModel):
    model: str
    prompt: str = Field(min_length=1, max_length=100000)
    max_tokens: int = Field(default=200, ge=1, le=32768)
    slo: SLO


class Replica(BaseModel):
    id: str
    model: str
    revision: str
    endpoint: str
    node: str = "unassigned"
    profile: str = "whole-gpu"
    state: str = "pending"
    active: int = 0
    queue_ms: float = 0
    heartbeat: float = 0
    checkpoint: bool = False
    created_at: float = 0
    ready_at: float | None = None
