"""Validated request contracts shared by the workbench HTTP adapter and services."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Strategy = Literal["small", "large", "blend", "adaptive", "reject"]
Mode = Literal["chat", "blind", "retry"]
RewardVersion = Literal["baseline", "candidate"]
Winner = Literal["A", "B", "TIE"]


class StrictRequest(BaseModel):
    """Reject unknown fields rather than silently accepting misspelled controls."""

    model_config = ConfigDict(extra="forbid")


class Turn(StrictRequest):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class Request(StrictRequest):
    history: list[Turn] = Field(default_factory=list, max_length=24)
    message: str = Field(min_length=1, max_length=1000)
    strategy: Strategy = "small"
    mode: Mode = "chat"
    max_tokens: int = Field(default=48, ge=8, le=96)
    threshold: float = Field(default=0.4519, ge=-10, le=10, allow_inf_nan=False)
    head: RewardVersion = "baseline"
    consent: bool = False


class Vote(StrictRequest):
    comparison_id: str = Field(min_length=1, max_length=128)
    winner: Winner
    consent: bool = False
