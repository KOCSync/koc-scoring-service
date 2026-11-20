"""Body API — khớp content-service (AiScoringPort) và campaign-service (ScoringPorts.AiScoringPort)."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

from engine.niche import NICHES
from engine.scoring import METRICS

MAX_BATCH = 1000
MAX_KOCS = 500
PLATFORMS = {"TIKTOK", "FACEBOOK", "INSTAGRAM", "YOUTUBE"}


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


class PostRecord(CamelModel):
    snapshot_id: UUID
    post_id: UUID
    koc_id: UUID
    platform: str
    published_at: datetime | None = None
    checked_at: datetime
    views: int | None = Field(default=None, ge=0)
    likes: int | None = Field(default=None, ge=0)
    comments: int | None = Field(default=None, ge=0)
    shares: int | None = Field(default=None, ge=0)
    title: str | None = Field(default=None, max_length=500)
    description: str | None = Field(default=None, max_length=5000)
    hashtags: list[str] | None = Field(default=None, max_length=200)

    @field_validator("platform")
    @classmethod
    def known_platform(cls, v: str) -> str:
        v = v.upper()
        if v not in PLATFORMS:
            raise ValueError(f"platform không hợp lệ: {v}")
        return v


class IngestPostsRequest(CamelModel):
    posts: list[PostRecord] = Field(max_length=MAX_BATCH)


class KocOrderTotals(CamelModel):
    koc_id: UUID
    orders: int = Field(ge=0)
    revenue: Decimal = Field(ge=0)


class IngestOrdersRequest(CamelModel):
    kocs: list[KocOrderTotals] = Field(max_length=MAX_BATCH)


class IngestResponse(CamelModel):
    accepted: int


class ScoreRequest(CamelModel):
    campaign_id: UUID
    niches: list[str] = Field(default_factory=list, max_length=2)
    weights: dict[str, Decimal]
    missing_as_zero: bool = False
    koc_ids: list[UUID] = Field(max_length=MAX_KOCS)

    @field_validator("niches")
    @classmethod
    def known_niches(cls, v: list[str]) -> list[str]:
        bad = [n for n in v if n not in NICHES]
        if bad:
            raise ValueError(f"Ngách không hợp lệ: {bad}")
        return v

    @field_validator("weights")
    @classmethod
    def valid_weights(cls, v: dict[str, Decimal]) -> dict[str, Decimal]:
        bad = [k for k in v if k not in METRICS]
        if bad:
            raise ValueError(f"Chỉ số không hợp lệ: {bad}")
        if any(x < 0 or x > 100 for x in v.values()):
            raise ValueError("Trọng số phải trong 0..100")
        if not any(x > 0 for x in v.values()):
            raise ValueError("Phải có ít nhất 1 trọng số > 0")
        return v


class KocScore(CamelModel):
    koc_id: UUID
    score: float | None
    contributions: dict[str, float]
    content_fit: float | None
    fraud_risk: float | None
    flags: list[str]


class ScoreResponse(CamelModel):
    scores: list[KocScore]
