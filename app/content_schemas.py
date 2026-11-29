"""Body API duyệt content (snake_case theo spec content-check)."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from engine.content.models import Checklist, CriterionResult, Post


class ContentCheckRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    submission_id: Annotated[str, Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_.:-]+$")]
    campaign_id: Annotated[str, Field(max_length=200)] | None = None
    koc_id: Annotated[str, Field(max_length=200)] | None = None
    post: Post
    video_url: Annotated[str, Field(max_length=4000)] | None = None
    checklist: Checklist

    @field_validator("video_url")
    @classmethod
    def http_only(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        if not v.lower().startswith(("http://", "https://")):
            raise ValueError("video_url phải là http/https")
        return v.strip()


Status = Literal["queued", "processing", "done", "failed"]


class ContentCheckAccepted(BaseModel):
    job_id: str
    status: Status
    rule_precheck: list[CriterionResult] = []


class ContentCheckResult(BaseModel):
    job_id: str
    submission_id: str
    status: Status
    verdict: Literal["pass", "fail", "needs_review"] | None = None
    criteria: list[CriterionResult] = []
    rule_precheck: list[CriterionResult] = []
    transcript_excerpt: str | None = None
    timings_ms: dict[str, int] = {}
    model_versions: dict[str, str] = {}
    # Engine chấm nội dung: gemini | local (None với job chỉ có rule, xong ngay lúc nộp)
    engine: Literal["gemini", "local"] | None = None
    # model, prompt_version, fps, fallback_reason, tokens_in, tokens_out, attempts, blocked
    engine_detail: dict[str, Any] = {}
    summary: str | None = None
    error: str | None = None
    attempts: int = 0
    extra: dict[str, Any] = {}
