"""Checklist tiêu chí (Pydantic v2, discriminated union theo `type`) + kết quả kiểm."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_CRITERIA = 50
MAX_VALUES = 50
MAX_STR = 300

Str = Annotated[str, Field(min_length=1, max_length=MAX_STR)]
Values = Annotated[list[Str], Field(min_length=1, max_length=MAX_VALUES)]
Source = Literal["caption", "transcript", "ocr"]
Sources = Annotated[list[Source], Field(min_length=1, max_length=3)]
ALL_SOURCES: list[str] = ["caption", "transcript", "ocr"]

Result = Literal["pass", "fail", "uncertain"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")]
    required: bool = True


class HashtagRequired(_Base):
    type: Literal["hashtag_required"]
    values: Values


class MentionRequired(_Base):
    type: Literal["mention_required"]
    values: Values


class DisclosureLabel(_Base):
    type: Literal["disclosure_label"]
    values: Values


class LinkOrCode(_Base):
    type: Literal["link_or_code"]
    codes: Annotated[list[Str], Field(max_length=MAX_VALUES)] = []
    domains: Annotated[list[Str], Field(max_length=MAX_VALUES)] = []

    @model_validator(mode="after")
    def need_one(self):
        if not self.codes and not self.domains:
            raise ValueError("link_or_code cần codes hoặc domains")
        return self


class PostingWindow(_Base):
    type: Literal["posting_window"]
    from_: datetime = Field(alias="from")
    to: datetime

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def ordered(self):
        if self.from_.tzinfo is None or self.to.tzinfo is None:
            raise ValueError("from / to phải có múi giờ (vd +07:00)")
        if self.from_ > self.to:
            raise ValueError("from phải <= to")
        return self


class DurationRange(_Base):
    type: Literal["duration_range"]
    min_sec: Annotated[float, Field(ge=0)] = 0
    max_sec: Annotated[float, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.max_sec is not None and self.max_sec < self.min_sec:
            raise ValueError("max_sec phải >= min_sec")
        return self


class KeywordRequired(_Base):
    type: Literal["keyword_required"]
    any_of: Values
    sources: Sources = Field(default_factory=lambda: list(ALL_SOURCES))


class ForbiddenTerms(_Base):
    type: Literal["forbidden_terms"]
    values: Values
    sources: Sources = Field(default_factory=lambda: list(ALL_SOURCES))


class KeyMessage(_Base):
    type: Literal["key_message"]
    text: Annotated[str, Field(min_length=3, max_length=MAX_STR)]
    sources: Sources = Field(default_factory=lambda: ["transcript", "caption"])


class Visual(_Base):
    """Tiêu chí về hình ảnh, mô tả tự nhiên (vd "sản phẩm xuất hiện rõ ít nhất 3 giây"). Chỉ engine gemini chấm được."""
    type: Literal["visual"]
    text: Annotated[str, Field(min_length=3, max_length=MAX_STR)]


MAX_SCRIPT_POINTS = 30


class ScriptPoint(BaseModel):
    """Một ý trong kịch bản. meaning: đúng ý là được; verbatim: nói gần nguyên văn (cho phép khác trợ từ)."""
    model_config = ConfigDict(extra="forbid")
    id: Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")]
    text: Annotated[str, Field(min_length=1, max_length=MAX_STR)]
    mode: Literal["meaning", "verbatim"] = "meaning"
    required: bool = True


class Script(_Base):
    """KOC nói theo kịch bản của brand. Kết quả tổng hợp bằng code từ từng ý (check.aggregate_script)."""
    type: Literal["script"]
    order_required: bool = False
    min_coverage: Annotated[float, Field(ge=0, le=1)] = 1.0
    points: Annotated[list[ScriptPoint], Field(min_length=1, max_length=MAX_SCRIPT_POINTS)]

    @field_validator("points")
    @classmethod
    def unique_point_ids(cls, v):
        ids = [p.id for p in v]
        if len(ids) != len(set(ids)):
            raise ValueError("id các ý trong script phải duy nhất")
        return v


Criterion = Annotated[
    Union[HashtagRequired, MentionRequired, DisclosureLabel, LinkOrCode, PostingWindow, DurationRange,
          KeywordRequired, ForbiddenTerms, KeyMessage, Visual, Script],
    Field(discriminator="type"),
]

RULE_TYPES = {"hashtag_required", "mention_required", "disclosure_label", "link_or_code", "posting_window",
              "duration_range"}
TEXT_TYPES = {"keyword_required", "forbidden_terms", "key_message"}
MEDIA_TYPES = {"visual", "script"}


class Checklist(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    # Thương hiệu / sản phẩm đang xét, đưa vào prompt Gemini (vd "BrandX – serum vitamin C")
    brand_context: Annotated[str, Field(min_length=1, max_length=MAX_STR)] | None = None
    criteria: Annotated[list[Criterion], Field(min_length=1, max_length=MAX_CRITERIA)]

    @field_validator("criteria")
    @classmethod
    def unique_ids(cls, v):
        ids = [c.id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("id tiêu chí phải duy nhất")
        return v


class Post(BaseModel):
    model_config = ConfigDict(extra="ignore")
    post_id: Annotated[str, Field(min_length=1, max_length=200)]
    platform: Literal["facebook", "instagram", "tiktok", "youtube"]
    url: Annotated[str, Field(max_length=2000)] | None = None
    published_at: datetime | None = None
    caption: Annotated[str, Field(max_length=10_000)] | None = None
    hashtags: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=200)] = []
    mentions: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=200)] = []
    duration_sec: Annotated[float, Field(ge=0, le=86_400)] | None = None


class Evidence(BaseModel):
    source: str
    text: str
    start: float | None = None
    end: float | None = None
    frame_time: float | None = None
    timestamp: str | None = None      # "MM:SS" do Gemini báo
    approx: bool | None = None        # True: mốc thời gian xấp xỉ (Gemini lệch vài giây), chỉ để tua tới


class PointResult(BaseModel):
    """Kết quả một ý của tiêu chí script."""
    id: str
    required: bool = True
    result: Result
    quote: str | None = None
    timestamp: str | None = None
    approx: bool | None = None
    start: float | None = None
    note: str | None = None


class CriterionResult(BaseModel):
    id: str
    type: str
    required: bool
    result: Result
    evidence: list[Evidence] = []
    detail: str | None = None
    # Chỉ tiêu chí script
    coverage: float | None = None
    order_ok: bool | None = None
    points: list[PointResult] | None = None
