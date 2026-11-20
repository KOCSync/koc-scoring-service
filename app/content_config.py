"""Cấu hình duyệt content (CONTENT_*). Mọi biến đều có default; sai giá trị thì dừng lúc khởi động."""
from __future__ import annotations

import os
from dataclasses import dataclass

from engine.content.check import Thresholds

# Pin revision model (commit Hugging Face) — đổi qua env khi muốn nâng cấp
DEFAULT_ASR_REVISION = "536b0662742c02347bc0e980a01041f333bce120"      # Systran/faster-whisper-small
DEFAULT_EMBED_REPO = "Xenova/multilingual-e5-small"
DEFAULT_EMBED_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"


@dataclass(frozen=True)
class ContentSettings:
    thresholds: Thresholds
    max_video_sec: int
    max_video_mb: int
    download_timeout_sec: int
    job_timeout_sec: int
    stale_after_sec: int
    max_attempts: int
    poll_sec: float
    transcript_days: int
    ocr_enabled: bool
    asr_model: str
    asr_revision: str
    embed_repo: str
    embed_revision: str
    model_dir: str
    threads: int
    work_dir: str
    heartbeat_file: str


def _num(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    value = float(raw) if raw else default
    if not lo <= value <= hi:
        raise RuntimeError(f"{name} phải trong [{lo}, {hi}], đang là {value}")
    return value


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw not in ("true", "false", "1", "0"):
        raise RuntimeError(f"{name} phải là true/false")
    return raw in ("true", "1")


def load_content_settings() -> ContentSettings:
    th = Thresholds(
        fuzzy_pass=_num("CONTENT_FUZZY_PASS", 90, 50, 100),
        fuzzy_review=_num("CONTENT_FUZZY_REVIEW", 75, 0, 100),
        sim_pass=_num("CONTENT_SIM_PASS", 0.85, 0, 1),
        sim_review=_num("CONTENT_SIM_REVIEW", 0.78, 0, 1),
    )
    if th.fuzzy_review > th.fuzzy_pass or th.sim_review > th.sim_pass:
        raise RuntimeError("Ngưỡng *_REVIEW phải <= *_PASS")
    hf_home = os.environ.get("HF_HOME", "/models/hf")
    asr_model = os.environ.get("CONTENT_ASR_MODEL", "small").strip() or "small"
    if asr_model.split("/")[-1].removeprefix("faster-whisper-").startswith(("medium", "large")):
        raise RuntimeError("CONTENT_ASR_MODEL: không dùng medium/large trên CPU này (tối đa small)")
    return ContentSettings(
        thresholds=th,
        max_video_sec=int(_num("CONTENT_MAX_VIDEO_SEC", 300, 10, 3600)),
        max_video_mb=int(_num("CONTENT_MAX_VIDEO_MB", 200, 1, 2000)),
        download_timeout_sec=int(_num("CONTENT_DOWNLOAD_TIMEOUT_SEC", 120, 5, 900)),
        job_timeout_sec=int(_num("CONTENT_JOB_TIMEOUT_SEC", 900, 60, 7200)),
        stale_after_sec=int(_num("CONTENT_STALE_AFTER_SEC", 1200, 120, 86_400)),
        max_attempts=int(_num("CONTENT_MAX_ATTEMPTS", 3, 1, 10)),
        poll_sec=_num("CONTENT_POLL_SEC", 5, 0.2, 60),
        transcript_days=int(_num("CONTENT_TRANSCRIPT_DAYS", 90, 1, 3650)),
        ocr_enabled=_bool("CONTENT_OCR_ENABLED", False),
        asr_model=asr_model,
        asr_revision=os.environ.get("CONTENT_ASR_REVISION", DEFAULT_ASR_REVISION).strip(),
        embed_repo=os.environ.get("CONTENT_EMBED_REPO", DEFAULT_EMBED_REPO).strip(),
        embed_revision=os.environ.get("CONTENT_EMBED_REVISION", DEFAULT_EMBED_REVISION).strip(),
        model_dir=hf_home,
        threads=int(_num("OMP_NUM_THREADS", 3, 1, 64)),
        work_dir=os.environ.get("CONTENT_WORK_DIR", "/tmp"),
        heartbeat_file=os.environ.get("CONTENT_HEARTBEAT_FILE", "/tmp/content-worker.heartbeat"),
    )
