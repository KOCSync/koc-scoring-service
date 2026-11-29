"""Cấu hình duyệt content (CONTENT_*). Mọi biến đều có default; sai giá trị thì dừng lúc khởi động."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from engine.content.check import Thresholds

# Pin revision model (commit Hugging Face) — đổi qua env khi muốn nâng cấp
DEFAULT_ASR_REVISION = "536b0662742c02347bc0e980a01041f333bce120"      # Systran/faster-whisper-small
DEFAULT_EMBED_REPO = "Xenova/multilingual-e5-small"
DEFAULT_EMBED_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
# ASR cho phép: small (mặc định) và large-v3-turbo (VPS dư RAM). Model khác medium/large vẫn chặn.
ASR_MODELS_ALLOWED_LARGE = ("large-v3-turbo",)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
ENGINES = ("gemini", "local")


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
    asr_language: str | None = "vi"          # None = Whisper tự nhận
    # Engine chấm nội dung. gemini cần GEMINI_API_KEY, không có thì chạy local.
    content_engine: str = "gemini"
    gemini_api_key: str | None = field(default=None, repr=False)   # không bao giờ in ra log
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_fps: float = 1.0
    gemini_fps_long: float = 0.5             # video > 120s
    gemini_timeout_sec: int = 180
    gemini_file_timeout_sec: int = 120
    gemini_max_rpm: int = 10
    gemini_max_daily_jobs: int = 200         # 0 = không giới hạn
    gemini_max_video_sec: int = 600          # Gemini không tốn RAM VPS nên cho dài hơn local
    preload_local: bool = False

    @property
    def gemini_enabled(self) -> bool:
        return self.content_engine == "gemini" and bool(self.gemini_api_key)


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
        local_strict=_bool("CONTENT_LOCAL_STRICT", False),
        script_local_pass=_bool("CONTENT_SCRIPT_LOCAL_PASS", False),
    )
    if th.fuzzy_review > th.fuzzy_pass or th.sim_review > th.sim_pass:
        raise RuntimeError("Ngưỡng *_REVIEW phải <= *_PASS")
    hf_home = os.environ.get("HF_HOME", "/models/hf")
    asr_model = os.environ.get("CONTENT_ASR_MODEL", "small").strip() or "small"
    asr_name = asr_model.split("/")[-1].removeprefix("faster-whisper-")
    if asr_name.startswith(("medium", "large")) and not asr_name.startswith(ASR_MODELS_ALLOWED_LARGE):
        raise RuntimeError("CONTENT_ASR_MODEL: chỉ cho small hoặc large-v3-turbo (không dùng medium/large khác)")
    asr_revision = os.environ.get("CONTENT_ASR_REVISION", "").strip()
    if not asr_revision:
        if asr_model != "small":
            raise RuntimeError("CONTENT_ASR_REVISION bắt buộc khi CONTENT_ASR_MODEL khác small (pin commit HF)")
        asr_revision = DEFAULT_ASR_REVISION
    asr_language = os.environ.get("CONTENT_ASR_LANGUAGE", "vi").strip().lower() or "vi"
    if not (asr_language == "auto" or (2 <= len(asr_language) <= 3 and asr_language.isalpha())):
        raise RuntimeError("CONTENT_ASR_LANGUAGE phải là mã ngôn ngữ (vi, en, ...) hoặc auto")
    content_engine = os.environ.get("CONTENT_ENGINE", "gemini").strip().lower() or "gemini"
    if content_engine not in ENGINES:
        raise RuntimeError("CONTENT_ENGINE phải là gemini hoặc local")
    gemini_model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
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
        asr_revision=asr_revision,
        asr_language=None if asr_language == "auto" else asr_language,
        content_engine=content_engine,
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip() or None,
        gemini_model=gemini_model,
        gemini_fps=_num("GEMINI_FPS", 1.0, 0.1, 2.0),
        gemini_fps_long=_num("GEMINI_FPS_LONG", 0.5, 0.1, 2.0),
        gemini_timeout_sec=int(_num("GEMINI_TIMEOUT_SEC", 180, 10, 1800)),
        gemini_file_timeout_sec=int(_num("GEMINI_FILE_TIMEOUT_SEC", 120, 10, 1800)),
        gemini_max_rpm=int(_num("GEMINI_MAX_RPM", 10, 1, 4000)),
        gemini_max_daily_jobs=int(_num("GEMINI_MAX_DAILY_JOBS", 200, 0, 1_000_000)),
        gemini_max_video_sec=int(_num("GEMINI_MAX_VIDEO_SEC", 600, 10, 3600)),
        preload_local=_bool("CONTENT_PRELOAD_LOCAL", False),
        embed_repo=os.environ.get("CONTENT_EMBED_REPO", DEFAULT_EMBED_REPO).strip(),
        embed_revision=os.environ.get("CONTENT_EMBED_REVISION", DEFAULT_EMBED_REVISION).strip(),
        model_dir=hf_home,
        threads=int(_num("OMP_NUM_THREADS", 3, 1, 64)),
        work_dir=os.environ.get("CONTENT_WORK_DIR", "/tmp"),
        heartbeat_file=os.environ.get("CONTENT_HEARTBEAT_FILE", "/tmp/content-worker.heartbeat"),
    )
