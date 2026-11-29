"""
koc-content-worker — `python -m worker.content` (cùng image với koc-api, khác command).

Vòng lặp: heartbeat → (định kỳ) trả job treo về queued + xoá transcript cũ → lấy 1 job (SKIP LOCKED)
→ tải video an toàn → ffprobe → chấm nội dung → kiểm tiêu chí → ghi kết quả.

Chấm nội dung (tiêu chí cần xem / nghe video):
- CONTENT_ENGINE=gemini + có GEMINI_API_KEY → Gemini xem + nghe video, 1 request / video (engine.content.gemini).
- Không có key, CONTENT_ENGINE=local, hoặc Gemini lỗi / hết quota / chạm trần ngày → engine local
  (ffmpeg audio 16kHz → faster-whisper → so khớp + e5). Model local load lười lần đầu cần (CONTENT_PRELOAD_LOCAL).
Tiêu chí rule (hashtag, mention, khung ngày, độ dài, link/mã trên caption) luôn chạy bằng code.
Luôn xoá thư mục tạm của job. Không lưu video / audio / frame.
"""
from __future__ import annotations

import logging
import shutil
import signal
import time
from datetime import timedelta
from pathlib import Path

from app import content_db  # noqa: F401  (đăng ký bảng)
from app import db
from app.config import load_settings
from app.content_config import ContentSettings, load_content_settings
from engine.content import media
from engine.content.check import Context, evaluate, excerpt, needs_media, verdict
from engine.content.gemini import VN, GeminiChecker, GeminiFallback, GeminiRun
from engine.content.models import Checklist, Post

log = logging.getLogger("koc_content.worker")

RETRY_DELAYS = [timedelta(minutes=1), timedelta(minutes=5)]
MAINTENANCE_EVERY = 300          # giây: trả job treo về queued
PURGE_EVERY = 3600               # giây: xoá transcript quá hạn


class JobTimeout(Exception):
    pass


def process(job: dict, cfg: ContentSettings, transcriber, embedder, ocr_reader=None,
            media_mod=media, gemini: GeminiChecker | None = None) -> tuple[str, dict, str | None]:
    """Chạy 1 job → (verdict, result, transcript đầy đủ). Ném media.InputError / TransientError / JobTimeout."""
    payload = job["payload"]
    post = Post.model_validate(payload["post"])
    checklist = Checklist.model_validate(payload["checklist"])
    video_url = payload.get("video_url")
    deadline = time.monotonic() + cfg.job_timeout_sec
    timings = {"download": 0, "ffmpeg": 0, "asr": 0, "ocr": 0, "check": 0}
    ctx = Context(caption=post.caption, video_expected=video_url is not None, ocr_enabled=cfg.ocr_enabled)
    wants_media = any(needs_media(c) for c in checklist.criteria)
    run: GeminiRun | None = None
    fallback_reason: str | None = None
    if cfg.content_engine == "gemini" and gemini is None:
        fallback_reason = "no_api_key"

    if video_url:
        work = Path(cfg.work_dir) / f"job-{job['job_id']}"
        work.mkdir(parents=True, exist_ok=True)
        try:
            t = time.monotonic()
            video = work / "video"
            media_mod.download(video_url, video, cfg.max_video_mb * 1024 * 1024, cfg.download_timeout_sec)
            timings["download"] = _ms(t)
            _check_deadline(deadline)

            t = time.monotonic()
            info = media_mod.probe(video)          # ảnh hay video + độ dài + mime theo nội dung thật
            ctx.duration, ctx.media_kind = info.duration, info.kind
            timings["ffmpeg"] = _ms(t)

            if gemini is not None and wants_media:
                if info.kind == "video" and ctx.duration > cfg.gemini_max_video_sec:
                    fallback_reason = "video_too_long"
                else:
                    fallback_reason = gemini.unavailable_reason()
                    if fallback_reason is None:
                        try:
                            run = gemini.check(video, ctx.duration, post, checklist, deadline, mime_type=info.mime,
                                               media_kind=info.kind)
                            timings.update(run.timings_ms)
                        except GeminiFallback as e:
                            fallback_reason = e.reason
                        except Exception as e:  # noqa: BLE001 - lỗi lạ của SDK / code Gemini: không làm hỏng job
                            # Chỉ tên lớp vào kết quả; traceback vào log (SDK không đưa key vào message lỗi)
                            log.exception("job %s: Gemini lỗi không mong đợi, chạy local", job["job_id"])
                            fallback_reason = f"internal:{type(e).__name__}"
                if run is None:
                    log.info("job %s chạy engine local (%s)", job["job_id"], fallback_reason)
                _check_deadline(deadline)

            if run is None:
                if info.kind == "image":
                    # Engine local không đọc được ảnh (không lời nói, OCR tắt) → tiêu chí nội dung uncertain
                    ctx.media_issue = "ảnh — engine local không đọc được nội dung ảnh"
                else:
                    _local_media(ctx, video, work, cfg, transcriber, ocr_reader, media_mod, deadline, timings)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    t = time.monotonic()
    results = evaluate(post, checklist, ctx, embedder=embedder, thresholds=cfg.thresholds, final=True,
                       gemini=run.outcome if run else None)
    timings["check"] = _ms(t)
    v = verdict(results)
    transcript_text = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in ctx.transcript or []) or None
    if run is not None:
        engine_name = "gemini"
        versions = {"gemini": cfg.gemini_model, "prompt": run.prompt_version}
        detail = {"model": cfg.gemini_model, "prompt_version": run.prompt_version, "fps": run.fps,
                  "fallback_reason": None, "tokens_in": run.tokens_in, "tokens_out": run.tokens_out,
                  "attempts": run.attempts, "blocked": run.outcome.blocked}
        transcript_short = run.transcript_excerpt or None
    else:
        engine_name = "local"
        versions = {"asr": getattr(transcriber, "version", "-"), "embed": getattr(embedder, "version", "-"),
                    "ocr": getattr(ocr_reader, "version", "disabled") if cfg.ocr_enabled else "disabled"}
        detail = {"fallback_reason": fallback_reason if (video_url and wants_media) else None}
        transcript_short = excerpt(ctx.transcript)
    result = {"criteria": [r.model_dump() for r in results], "timings_ms": timings, "model_versions": versions,
              "transcript_excerpt": transcript_short, "duration_sec": ctx.duration,
              "media_issue": ctx.media_issue, "media_kind": ctx.media_kind, "engine": engine_name,
              "engine_detail": detail,
              "summary": (run.summary or None) if run else None}
    return v, result, transcript_text


def _local_media(ctx: Context, video: Path, work: Path, cfg: ContentSettings, transcriber, ocr_reader, media_mod,
                 deadline: float, timings: dict) -> None:
    """Engine local (giai đoạn 1): ffmpeg audio → Whisper (+ OCR nếu bật)."""
    if ctx.duration > cfg.max_video_sec:
        ctx.media_issue = "video quá dài"
        return
    t = time.monotonic()
    if media_mod.has_audio(video):
        audio = work / "audio.wav"
        media_mod.extract_audio(video, audio)
        timings["ffmpeg"] += _ms(t)
        t = time.monotonic()
        try:
            ctx.transcript = transcriber.transcribe(audio, deadline)
        except TimeoutError as e:
            raise JobTimeout("timeout") from e
        timings["asr"] = _ms(t)
    else:
        ctx.transcript = []  # video không có tiếng: đã kiểm, không có lời nói
        timings["ffmpeg"] += _ms(t)
    _check_deadline(deadline)
    if cfg.ocr_enabled and ocr_reader is not None:
        t = time.monotonic()
        frames = media_mod.extract_keyframes(video, work / "frames")
        ctx.ocr = ocr_reader.read(frames)
        timings["ocr"] = _ms(t)


def handle(engine, job: dict, cfg: ContentSettings, transcriber, embedder, ocr_reader=None, media_mod=media,
           gemini: GeminiChecker | None = None) -> str:
    """Xử lý + ghi trạng thái. Trả status cuối của lần chạy (done / failed / queued)."""
    jid = job["job_id"]
    video = job["payload"].get("video_url")
    log.info("job %s bắt đầu (lần %s, video=%s)", jid, job["attempts"], media.url_fingerprint(video) if video else "-")
    try:
        v, result, transcript = process(job, cfg, transcriber, embedder, ocr_reader, media_mod, gemini)
    except media.InputError as e:
        with engine.begin() as conn:
            content_db.fail(conn, jid, f"input: {e}")
        log.warning("job %s failed (input): %s", jid, e)
        return "failed"
    except JobTimeout:
        with engine.begin() as conn:
            content_db.fail(conn, jid, "timeout")
        log.warning("job %s failed: timeout", jid)
        return "failed"
    except (media.TransientError, OSError) as e:
        attempt = job["attempts"]
        with engine.begin() as conn:
            if attempt <= len(RETRY_DELAYS) and attempt < cfg.max_attempts:
                content_db.retry_later(conn, jid, f"retry: {e}", RETRY_DELAYS[attempt - 1])
                log.warning("job %s lỗi tạm thời, thử lại sau %s: %s", jid, RETRY_DELAYS[attempt - 1], e)
                return "queued"
            content_db.fail(conn, jid, f"transient: {e}")
        log.warning("job %s failed sau %s lần: %s", jid, attempt, e)
        return "failed"
    except Exception as e:  # noqa: BLE001 - lỗi lạ: không để worker chết
        with engine.begin() as conn:
            content_db.fail(conn, jid, f"internal: {type(e).__name__}")
        log.exception("job %s lỗi không mong đợi", jid)
        return "failed"
    with engine.begin() as conn:
        content_db.complete(conn, jid, v, result, transcript)
    if gemini is not None and result.get("engine") == "gemini":
        gemini.record_done()
    log.info("job %s xong: %s (engine=%s, %s)", jid, v, result.get("engine"), result["timings_ms"])
    return "done"


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise JobTimeout("timeout")


def _ms(t: float) -> int:
    return int((time.monotonic() - t) * 1000)


def _beat(path: str) -> None:
    try:
        Path(path).write_text(str(int(time.time())))
    except OSError:
        pass


def _load_models(cfg: ContentSettings, stop) -> tuple:
    """Tải + load model 1 lần; lỗi (mạng / HF) thì thử lại với backoff, không crash loop."""
    delay = 30
    while not stop():
        try:
            return _build_models(cfg)
        except Exception as e:  # noqa: BLE001
            log.error("load model lỗi (%s: %s) — thử lại sau %ss", type(e).__name__, e, delay)
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline and not stop():
                _beat(cfg.heartbeat_file)
                time.sleep(5)
            delay = min(delay * 2, 600)
    raise SystemExit(0)


def _build_models(cfg: ContentSettings) -> tuple:
    from engine.content.asr import Transcriber
    from engine.content.embed import E5Embedder

    transcriber = Transcriber(cfg.asr_model, cfg.asr_revision, cfg.model_dir, cfg.threads, cfg.asr_language)
    embedder = E5Embedder(cfg.embed_repo, cfg.embed_revision, cfg.model_dir, cfg.threads)
    ocr_reader = None
    if cfg.ocr_enabled:
        from engine.content.ocr import OcrReader
        ocr_reader = OcrReader()
    return transcriber, embedder, ocr_reader


class LocalModels:
    """Model engine local, load lười lần đầu cần (fallback) rồi giữ trong RAM. Lỗi load → job thử lại sau."""

    def __init__(self, loader):
        self._loader = loader
        self._models: tuple | None = None

    def get(self) -> tuple:
        if self._models is None:
            try:
                self._models = self._loader()
            except Exception as e:  # noqa: BLE001
                log.error("load model local lỗi (%s) — job thử lại sau", type(e).__name__)
                raise media.TransientError("load model local lỗi") from e
            log.info("đã load model local (fallback)")
        return self._models

    @property
    def loaded(self) -> bool:
        return self._models is not None


class LazyTranscriber:
    def __init__(self, models: LocalModels):
        self._m = models

    @property
    def version(self) -> str:
        return self._m.get()[0].version if self._m.loaded else "not-loaded"

    def transcribe(self, audio, deadline):
        return self._m.get()[0].transcribe(audio, deadline)


class LazyEmbedder:
    def __init__(self, models: LocalModels):
        self._m = models

    @property
    def version(self) -> str:
        return self._m.get()[1].version if self._m.loaded else "not-loaded"

    def embed_query(self, text):
        return self._m.get()[1].embed_query(text)

    def embed_passages(self, texts):
        return self._m.get()[1].embed_passages(texts)


def build_gemini(cfg: ContentSettings, engine) -> GeminiChecker | None:
    """Tạo client Gemini 1 lần lúc worker start. Không có key / CONTENT_ENGINE=local → None."""
    if not cfg.gemini_enabled:
        return None
    from engine.content.gemini import SdkTransport

    def count_done_today() -> int:
        with engine.begin() as conn:
            return content_db.count_engine_done_since(conn, "gemini", content_db.start_of_day(VN))

    transport = SdkTransport(cfg.gemini_api_key, cfg.gemini_model, cfg.gemini_timeout_sec)
    return GeminiChecker(transport, cfg.gemini_model, fps=cfg.gemini_fps, fps_long=cfg.gemini_fps_long,
                         file_timeout_sec=cfg.gemini_file_timeout_sec, max_rpm=cfg.gemini_max_rpm,
                         max_daily_jobs=cfg.gemini_max_daily_jobs, count_done_today=count_done_today)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = load_settings()
    cfg = load_content_settings()
    engine = db.create_engine(settings.database_url)
    db.init_schema(engine)

    stopping = {"flag": False}

    def _stop(*_):
        stopping["flag"] = True
        log.info("nhận tín hiệu dừng — dừng sau job hiện tại")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    _beat(cfg.heartbeat_file)
    gemini = build_gemini(cfg, engine)
    if gemini is None or cfg.preload_local:
        transcriber, embedder, ocr_reader = _load_models(cfg, lambda: stopping["flag"])
    else:
        models = LocalModels(lambda: _build_models(cfg))
        transcriber, embedder = LazyTranscriber(models), LazyEmbedder(models)
        ocr_reader = None   # OCR chỉ dùng ở engine local; bật OCR thì đặt CONTENT_PRELOAD_LOCAL=true
    log.info("worker sẵn sàng (engine=%s, model=%s, threads=%s, ocr=%s)",
             "gemini" if gemini else "local", cfg.gemini_model if gemini else cfg.asr_model, cfg.threads,
             cfg.ocr_enabled)

    last_maint = last_purge = 0.0
    while not stopping["flag"]:
        _beat(cfg.heartbeat_file)
        now = time.monotonic()
        if now - last_maint > MAINTENANCE_EVERY:
            with engine.begin() as conn:
                n = content_db.requeue_stale(conn, timedelta(seconds=cfg.stale_after_sec))
            if n:
                log.warning("trả %s job treo về queued", n)
            last_maint = now
        if now - last_purge > PURGE_EVERY:
            with engine.begin() as conn:
                content_db.purge_transcripts(conn, cfg.transcript_days)
            last_purge = now
        with engine.begin() as conn:
            job = content_db.claim(conn)
        if job is None:
            time.sleep(cfg.poll_sec)
            continue
        handle(engine, job, cfg, transcriber, embedder, ocr_reader, gemini=gemini)
    engine.dispose()


if __name__ == "__main__":
    main()
