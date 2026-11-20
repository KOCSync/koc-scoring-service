"""
koc-content-worker — `python -m worker.content` (cùng image với koc-api, khác command).

Vòng lặp: heartbeat → (định kỳ) trả job treo về queued + xoá transcript cũ → lấy 1 job (SKIP LOCKED)
→ tải video an toàn → ffprobe → ffmpeg audio 16kHz → faster-whisper → kiểm tiêu chí → ghi kết quả.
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
from engine.content.check import Context, evaluate, excerpt, verdict
from engine.content.models import Checklist, Post

log = logging.getLogger("koc_content.worker")

RETRY_DELAYS = [timedelta(minutes=1), timedelta(minutes=5)]
MAINTENANCE_EVERY = 300          # giây: trả job treo về queued
PURGE_EVERY = 3600               # giây: xoá transcript quá hạn


class JobTimeout(Exception):
    pass


def process(job: dict, cfg: ContentSettings, transcriber, embedder, ocr_reader=None,
            media_mod=media) -> tuple[str, dict, str | None]:
    """Chạy 1 job → (verdict, result, transcript đầy đủ). Ném media.InputError / TransientError / JobTimeout."""
    payload = job["payload"]
    post = Post.model_validate(payload["post"])
    checklist = Checklist.model_validate(payload["checklist"])
    video_url = payload.get("video_url")
    deadline = time.monotonic() + cfg.job_timeout_sec
    timings = {"download": 0, "ffmpeg": 0, "asr": 0, "ocr": 0, "check": 0}
    versions = {"asr": getattr(transcriber, "version", "-"), "embed": getattr(embedder, "version", "-"),
                "ocr": getattr(ocr_reader, "version", "disabled") if cfg.ocr_enabled else "disabled"}
    ctx = Context(caption=post.caption, video_expected=video_url is not None, ocr_enabled=cfg.ocr_enabled)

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
            ctx.duration = media_mod.probe_duration(video)
            if ctx.duration > cfg.max_video_sec:
                ctx.media_issue = "video quá dài"
            timings["ffmpeg"] = _ms(t)

            if ctx.media_issue is None:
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
        finally:
            shutil.rmtree(work, ignore_errors=True)

    t = time.monotonic()
    results = evaluate(post, checklist, ctx, embedder=embedder, thresholds=cfg.thresholds, final=True)
    timings["check"] = _ms(t)
    v = verdict(results)
    transcript_text = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in ctx.transcript or []) or None
    result = {"criteria": [r.model_dump() for r in results], "timings_ms": timings, "model_versions": versions,
              "transcript_excerpt": excerpt(ctx.transcript), "duration_sec": ctx.duration,
              "media_issue": ctx.media_issue}
    return v, result, transcript_text


def handle(engine, job: dict, cfg: ContentSettings, transcriber, embedder, ocr_reader=None, media_mod=media) -> str:
    """Xử lý + ghi trạng thái. Trả status cuối của lần chạy (done / failed / queued)."""
    jid = job["job_id"]
    video = job["payload"].get("video_url")
    log.info("job %s bắt đầu (lần %s, video=%s)", jid, job["attempts"], media.url_fingerprint(video) if video else "-")
    try:
        v, result, transcript = process(job, cfg, transcriber, embedder, ocr_reader, media_mod)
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
    log.info("job %s xong: %s (%s)", jid, v, result["timings_ms"])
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
    from engine.content.asr import Transcriber
    from engine.content.embed import E5Embedder

    delay = 30
    while not stop():
        try:
            transcriber = Transcriber(cfg.asr_model, cfg.asr_revision, cfg.model_dir, cfg.threads)
            embedder = E5Embedder(cfg.embed_repo, cfg.embed_revision, cfg.model_dir, cfg.threads)
            ocr_reader = None
            if cfg.ocr_enabled:
                from engine.content.ocr import OcrReader
                ocr_reader = OcrReader()
            return transcriber, embedder, ocr_reader
        except Exception as e:  # noqa: BLE001
            log.error("load model lỗi (%s: %s) — thử lại sau %ss", type(e).__name__, e, delay)
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline and not stop():
                _beat(cfg.heartbeat_file)
                time.sleep(5)
            delay = min(delay * 2, 600)
    raise SystemExit(0)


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
    transcriber, embedder, ocr_reader = _load_models(cfg, lambda: stopping["flag"])
    log.info("worker sẵn sàng (threads=%s, ocr=%s)", cfg.threads, cfg.ocr_enabled)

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
        handle(engine, job, cfg, transcriber, embedder, ocr_reader)
    engine.dispose()


if __name__ == "__main__":
    main()
