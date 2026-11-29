"""
Hàng đợi duyệt content trên Postgres (bảng content_jobs, tạo bằng create_all như các bảng khác).

Lấy job: UPDATE ... WHERE job_id = (SELECT ... FOR UPDATE SKIP LOCKED LIMIT 1) RETURNING — nhiều worker
không lấy trùng. SQLite (test) không có SKIP LOCKED → cập nhật có điều kiện status='queued' (optimistic).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from app.db import _audit, metadata, now_utc

CREATED_BY_API = "campaign-service"
CREATED_BY_WORKER = "koc-content-worker"

JSON = sa.JSON().with_variant(JSONB(), "postgresql")

content_jobs = sa.Table(
    "content_jobs", metadata,
    sa.Column("job_id", sa.Uuid, primary_key=True),
    sa.Column("submission_id", sa.String(200), nullable=False, unique=True),
    sa.Column("campaign_id", sa.String(200)),
    sa.Column("koc_id", sa.String(200)),
    sa.Column("post_id", sa.String(200)),
    sa.Column("platform", sa.String(20)),
    sa.Column("payload", JSON, nullable=False),        # post + checklist + video_url (không có transcript)
    sa.Column("status", sa.String(20), nullable=False),  # queued | processing | done | failed
    sa.Column("attempts", sa.Integer, nullable=False, server_default="0"),
    sa.Column("available_at", sa.DateTime(timezone=True)),   # backoff khi retry
    sa.Column("locked_at", sa.DateTime(timezone=True)),
    sa.Column("verdict", sa.String(20)),
    sa.Column("result", JSON),
    sa.Column("transcript", sa.Text),                  # để duyệt tay; xoá sau CONTENT_TRANSCRIPT_DAYS ngày
    sa.Column("error", sa.String(1000)),
    *_audit(),
    sa.Index("ix_content_jobs_status_created", "status", "created_at"),
)


def insert_job(conn: Connection, submission_id: str, campaign_id: str | None, koc_id: str | None,
               post_id: str, platform: str, payload: dict, status: str, verdict: str | None = None,
               result: dict | None = None) -> tuple[dict, bool]:
    """Idempotent theo submission_id: đã có → trả job cũ (created=False)."""
    existing = get_by_submission(conn, submission_id)
    if existing:
        return existing, False
    now = now_utc()
    row = {"job_id": uuid.uuid4(), "submission_id": submission_id, "campaign_id": campaign_id, "koc_id": koc_id,
           "post_id": post_id, "platform": platform, "payload": payload, "status": status, "attempts": 0,
           "available_at": now, "verdict": verdict, "result": result,
           "created_at": now, "created_by": CREATED_BY_API, "updated_at": now, "updated_by": CREATED_BY_API}
    try:
        with conn.begin_nested():
            conn.execute(content_jobs.insert().values(row))
    except IntegrityError:  # 2 request cùng submission_id chạy song song
        return get_by_submission(conn, submission_id), False
    return get(conn, row["job_id"]), True


def get(conn: Connection, job_id) -> dict | None:
    r = conn.execute(sa.select(content_jobs).where(content_jobs.c.job_id == job_id)).mappings().first()
    return dict(r) if r else None


def get_by_submission(conn: Connection, submission_id: str) -> dict | None:
    r = conn.execute(sa.select(content_jobs).where(content_jobs.c.submission_id == submission_id)).mappings().first()
    return dict(r) if r else None


def claim(conn: Connection) -> dict | None:
    now = now_utc()
    c = content_jobs.c
    if conn.dialect.name == "postgresql":
        sub = (sa.select(c.job_id).where(c.status == "queued", c.available_at <= now)
               .order_by(c.created_at).limit(1).with_for_update(skip_locked=True).scalar_subquery())
        stmt = (content_jobs.update().where(c.job_id == sub)
                .values(status="processing", locked_at=now, attempts=c.attempts + 1, updated_at=now,
                        updated_by=CREATED_BY_WORKER)
                .returning(*content_jobs.c))
        r = conn.execute(stmt).mappings().first()
        return dict(r) if r else None
    candidate = conn.execute(sa.select(c.job_id).where(c.status == "queued", c.available_at <= now)
                             .order_by(c.created_at).limit(1)).scalar()
    if candidate is None:
        return None
    n = conn.execute(content_jobs.update().where(c.job_id == candidate, c.status == "queued")
                     .values(status="processing", locked_at=now, attempts=c.attempts + 1, updated_at=now,
                             updated_by=CREATED_BY_WORKER)).rowcount
    return get(conn, candidate) if n == 1 else None


def complete(conn: Connection, job_id, verdict: str, result: dict, transcript: str | None) -> None:
    now = now_utc()
    conn.execute(content_jobs.update().where(content_jobs.c.job_id == job_id).values(
        status="done", verdict=verdict, result=result, transcript=transcript, error=None, locked_at=None,
        updated_at=now, updated_by=CREATED_BY_WORKER))


def fail(conn: Connection, job_id, error: str, result: dict | None = None) -> None:
    now = now_utc()
    conn.execute(content_jobs.update().where(content_jobs.c.job_id == job_id).values(
        status="failed", error=error[:1000], result=result, locked_at=None, updated_at=now,
        updated_by=CREATED_BY_WORKER))


def retry_later(conn: Connection, job_id, error: str, delay: timedelta) -> None:
    now = now_utc()
    conn.execute(content_jobs.update().where(content_jobs.c.job_id == job_id).values(
        status="queued", error=error[:1000], locked_at=None, available_at=now + delay, updated_at=now,
        updated_by=CREATED_BY_WORKER))


def requeue_stale(conn: Connection, older_than: timedelta) -> int:
    """Job processing quá lâu (worker chết giữa chừng) → queued lại."""
    now = now_utc()
    c = content_jobs.c
    return conn.execute(content_jobs.update()
                        .where(c.status == "processing", c.locked_at < now - older_than)
                        .values(status="queued", locked_at=None, available_at=now, updated_at=now,
                                updated_by=CREATED_BY_WORKER)).rowcount


def count_engine_done_since(conn: Connection, engine_name: str, since: datetime) -> int:
    """Số job done chấm bằng engine_name (result.engine) từ mốc since. Không có finished_at → dùng updated_at."""
    c = content_jobs.c
    # as_string(): Postgres result->>'engine', SQLite json_extract — cùng 1 câu cho cả test lẫn production
    return conn.execute(sa.select(sa.func.count()).select_from(content_jobs).where(
        c.status == "done", c.updated_at >= since, c.result["engine"].as_string() == engine_name)).scalar() or 0


def start_of_day(tz, now: datetime | None = None) -> datetime:
    """0h hôm nay theo múi giờ tz (vd Asia/Ho_Chi_Minh), trả về UTC."""
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def purge_transcripts(conn: Connection, older_than_days: int) -> int:
    c = content_jobs.c
    cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
    return conn.execute(content_jobs.update().where(c.transcript.is_not(None), c.created_at < cutoff)
                        .values(transcript=None)).rowcount
