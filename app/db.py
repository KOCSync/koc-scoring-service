"""
Schema DB riêng của VPS AI (Postgres). Tạo bảng khi khởi động (create_all, idempotent).
Bảng nào cũng có created_at, created_by, updated_at, updated_by.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.engine import Connection, Engine

SYSTEM = "content-service"

metadata = sa.MetaData()


def _audit() -> list[sa.Column]:
    return [
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("created_by", sa.String(255)),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
        sa.Column("updated_by", sa.String(255)),
    ]


# Số liệu mới nhất của mỗi bài (ghi đè khi snapshot mới hơn) + caption
posts = sa.Table(
    "posts", metadata,
    sa.Column("post_id", sa.Uuid, primary_key=True),
    sa.Column("snapshot_id", sa.Uuid),
    sa.Column("koc_id", sa.Uuid, index=True),
    sa.Column("platform", sa.String(20)),
    sa.Column("published_at", sa.DateTime(timezone=True)),
    sa.Column("checked_at", sa.DateTime(timezone=True)),
    sa.Column("views", sa.BigInteger),
    sa.Column("likes", sa.BigInteger),
    sa.Column("comments", sa.BigInteger),
    sa.Column("shares", sa.BigInteger),
    sa.Column("title", sa.String(500)),
    sa.Column("description", sa.String(5000)),
    sa.Column("hashtags", sa.String(2000)),
    # Job NLP so caption_hash với niche_hash để biết bài nào cần gán ngách lại
    sa.Column("caption_hash", sa.String(64)),
    sa.Column("niche_hash", sa.String(64)),
    *_audit(),
)

# Tổng đơn theo mã giảm giá (mọi chiến dịch) của KOC
koc_orders = sa.Table(
    "koc_orders", metadata,
    sa.Column("koc_id", sa.Uuid, primary_key=True),
    sa.Column("orders", sa.BigInteger),
    sa.Column("revenue", sa.Numeric(19, 2)),
    *_audit(),
)

# Tỷ lệ ngách của từng bài và hồ sơ ngách KOC (job NLP ghi)
post_niche = sa.Table(
    "post_niche", metadata,
    sa.Column("post_id", sa.Uuid, primary_key=True),
    sa.Column("niche", sa.String(50), primary_key=True),
    sa.Column("koc_id", sa.Uuid, index=True),
    sa.Column("ratio", sa.Float),
    *_audit(),
)

koc_niche_profile = sa.Table(
    "koc_niche_profile", metadata,
    sa.Column("koc_id", sa.Uuid, primary_key=True),
    sa.Column("niche", sa.String(50), primary_key=True),
    sa.Column("ratio", sa.Float),
    *_audit(),
)


def create_engine(url: str) -> Engine:
    return sa.create_engine(url, pool_pre_ping=True, future=True)


def init_schema(engine: Engine) -> None:
    metadata.create_all(engine)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def caption_hash(title: str | None, description: str | None, hashtags: str | None) -> str | None:
    if not (title or description or hashtags):
        return None
    raw = "\x1f".join(x or "" for x in (title, description, hashtags))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _insert(conn: Connection, table: sa.Table):
    if conn.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif conn.dialect.name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:  # pragma: no cover
        raise RuntimeError(f"Dialect không hỗ trợ: {conn.dialect.name}")
    return insert(table)


def upsert_posts(conn: Connection, rows: list[dict]) -> None:
    """Ghi đè chỉ khi snapshot mới hơn hoặc bằng (gửi trùng / gửi lại lô cũ không làm lùi số liệu)."""
    if not rows:
        return
    stmt = _insert(conn, posts).values(rows)
    keep = {"post_id", "created_at", "created_by", "niche_hash"}
    update = {c.name: stmt.excluded[c.name] for c in posts.columns if c.name not in keep}
    stmt = stmt.on_conflict_do_update(
        index_elements=[posts.c.post_id], set_=update,
        where=sa.or_(posts.c.checked_at.is_(None), stmt.excluded.checked_at >= posts.c.checked_at))
    conn.execute(stmt)


def upsert_orders(conn: Connection, rows: list[dict]) -> None:
    if not rows:
        return
    stmt = _insert(conn, koc_orders).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[koc_orders.c.koc_id],
        set_={"orders": stmt.excluded.orders, "revenue": stmt.excluded.revenue,
              "updated_at": stmt.excluded.updated_at, "updated_by": stmt.excluded.updated_by})
    conn.execute(stmt)


def data_version(conn: Connection) -> tuple:
    """Đổi khi có dữ liệu mới → engine tính lại bảng KOC + Isolation Forest."""
    q = sa.select(sa.func.count(), sa.func.max(posts.c.updated_at))
    p = conn.execute(q.select_from(posts)).one()
    o = conn.execute(sa.select(sa.func.count(), sa.func.max(koc_orders.c.updated_at)).select_from(koc_orders)).one()
    n = conn.execute(sa.select(sa.func.count(), sa.func.max(koc_niche_profile.c.updated_at))
                     .select_from(koc_niche_profile)).one()
    return tuple(p) + tuple(o) + tuple(n)
