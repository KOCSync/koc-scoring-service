"""Ghép DB + engine: lưu dữ liệu ingest, tính điểm cho /score (cache theo phiên bản dữ liệu)."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Engine

from app import db
from app.schemas import IngestOrdersRequest, IngestPostsRequest, KocScore, ScoreRequest
from engine import fraud as fraud_mod
from engine import niche as niche_mod
from engine.scoring import EngineConfig, build_population, score_kocs


@dataclass
class _Snapshot:
    version: tuple
    population: pd.DataFrame
    fraud: pd.DataFrame
    niche_profile: pd.DataFrame


class ScoringService:

    def __init__(self, engine: Engine, cfg: EngineConfig, contamination: float):
        self.engine = engine
        self.cfg = cfg
        self.contamination = contamination
        self._lock = threading.Lock()
        self._snapshot: _Snapshot | None = None

    # ---------------------------------------------------------------- ingest

    def ingest_posts(self, req: IngestPostsRequest) -> int:
        now = db.now_utc()
        latest: dict = {}
        for p in req.posts:  # trùng post_id trong cùng lô -> giữ snapshot mới nhất
            cur = latest.get(p.post_id)
            if cur is None or p.checked_at >= cur.checked_at:
                latest[p.post_id] = p
        rows = []
        for p in latest.values():
            hashtags = " ".join(h.strip().replace(" ", "") for h in (p.hashtags or []) if h and h.strip()) or None
            if hashtags and len(hashtags) > 2000:
                hashtags = hashtags[:2000]
            rows.append({
                "post_id": p.post_id, "snapshot_id": p.snapshot_id, "koc_id": p.koc_id,
                "platform": p.platform, "published_at": p.published_at, "checked_at": p.checked_at,
                "views": p.views, "likes": p.likes, "comments": p.comments, "shares": p.shares,
                "title": p.title, "description": p.description, "hashtags": hashtags,
                "caption_hash": db.caption_hash(p.title, p.description, hashtags),
                "created_at": now, "created_by": db.SYSTEM, "updated_at": now, "updated_by": db.SYSTEM,
            })
        with self.engine.begin() as conn:
            db.upsert_posts(conn, rows)
        return len(req.posts)

    def ingest_orders(self, req: IngestOrdersRequest) -> int:
        now = db.now_utc()
        rows = {k.koc_id: {"koc_id": k.koc_id, "orders": k.orders, "revenue": k.revenue,
                           "created_at": now, "created_by": db.SYSTEM, "updated_at": now,
                           "updated_by": db.SYSTEM} for k in req.kocs}
        with self.engine.begin() as conn:
            db.upsert_orders(conn, list(rows.values()))
        return len(req.kocs)

    # ---------------------------------------------------------------- score

    def score(self, req: ScoreRequest) -> list[KocScore]:
        snap = self._current()
        koc_ids = list(dict.fromkeys(req.koc_ids))
        extra = {}
        if req.niches:
            extra["content_fit"] = niche_mod.content_fit(snap.niche_profile, req.niches)
        weights = {k: float(v) for k, v in req.weights.items()}
        out = score_kocs(snap.population, koc_ids, weights, req.missing_as_zero, self.cfg,
                         extra=extra, fraud=snap.fraud)
        result = []
        for koc in koc_ids:
            row = out.loc[koc]
            contributions = {c[len("contrib_"):]: _num(row[c]) for c in out.columns
                             if c.startswith("contrib_") and _num(row[c]) is not None}
            result.append(KocScore(koc_id=koc, score=_num(row["score"]), contributions=contributions,
                                   content_fit=_num(row["content_fit"]), fraud_risk=_num(row["fraud_risk"]),
                                   flags=list(row["flags"])))
        return result

    def _current(self) -> _Snapshot:
        with self._lock:
            with self.engine.connect() as conn:
                version = db.data_version(conn)
                if self._snapshot is not None and self._snapshot.version == version:
                    return self._snapshot
                posts = _read_posts(conn)
                orders = pd.read_sql(sa.select(db.koc_orders.c.koc_id, db.koc_orders.c.orders,
                                               db.koc_orders.c.revenue), conn)
                profile = pd.read_sql(sa.select(db.koc_niche_profile.c.koc_id, db.koc_niche_profile.c.niche,
                                                db.koc_niche_profile.c.ratio), conn)
            orders["revenue"] = orders["revenue"].astype(float)
            now = pd.Timestamp.now(tz="UTC")
            population = build_population(posts, orders, self.cfg, now)
            fraud = fraud_mod.detect(posts, contamination=self.contamination)
            self._snapshot = _Snapshot(version, population, fraud, profile)
            return self._snapshot


def _read_posts(conn) -> pd.DataFrame:
    p = db.posts.c
    df = pd.read_sql(sa.select(p.koc_id, p.platform, p.published_at, p.checked_at, p.views, p.likes,
                               p.comments, p.shares), conn)
    for col in ("views", "likes", "comments", "shares"):
        df[col] = pd.to_numeric(df[col]).fillna(0).astype("int64")
    df["published_at"] = pd.to_datetime(df.published_at, utc=True)
    df["checked_at"] = pd.to_datetime(df.checked_at, utc=True)
    # Bài chưa có ngày đăng -> coi như đăng lúc chụp số liệu
    df["published_at"] = df.published_at.fillna(df.checked_at)
    return df


def _num(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f
