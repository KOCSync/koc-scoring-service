"""
Engine chấm điểm KOC theo trọng số doanh nghiệp (từ koc_scoring.py của đồ án, chỉnh cho dữ liệu thật).

- Percentile tính trên TOÀN BỘ KOC/bài trong DB (theo từng nền tảng), không chỉ nhóm ứng viên của chiến dịch,
  nên điểm ổn định khi danh sách ứng viên nhỏ.
- Trọng số = 0 -> chỉ số bị loại; các trọng số còn lại tự chuẩn hoá theo từng KOC, chỉ trên chỉ số KOC đó có dữ liệu.
- KOC thiếu dữ liệu (chưa từng có mã, chưa có caption) -> bỏ qua chỉ số đó cho riêng KOC này,
  trừ khi missing_as_zero = True.
- Tương tác ảo: hệ số phạt score * (1 - fraud_alpha * fraud_risk), fraud_risk từ Isolation Forest (engine/fraud.py).

Dữ liệu content-service không có "saves" -> share_rate chỉ tính từ share.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Chỉ số engine tự tính từ bài + đơn
BASE_METRICS = ["reach", "like_rate", "comment_rate", "share_rate", "conversion_rate", "revenue"]
# Chỉ số từ module AI khác (giá trị 0-100 đưa từ ngoài vào, NaN = chưa có)
EXTRA_METRICS = ["content_fit", "comment_quality"]
METRICS = BASE_METRICS + EXTRA_METRICS

FLAG_FEW_POSTS = "ít bài"
FLAG_NO_ORDERS = "chưa có dữ liệu mã"
FLAG_NO_POSTS = "chưa có dữ liệu bài đăng"
FLAG_NO_NICHE = "chưa có dữ liệu ngách"
FLAG_FRAUD = "nghi tương tác ảo"


@dataclass(frozen=True)
class EngineConfig:
    half_life_days: float = 30.0
    rate_prior_views: float = 1000.0   # làm mượt tỉ lệ của bài ít view
    conv_prior_views: float = 20000.0  # làm mượt tỉ lệ chuyển đổi của KOC ít view
    min_posts: int = 3                 # ít bài hơn -> kéo điểm về 50
    fraud_alpha: float = 0.5           # phạt tối đa 50% khi fraud_risk = 1


def smooth_rate(num, den, prior_rate, m):
    """Tỉ lệ làm mượt Bayes: dữ liệu ít thì kéo về mức trung bình chung."""
    return (num + m * prior_rate) / (den + m)


def pct_rank(s: pd.Series, by=None) -> pd.Series:
    """Thang 0-100 theo thứ hạng phần trăm (không bị outlier làm lệch)."""
    return (s.rank(pct=True) if by is None else s.groupby(by).rank(pct=True)) * 100


def score_posts(posts: pd.DataFrame, cfg: EngineConfig, now: pd.Timestamp) -> pd.DataFrame:
    """Chuẩn hoá từng bài trong nội bộ nền tảng (TikTok so với TikTok)."""
    p = posts.copy()
    m = cfg.rate_prior_views
    numerators = {"like_rate": p.likes, "comment_rate": p.comments, "share_rate": p.shares}
    platform_views = p.views.groupby(p.platform).transform("sum").clip(lower=1)
    for col, num in numerators.items():
        prior = num.groupby(p.platform).transform("sum") / platform_views
        p[col] = smooth_rate(num, p.views, prior, m)
    p["reach"] = p.views.astype(float)
    for col in ["reach", *numerators]:
        p[col] = pct_rank(p[col], p.platform)
    age_days = ((now - p.published_at).dt.total_seconds() / 86400).clip(lower=0).fillna(0)
    p["w"] = 0.5 ** (age_days / cfg.half_life_days)  # bài mới nặng ký hơn
    return p


def build_population(posts: pd.DataFrame, orders: pd.DataFrame, cfg: EngineConfig,
                     now: pd.Timestamp) -> pd.DataFrame:
    """
    Bảng chỉ số theo KOC cho toàn bộ KOC có bài.
    posts : koc_id, platform, published_at (UTC), views, likes, comments, shares
    orders: koc_id, orders, revenue
    """
    cols = ["reach", "like_rate", "comment_rate", "share_rate"]
    if posts.empty:
        return pd.DataFrame(columns=[*cols, "n_posts", "views", "likes", "comments", "shares",
                                     "orders", "revenue_vnd", "conversion_rate", "revenue"])
    p = score_posts(posts, cfg, now)
    wsum = p.groupby("koc_id").w.sum()
    k = p[cols].mul(p.w, axis=0).groupby(p.koc_id).sum().div(wsum, axis=0)
    k = k.join(p.groupby("koc_id").agg(n_posts=("views", "size"), views=("views", "sum"),
                                       likes=("likes", "sum"), comments=("comments", "sum"),
                                       shares=("shares", "sum")))

    # KOC không có dòng trong orders = chưa từng được cấp mã -> NaN (không phải 0)
    o = orders.groupby("koc_id")[["orders", "revenue"]].sum().rename(columns={"revenue": "revenue_vnd"})
    k = k.join(o)
    has = k.orders.notna()
    prior = k.loc[has, "orders"].sum() / max(k.loc[has, "views"].sum(), 1)
    k["conv"] = smooth_rate(k.orders, k.views, prior, cfg.conv_prior_views)
    k["conversion_rate"] = pct_rank(k.conv)
    k["revenue"] = pct_rank(k.revenue_vnd.astype(float))
    return k


def score_kocs(population: pd.DataFrame, koc_ids: list, weights: dict, missing_as_zero: bool,
               cfg: EngineConfig, extra: dict[str, pd.Series] | None = None,
               fraud: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Điểm cuối cho các KOC được hỏi (giữ thứ tự koc_ids; KOC chưa có bài -> score NaN).
    extra: chỉ số ngoài (content_fit, comment_quality) dạng Series index koc_id, thang 0-100.
    fraud: DataFrame index koc_id, cột fraud_risk (0-1), fraud_reason.
    Trả về: score, contrib_<metric>, content_fit, fraud_risk, flags (list).
    """
    w = pd.Series(weights, dtype=float).reindex(METRICS).fillna(0)
    w = w[w > 0]
    k = population.reindex(koc_ids)
    known = k.n_posts.notna() & (k.n_posts > 0)
    for name in EXTRA_METRICS:
        series = (extra or {}).get(name)
        k[name] = series.reindex(koc_ids).astype(float) if series is not None else np.nan

    S = k[w.index].astype(float)
    if missing_as_zero:
        S = S.fillna(0)
    denom = S.notna().mul(w, axis=1).sum(axis=1)
    contrib = S.fillna(0).mul(w, axis=1).div(denom.replace(0, np.nan), axis=0)
    raw = contrib.sum(axis=1).where(denom > 0)
    conf = (k.n_posts.fillna(0) / cfg.min_posts).clip(upper=1)
    score = 50 + (raw - 50) * conf  # ít bài -> chưa đủ tin, kéo về 50

    if fraud is not None and not fraud.empty:
        f = fraud.reindex(koc_ids)
        risk = f.fraud_risk.astype(float).fillna(0)
        reason = f.fraud_reason
    else:
        risk = pd.Series(0.0, index=k.index)
        reason = pd.Series(None, index=k.index, dtype=object)
    score = score * (1 - cfg.fraud_alpha * risk)
    score = score.where(known)

    out = pd.DataFrame(index=k.index)
    out["score"] = score.round(1)
    for c in w.index:
        out["contrib_" + c] = contrib[c].round(1).where(known)
    out["content_fit"] = k["content_fit"].round(1)
    out["fraud_risk"] = risk.round(4).where(known)

    flags = []
    for koc in k.index:
        row = k.loc[koc]
        f_list = []
        if not known.get(koc, False):
            f_list.append(FLAG_NO_POSTS)
        else:
            if row.n_posts < cfg.min_posts:
                f_list.append(FLAG_FEW_POSTS)
            if pd.isna(row.orders):
                f_list.append(FLAG_NO_ORDERS)
            if risk.get(koc, 0) > 0:
                r = reason.get(koc)
                f_list.append(f"{FLAG_FRAUD} ({r})" if isinstance(r, str) and r else FLAG_FRAUD)
        if "content_fit" in w.index and pd.isna(row.content_fit):
            f_list.append(FLAG_NO_NICHE)
        flags.append(f_list)
    out["flags"] = flags
    return out
