"""
Phát hiện tương tác ảo bằng Isolation Forest (không giám sát, không cần nhãn).

Mỗi lần dữ liệu đổi thì fit lại trên toàn bộ KOC (vài giây cho 10.000 KOC), không có file model.
- fraud_risk 0..1: KOC nằm trong nhóm bất thường (theo contamination) có risk > 0, càng lệch càng gần 1;
  KOC bình thường risk = 0 (không bị phạt oan).
- fraud_reason: đặc trưng lệch nhiều nhất so với trung vị (robust z-score).

baseline_flags: luật ngưỡng cứng cũ (like/view > 0.30 hoặc comment/like < 0.003) — giữ để so sánh trong báo cáo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_LABELS = {
    "like_per_view": "like/view",
    "comment_per_like": "comment/like",
    "share_per_view": "share/view",
    "view_cv": "độ biến động view giữa các bài",
    "view_spike": "bài đột biến view",
}
MIN_KOCS_TO_FIT = 20  # ít KOC quá thì Isolation Forest không có ý nghĩa


def koc_features(posts: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng theo KOC từ số liệu bài (posts: koc_id, views, likes, comments, shares)."""
    g = posts.groupby("koc_id")
    views = g.views.sum().clip(lower=1)
    likes = g.likes.sum()
    f = pd.DataFrame({
        "like_per_view": likes / views,
        "comment_per_like": g.comments.sum() / likes.clip(lower=1),
        "share_per_view": g.shares.sum() / views,
        "view_cv": (g.views.std(ddof=0) / g.views.mean().clip(lower=1)).fillna(0),
        "view_spike": (g.views.max() / g.views.median().clip(lower=1)).fillna(1),
    })
    # log1p để tỉ lệ lệch xa không lấn át
    return np.log1p(f.astype(float))


def robust_z(f: pd.DataFrame) -> pd.DataFrame:
    med = f.median()
    mad = (f - med).abs().median() * 1.4826
    return (f - med).div(mad.replace(0, np.nan)).fillna(0)


def detect(posts: pd.DataFrame, contamination: float = 0.05, n_estimators: int = 200,
           random_state: int = 42) -> pd.DataFrame:
    """Trả DataFrame index koc_id: fraud_risk, fraud_reason, outlier."""
    if posts.empty:
        return pd.DataFrame(columns=["fraud_risk", "fraud_reason", "outlier"])
    f = koc_features(posts)
    if len(f) < MIN_KOCS_TO_FIT:
        return pd.DataFrame({"fraud_risk": 0.0, "fraud_reason": None, "outlier": False}, index=f.index)

    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=random_state)
    model.fit(f.values)
    # decision_function < 0 = bất thường (ngưỡng theo contamination)
    s = -model.decision_function(f.values)
    outlier = s > 0
    top = s[outlier].max() if outlier.any() else 1.0
    risk = np.where(outlier, np.clip(s / top, 0, 1), 0.0)

    z = robust_z(f)
    reason = z.abs().idxmax(axis=1).map(FEATURE_LABELS)
    out = pd.DataFrame({"fraud_risk": risk, "fraud_reason": reason.where(outlier), "outlier": outlier},
                       index=f.index)
    return out


def baseline_flags(posts: pd.DataFrame, max_like_per_view: float = 0.30,
                   min_comment_per_like: float = 0.003) -> pd.Series:
    """Luật cũ của engine (ngưỡng cứng), index koc_id -> bool."""
    g = posts.groupby("koc_id")
    views = g.views.sum().clip(lower=1)
    likes = g.likes.sum()
    return (likes / views > max_like_per_view) | (g.comments.sum() / likes.clip(lower=1) < min_comment_per_like)
