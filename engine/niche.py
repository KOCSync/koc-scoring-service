"""
Độ hợp ngách (content_fit).

Danh mục ngách cố định — khớp campaign-service (ScoringSettings.NICHES).
Job NLP (e5-small, giai đoạn sau) ghi tỷ lệ ngách của từng KOC vào bảng koc_niche_profile;
ở đây chỉ tính content_fit = tổng tỷ lệ các ngách doanh nghiệp chọn x 100.
"""
from __future__ import annotations

import pandas as pd

NICHES = {
    "beauty": "làm đẹp, mỹ phẩm, skincare, trang điểm, chăm sóc da, nước hoa",
    "fashion": "thời trang, quần áo, phối đồ, giày dép, túi xách, phụ kiện",
    "food": "ăn uống, ẩm thực, nấu ăn, review quán ăn, đồ uống",
    "tech": "công nghệ, điện thoại, máy tính, đồ điện tử, gadget, phần mềm",
    "mom_baby": "mẹ và bé, nuôi con, đồ trẻ em, mang thai",
    "travel": "du lịch, khách sạn, homestay, địa điểm check-in",
    "sports": "thể thao, gym, tập luyện, chạy bộ, dinh dưỡng thể hình",
    "education": "giáo dục, học tập, tiếng Anh, kỹ năng, sách",
    "home": "nhà cửa, đồ gia dụng, nội thất, dọn dẹp",
    "entertainment": "giải trí, hài hước, âm nhạc, phim ảnh, game",
}


def content_fit(profile: pd.DataFrame, niches: list[str]) -> pd.Series:
    """profile: koc_id, niche, ratio (tổng ratio mỗi KOC ~ 1). Trả Series koc_id -> 0..100."""
    if not niches or profile.empty:
        return pd.Series(dtype=float)
    chosen = profile[profile.niche.isin(niches)]
    all_kocs = profile.koc_id.unique()
    fit = chosen.groupby("koc_id").ratio.sum().reindex(all_kocs).fillna(0)
    return (fit.clip(0, 1) * 100).astype(float)
