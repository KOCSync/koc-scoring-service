"""Dữ liệu giả lập để test / demo (giống make_demo của đồ án, bỏ saves)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NOW = pd.Timestamp("2026-11-20", tz="UTC")
T = "TIKTOK"

DEMO_PROFILES = {
    "A_viral_it_ban":  dict(platform=T, n=8,  v=400_000, like=0.06, cmt=0.0015, share=0.004, conv=0.00002),
    "B_ban_hang_tot":  dict(platform=T, n=10, v=40_000,  like=0.07, cmt=0.006,  share=0.008, conv=0.0006),
    "C_nghi_buff":     dict(platform=T, n=8,  v=200_000, like=0.45, cmt=0.0004, share=0.001, conv=0.00001),
    "D_moi_1_bai":     dict(platform=T, n=1,  v=150_000, like=0.12, cmt=0.01,   share=0.02,  conv=None),
    "E_on_dinh":       dict(platform=T, n=12, v=80_000,  like=0.08, cmt=0.003,  share=0.006, conv=0.0002),
    "F_nho_tuong_tac": dict(platform=T, n=10, v=12_000,  like=0.11, cmt=0.009,  share=0.012, conv=0.0003),
    "G_fb_tot":        dict(platform="FACEBOOK", n=10, v=15_000, like=0.04,  cmt=0.004,  share=0.006, conv=0.0005),
    "H_fb_yeu":        dict(platform="FACEBOOK", n=10, v=8_000,  like=0.015, cmt=0.0008, share=0.001, conv=0.00005),
}


def normal_profiles(n: int, seed: int = 1, prefix: str = "koc_") -> dict:
    rng = np.random.default_rng(seed)
    return {f"{prefix}{i}": dict(platform=str(rng.choice(["TIKTOK", "FACEBOOK", "INSTAGRAM"])),
                                 n=int(rng.integers(5, 20)), v=float(rng.lognormal(10, 1.0)),
                                 like=float(rng.uniform(0.03, 0.10)), cmt=float(rng.uniform(0.002, 0.008)),
                                 share=float(rng.uniform(0.002, 0.012)),
                                 conv=float(rng.uniform(0, 0.0006)) if rng.random() < 0.7 else None)
            for i in range(n)}


def make_data(profiles: dict, now: pd.Timestamp = NOW, seed: int = 0):
    rng = np.random.default_rng(seed)
    prof = pd.DataFrame(profiles).T
    p = prof.loc[prof.index.repeat(prof["n"].astype(int))].rename_axis("koc_id").reset_index()
    n = len(p)
    noise = lambda: rng.uniform(0.7, 1.3, n)  # noqa: E731
    views = (rng.lognormal(np.log(p.v.astype(float)), 0.5) + 1).astype(int)
    published = now - pd.to_timedelta(rng.integers(0, 90, n), unit="D")
    posts = pd.DataFrame({
        "koc_id": p.koc_id, "platform": p.platform,
        "published_at": published, "checked_at": now,
        "views": views,
        "likes": (views * p.like.astype(float) * noise()).astype(int),
        "comments": (views * p.cmt.astype(float) * noise()).astype(int),
        "shares": (views * p.share.astype(float) * noise()).astype(int),
    })
    tv = posts.groupby("koc_id").views.sum()
    conv = prof.conv[prof.conv.notna()].astype(float)
    n_ord = rng.poisson(tv[conv.index].to_numpy() * conv.to_numpy())
    orders = pd.DataFrame({"koc_id": conv.index, "orders": n_ord,
                           "revenue": n_ord * rng.uniform(150e3, 400e3, len(conv))})
    return posts, orders


def buffed_profiles(seed: int = 7) -> tuple[dict, dict[str, str]]:
    """3 kiểu buff x 5 KOC: buff like, buff view (đột biến), seeding (comment ảo dày đặc)."""
    rng = np.random.default_rng(seed)
    profiles, kinds = {}, {}
    for i in range(5):
        profiles[f"buff_like_{i}"] = dict(platform=T, n=10, v=float(rng.uniform(30e3, 90e3)), like=0.42,
                                          cmt=0.0004, share=0.003, conv=0.00001)
        kinds[f"buff_like_{i}"] = "like"
        profiles[f"seeding_{i}"] = dict(platform=T, n=10, v=float(rng.uniform(5e3, 20e3)), like=0.05,
                                        cmt=0.06, share=0.004, conv=0.00002)
        kinds[f"seeding_{i}"] = "seeding"
        profiles[f"buff_view_{i}"] = dict(platform=T, n=10, v=float(rng.uniform(20e3, 60e3)), like=0.006,
                                          cmt=0.0003, share=0.0004, conv=0.000005)
        kinds[f"buff_view_{i}"] = "view"
    return profiles, kinds
