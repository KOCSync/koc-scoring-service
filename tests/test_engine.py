import math

import pandas as pd

from engine import fraud
from engine.niche import content_fit
from engine.scoring import EngineConfig, build_population, score_kocs
from tests.synthetic import DEMO_PROFILES, NOW, make_data, normal_profiles

CFG = EngineConfig()
SALES_NO_LIKE = {"reach": 10, "like_rate": 0, "comment_rate": 15, "share_rate": 5,
                 "conversion_rate": 45, "revenue": 25}
BRANDING = {"reach": 35, "like_rate": 20, "comment_rate": 15, "share_rate": 20,
            "conversion_rate": 5, "revenue": 5}


def _setup():
    profiles = {**DEMO_PROFILES, **normal_profiles(60)}
    posts, orders = make_data(profiles)
    pop = build_population(posts, orders, CFG, NOW)
    fr = fraud.detect(posts, contamination=0.05)
    return pop, fr


def test_sales_campaign_ranks_seller_first_and_buffed_last():
    pop, fr = _setup()
    ids = list(DEMO_PROFILES)
    out = score_kocs(pop, ids, SALES_NO_LIKE, False, CFG, fraud=fr)
    ranked = out.score.sort_values(ascending=False)
    assert ranked.index[0] == "B_ban_hang_tot"
    assert "C_nghi_buff" in ranked.index[-3:]
    assert out.loc["C_nghi_buff", "fraud_risk"] > 0
    no_penalty = score_kocs(pop, ids, SALES_NO_LIKE, False, CFG)
    assert out.loc["C_nghi_buff", "score"] < no_penalty.loc["C_nghi_buff", "score"]
    assert any(f.startswith("nghi tương tác ảo") for f in out.loc["C_nghi_buff", "flags"])
    # like = 0 -> không có cột đóng góp like_rate
    assert "contrib_like_rate" not in out.columns
    assert out.loc["B_ban_hang_tot", "fraud_risk"] == 0


def test_weights_change_ranking():
    pop, fr = _setup()
    ids = list(DEMO_PROFILES)
    sales = score_kocs(pop, ids, SALES_NO_LIKE, False, CFG, fraud=fr).score
    brand = score_kocs(pop, ids, BRANDING, False, CFG, fraud=fr).score
    assert brand["A_viral_it_ban"] > sales["A_viral_it_ban"]  # viral nhưng ít bán


def test_missing_orders_policy():
    pop, _ = _setup()
    only_conv = {"conversion_rate": 50, "revenue": 50}
    skip = score_kocs(pop, ["D_moi_1_bai"], only_conv, False, CFG)
    assert math.isnan(skip.loc["D_moi_1_bai", "score"])
    assert "chưa có dữ liệu mã" in skip.loc["D_moi_1_bai", "flags"]
    zero = score_kocs(pop, ["D_moi_1_bai"], only_conv, True, CFG)
    assert zero.loc["D_moi_1_bai", "score"] < 50
    assert "ít bài" in zero.loc["D_moi_1_bai", "flags"]


def test_unknown_koc_and_content_fit():
    pop, _ = _setup()
    profile = pd.DataFrame({"koc_id": ["B_ban_hang_tot", "B_ban_hang_tot", "E_on_dinh"],
                            "niche": ["beauty", "food", "tech"], "ratio": [0.7, 0.3, 1.0]})
    fit = content_fit(profile, ["beauty"])
    assert fit["B_ban_hang_tot"] == 70 and fit["E_on_dinh"] == 0
    w = {"reach": 50, "content_fit": 50}
    out = score_kocs(pop, ["B_ban_hang_tot", "E_on_dinh", "F_nho_tuong_tac", "khong_ton_tai"], w, False, CFG,
                     extra={"content_fit": fit})
    assert out.loc["B_ban_hang_tot", "content_fit"] == 70
    assert out.loc["B_ban_hang_tot", "contrib_content_fit"] == 35
    assert "chưa có dữ liệu ngách" in out.loc["F_nho_tuong_tac", "flags"]
    assert math.isnan(out.loc["khong_ton_tai", "score"])
    assert out.loc["khong_ton_tai", "flags"][0] == "chưa có dữ liệu bài đăng"
    # Thứ tự giữ đúng như yêu cầu
    assert list(out.index) == ["B_ban_hang_tot", "E_on_dinh", "F_nho_tuong_tac", "khong_ton_tai"]
