"""
Đánh giá Isolation Forest trên dữ liệu giả lập có cài KOC buff (3 kiểu), so với luật ngưỡng cứng cũ.
Chạy `pytest -s tests/test_fraud.py` để in precision / recall / F1 cho báo cáo.
"""
from engine import fraud
from tests.synthetic import buffed_profiles, make_data, normal_profiles


def _metrics(pred: set, truth: set) -> tuple[float, float, float]:
    tp = len(pred & truth)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def test_isolation_forest_beats_hard_thresholds_on_injected_buffs():
    buffed, kinds = buffed_profiles()
    posts, _ = make_data({**normal_profiles(300), **buffed}, seed=3)
    truth = set(kinds)

    result = fraud.detect(posts, contamination=0.05)
    pred_if = set(result.index[result.outlier])
    base = fraud.baseline_flags(posts)
    pred_base = set(base.index[base])

    p_if, r_if, f_if = _metrics(pred_if, truth)
    p_b, r_b, f_b = _metrics(pred_base, truth)
    print(f"\nIsolation Forest: precision={p_if:.2f} recall={r_if:.2f} F1={f_if:.2f}")
    print(f"Ngưỡng cứng     : precision={p_b:.2f} recall={r_b:.2f} F1={f_b:.2f}")
    for kind in ("like", "view", "seeding"):
        group = {k for k, v in kinds.items() if v == kind}
        print(f"  {kind:8s} IF bắt {len(group & pred_if)}/5, ngưỡng cứng bắt {len(group & pred_base)}/5")

    assert r_if >= 0.6
    assert f_if > f_b
    # KOC bình thường không bị phạt
    normal = result.drop(index=list(truth))
    assert (normal.fraud_risk == 0).mean() > 0.9
    assert result.loc[list(pred_if), "fraud_reason"].notna().all()


def test_too_few_kocs_no_penalty():
    posts, _ = make_data(normal_profiles(5))
    result = fraud.detect(posts)
    assert (result.fraud_risk == 0).all()
