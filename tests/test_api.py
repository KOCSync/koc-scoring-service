import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from engine.scoring import EngineConfig
from tests.synthetic import DEMO_PROFILES, make_data, normal_profiles

KEY = "k" * 40
H = {"X-Api-Key": KEY}


@pytest.fixture()
def client(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'ai.db'}", api_key=KEY,
                        fraud_contamination=0.05, engine=EngineConfig())
    with TestClient(create_app(settings)) as c:
        yield c


def _ids(names):
    return {n: str(uuid.uuid5(uuid.NAMESPACE_URL, n)) for n in names}


def _payloads(ids):
    profiles = {**DEMO_PROFILES, **normal_profiles(40)}
    posts, orders = make_data(profiles)
    post_rows = []
    for i, r in posts.iterrows():
        post_rows.append({
            "snapshotId": str(uuid.uuid4()), "postId": str(uuid.uuid5(uuid.NAMESPACE_OID, f"p{i}")),
            "kocId": ids[r.koc_id], "platform": r.platform,
            "publishedAt": r.published_at.isoformat(), "checkedAt": r.checked_at.isoformat(),
            "views": int(r.views), "likes": int(r.likes), "comments": int(r.comments), "shares": int(r.shares),
            "title": "Review kem chống nắng", "description": None, "hashtags": ["#skincare", "#review"],
        })
    order_rows = [{"kocId": ids[r.koc_id], "orders": int(r.orders), "revenue": round(float(r.revenue), 2)}
                  for _, r in orders.iterrows()]
    return post_rows, order_rows


def test_health_without_key(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_api_key_required(client):
    body = {"posts": []}
    assert client.post("/api/v1/ingest/posts", json=body).status_code == 401
    assert client.post("/api/v1/ingest/posts", json=body, headers={"X-Api-Key": "x" * 40}).status_code == 401
    assert client.post("/api/v1/ingest/posts", json=body, headers=H).status_code == 200


def test_ingest_then_score(client):
    names = list(DEMO_PROFILES) + [f"koc_{i}" for i in range(40)]
    ids = _ids(names)
    post_rows, order_rows = _payloads(ids)
    for i in range(0, len(post_rows), 500):
        r = client.post("/api/v1/ingest/posts", json={"posts": post_rows[i:i + 500]}, headers=H)
        assert r.status_code == 200, r.text
    assert client.post("/api/v1/ingest/orders", json={"kocs": order_rows}, headers=H).json() == {"accepted": len(order_rows)}

    req = {"campaignId": str(uuid.uuid4()), "niches": [], "missingAsZero": False,
           "weights": {"reach": 10, "like_rate": 0, "comment_rate": 15, "share_rate": 5,
                       "conversion_rate": 45, "revenue": 25},
           "kocIds": [ids[n] for n in DEMO_PROFILES] + [str(uuid.uuid4())]}
    r = client.post("/api/v1/score", json=req, headers=H)
    assert r.status_code == 200, r.text
    scores = r.json()["scores"]
    assert len(scores) == len(DEMO_PROFILES) + 1
    by_id = {s["kocId"]: s for s in scores}
    best = max((s for s in scores if s["score"] is not None), key=lambda s: s["score"])
    assert best["kocId"] == ids["B_ban_hang_tot"]
    assert "like_rate" not in best["contributions"] and "conversion_rate" in best["contributions"]
    assert by_id[ids["C_nghi_buff"]]["fraudRisk"] > 0
    unknown = scores[-1]
    assert unknown["score"] is None and unknown["flags"] == ["chưa có dữ liệu bài đăng"]

    # Gửi lại snapshot CŨ hơn cho 1 bài -> không làm lùi số liệu
    old = dict(post_rows[0], checkedAt="2020-01-01T00:00:00+00:00", views=1, likes=0, comments=0, shares=0)
    client.post("/api/v1/ingest/posts", json={"posts": [old]}, headers=H)
    again = client.post("/api/v1/score", json=req, headers=H).json()["scores"]
    assert {s["kocId"]: s["score"] for s in again} == {s["kocId"]: s["score"] for s in scores}


def test_validation(client):
    base = {"campaignId": str(uuid.uuid4()), "weights": {"reach": 10}, "kocIds": []}
    assert client.post("/api/v1/score", json={**base, "weights": {"followers": 10}}, headers=H).status_code == 422
    assert client.post("/api/v1/score", json={**base, "weights": {"reach": 0}}, headers=H).status_code == 422
    assert client.post("/api/v1/score", json={**base, "weights": {"reach": 101}}, headers=H).status_code == 422
    assert client.post("/api/v1/score", json={**base, "niches": ["unknown"]}, headers=H).status_code == 422
    assert client.post("/api/v1/score", json={**base, "kocIds": [str(uuid.uuid4())] * 501},
                       headers=H).status_code == 422
    bad_post = {"posts": [{"snapshotId": str(uuid.uuid4()), "postId": str(uuid.uuid4()),
                           "kocId": str(uuid.uuid4()), "platform": "MYSPACE",
                           "checkedAt": "2026-11-20T00:00:00Z"}]}
    assert client.post("/api/v1/ingest/posts", json=bad_post, headers=H).status_code == 422
    assert client.post("/api/v1/score", json=base, headers=H).json() == {"scores": []}
