# koc-scoring-service

Hệ thống AI chấm điểm mức độ phù hợp của KOC cho chiến dịch. Chạy trên **VPS AI riêng** bằng Docker Compose
(Caddy HTTPS + FastAPI + Postgres), tách hẳn khỏi cụm Kubernetes của BE.

```
VPS BE: content-service (04:00) ──POST /api/v1/ingest/posts, /ingest/orders──▶ https://ai.api-ko-sync.io.vn
VPS BE: campaign-service ─────────POST /api/v1/score ──────────────────────▶ ◀── điểm, đóng góp, fraud_risk
Header X-Api-Key (= AI_API_KEY, >= 32 ký tự). Firewall VPS AI chỉ mở 443 cho IP VPS BE.
```

## Chấm điểm

1. **Engine công thức** (`engine/scoring.py`): tỉ lệ like / comment / share theo view (làm mượt Bayes), reach,
   conversion + doanh thu theo mã giảm giá → percentile 0–100 theo nền tảng, trên toàn bộ KOC trong DB.
   Gộp theo KOC có trọng số độ mới (half-life 30 ngày). Điểm = trung bình có trọng số của doanh nghiệp;
   trọng số 0 bị loại; KOC ít bài bị kéo về 50.
2. **Isolation Forest** (`engine/fraud.py`, giai đoạn 1): phát hiện tương tác ảo, không cần nhãn, fit lại khi dữ liệu đổi.
   `fraud_risk` 0–1 (KOC bình thường = 0) → điểm × (1 − FRAUD_ALPHA × fraud_risk), kèm lý do lệch.
3. **Độ hợp ngách** (`engine/niche.py`): `content_fit` = tỷ lệ ngách doanh nghiệp chọn trong hồ sơ ngách KOC
   (bảng `koc_niche_profile`). Job NLP gán ngách bằng multilingual-e5-small **làm ở giai đoạn sau**; chưa có thì
   `content_fit` = null và cờ "chưa có dữ liệu ngách".

Đánh giá Isolation Forest trên dữ liệu giả lập có cài 15 KOC buff (`pytest -s tests/test_fraud.py`):

| | Precision | Recall | F1 |
|---|---|---|---|
| Isolation Forest | 0,69 | 0,73 | 0,71 |
| Ngưỡng cứng cũ (like/view > 0,30 hoặc comment/like < 0,003) | 1,00 | 0,33 | 0,50 |

Bắt được buff like 5/5, seeding 5/5, buff view 1/5 (dữ liệu giả lập — chỉ chứng minh hệ thống chạy đúng).

Tốc độ (laptop): 120.000 bài / 10.000 KOC → bảng KOC 0,2 s, Isolation Forest 0,5 s (chỉ tính lại khi dữ liệu đổi), chấm 500 KOC 0,03 s.

## API

| Method | Path | Body |
|---|---|---|
| GET | `/health` | – (không cần key) |
| POST | `/api/v1/ingest/posts` | `{"posts":[{snapshotId, postId, kocId, platform, publishedAt, checkedAt, views, likes, comments, shares, title, description, hashtags[]}]}` (≤ 1000) |
| POST | `/api/v1/ingest/orders` | `{"kocs":[{kocId, orders, revenue}]}` (≤ 1000) |
| POST | `/api/v1/score` | `{campaignId, niches[], weights{metric: 0..100}, missingAsZero, kocIds[] (≤ 500)}` → `{"scores":[{kocId, score, contributions{}, contentFit, fraudRisk, flags[]}]}` |

Chỉ số: `reach, like_rate, comment_rate, share_rate, conversion_rate, revenue, content_fit, comment_quality`.
Ngách: `beauty, fashion, food, tech, mom_baby, travel, sports, education, home, entertainment`.
Ingest ghi đè theo `postId` chỉ khi snapshot mới hơn — gửi trùng / gửi lại lô cũ không làm lùi số liệu.

## Chạy local

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt   # Linux: .venv/bin/pip
.venv/Scripts/python -m pytest -q
AI_API_KEY=$(python -c "print('x'*40)") DATABASE_URL=sqlite:///./local.db \
  .venv/Scripts/python -m uvicorn app.main:app_factory --factory --port 8000
```

## Deploy

- CI (`.github/workflows/ci.yml`): test → push `ghcr.io/vodyasimp/koc-scoring-service:<sha>` → SSH copy
  `deploy/docker-compose.yml` + `deploy/Caddyfile` vào `/opt/koc-ai/` và `docker compose up -d`.
  Không dùng `ci-workflows/service-ci.yml` (Java + bump application-workload).
- Secret của repo: `AI_VPS_HOST`, `AI_VPS_USER` (mặc định `deploy`), `AI_VPS_SSH_KEY`, `AI_VPS_KNOWN_HOSTS`.
  Thiếu thì CI chỉ push image, bỏ qua deploy.
- Cài VPS AI: `D:\Docs\Code\plan_vps_ai.md`; `.env` theo `deploy/.env.example`.
