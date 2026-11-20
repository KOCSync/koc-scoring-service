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
| POST | `/api/v1/content/check` | `{submission_id, campaign_id, koc_id, post{...}, video_url?, checklist{criteria[]}}` → 202 `{job_id, status, rule_precheck}` (gửi lại cùng `submission_id` → job cũ) |
| GET | `/api/v1/content/check/{job_id}` | `{status, verdict, criteria[{id,type,result,evidence,detail}], transcript_excerpt, timings_ms, model_versions, error}` |
| POST | `/api/v1/score` | `{campaignId, niches[], weights{metric: 0..100}, missingAsZero, kocIds[] (≤ 500)}` → `{"scores":[{kocId, score, contributions{}, contentFit, fraudRisk, flags[]}]}` |

Chỉ số: `reach, like_rate, comment_rate, share_rate, conversion_rate, revenue, content_fit, comment_quality`.
Ngách: `beauty, fashion, food, tech, mom_baby, travel, sports, education, home, entertainment`.
Ingest ghi đè theo `postId` chỉ khi snapshot mới hơn — gửi trùng / gửi lại lô cũ không làm lùi số liệu.

## Duyệt content bài đăng (giai đoạn 1)

KOC đăng bài → BE gửi bài + checklist của brand → kiểm từng tiêu chí, trả kết quả kèm bằng chứng.
**Không đánh trượt khi chưa chắc:** tiêu chí không chắc → `uncertain` → bài `needs_review` cho người duyệt.

```
campaign-service ──POST /api/v1/content/check──▶ koc-api: chạy ngay rule trên caption/metadata
                                                  ├─ đủ kết quả → 202 {status: done}
                                                  └─ cần video / embedding → bảng content_jobs (queued) → 202
koc-content-worker (cùng image, không mở cổng, cpus 3, mem 4g):
   lấy job (FOR UPDATE SKIP LOCKED) → tải video an toàn → ffprobe → ffmpeg audio 16 kHz
   → faster-whisper small int8 (tiếng Việt) → kiểm tiêu chí text → ghi kết quả → xoá file tạm
campaign-service ──GET /api/v1/content/check/{job_id}──▶ kết quả
```

| Loại | Kiểm thế nào |
|---|---|
| `hashtag_required`, `mention_required` | có trong `post.hashtags/mentions` hoặc `#`/`@` trong caption (bỏ dấu, không phân biệt hoa thường) |
| `disclosure_label` | caption / hashtag; không có thì tìm trong lời nói (worker) |
| `link_or_code` | mã nguyên từ, hoặc URL thuộc domain (kể cả subdomain; `brandx.vn.evil.com` không tính) |
| `posting_window`, `duration_range` | so `published_at`; độ dài từ `duration_sec` hoặc ffprobe |
| `keyword_required` | khớp chính xác (có dấu + bỏ dấu) → pass; transcript khớp gần đúng (rapidfuzz) ≥ 90 pass, 75–90 uncertain |
| `forbidden_terms` | có trong caption → **fail**; chỉ trong lời nói hoặc gần giống → **uncertain** (ASR có thể nghe nhầm) |
| `key_message` | khớp nguyên văn → pass; không thì cosine e5-small (ONNX int8) giữa thông điệp và từng câu / cặp đoạn lời nói |

Verdict: tiêu chí `required` fail → `fail`; còn `uncertain` → `needs_review`; còn lại `pass`.
Không có `video_url` mà tiêu chí yêu cầu nguồn `transcript` → `uncertain`. **OCR tắt** ở giai đoạn 1
(chưa có thư viện OCR giữ được dấu tiếng Việt mà không cần torch); nguồn `ocr` được bỏ qua.

**Model** (tải lần đầu vào volume `models`, pin revision, ghi trong `model_versions`):
`Systran/faster-whisper-small@536b066…`, `Xenova/multilingual-e5-small@761b726…` (`onnx/model_quantized.onnx`). Không dùng torch.

**An toàn:** chỉ http/https; chặn IP private / loopback / link-local / metadata (169.254.169.254) cả sau redirect (tối đa 3);
giới hạn 200 MB, 120 s tải, video > 300 s không chép lời; job tối đa 15 phút; không lưu video / audio;
transcript giữ 90 ngày; log URL dạng host + hash.
Lỗi tạm thời (mạng, 5xx, ffmpeg) thử lại sau 1 phút, 5 phút; lỗi đầu vào (404, quá lớn, không phải video) → `failed` ngay.
Job `processing` quá 20 phút (worker chết) → `queued` lại.

**Hiệu chỉnh đã đo (laptop, 5 câu mẫu):** cosine e5-small với thông điệp "chiết xuất từ thiên nhiên, an toàn cho da nhạy cảm":
diễn đạt lại sát nghĩa 0.94, diễn đạt khác 0.88, **câu không liên quan 0.81–0.83**. Với ngưỡng mặc định 0.85 / 0.78,
câu không liên quan ra `uncertain` (không bao giờ pass nhầm, nhưng nhiều bài sẽ cần người duyệt).
Cần calibrate `CONTENT_SIM_PASS` / `CONTENT_SIM_REVIEW` trên video thật; dự kiến REVIEW quanh 0.84.

### Benchmark trên VPS AI (bắt buộc trước khi dùng thật — CHƯA CHẠY)

```bash
mkdir -p /opt/koc-ai/bench   # chép 5–10 video tiếng Việt 30s–3 phút + transcript gõ tay (.txt) vào đây
cd /opt/koc-ai && docker compose run --rm -v /opt/koc-ai/bench:/bench:ro --entrypoint python   koc-content-worker -m scripts.benchmark_content /bench/v1.mp4 /bench/v2.mp4 --ref /bench/v1.txt --ref /bench/v2.txt
```
Mục tiêu: (ffmpeg + ASR) ≤ 2× thời lượng video, RAM đỉnh ≤ 3.5 GB, `/api/v1/score` không chậm đi khi worker chạy.
So sánh PhoWhisper-small (bản CTranslate2): thêm `--asr <repo> --revision <commit>`. Ghi kết quả vào mục này.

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
