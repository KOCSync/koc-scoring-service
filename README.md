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
| `keyword_required` | khớp chính xác (có dấu + bỏ dấu) → pass; transcript khớp gần đúng (rapidfuzz) ≥ 90 pass, 75–90 uncertain; không khớp trên transcript / OCR → **uncertain** "(ASR có thể nghe sai)" (Whisper nghe "swatch" thành "soát"); chỉ `fail` khi nguồn là caption hoặc `CONTENT_LOCAL_STRICT=true` |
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

## Duyệt content bằng Gemini (giai đoạn 2)

Worker cho **Gemini xem + nghe video** để chấm tiêu chí nội dung, kể cả tiêu chí về hình ảnh. Engine local ở trên
(Whisper + e5 + rapidfuzz) giữ làm **dự phòng**.

```
worker: tải video (như cũ: chặn SSRF, ≤ 200 MB, ffprobe)
  ├─ CONTENT_ENGINE=gemini + có GEMINI_API_KEY → Gemini: upload Files API → chờ ACTIVE → generate_content
  │      (JSON schema, temperature 0, 1 request / video) → xoá file (finally)
  │      lỗi 429 / 5xx / timeout: thử lại 5s / 20s / 60s; vẫn lỗi → local
  └─ không key / CONTENT_ENGINE=local / fallback → engine local (tiêu chí visual → uncertain)
rule (hashtag, mention, khung ngày, độ dài, link / mã trên caption) luôn chạy bằng code, không gửi Gemini
```

Gửi Gemini (cùng 1 request): `keyword_required`, `forbidden_terms`, `key_message` (khi có nguồn khác caption),
`disclosure_label` (phần video; caption có nhãn thì rule thắng), `visual`, `script`. Hậu kiểm bằng code:
từ cấm khớp chính xác trong caption → `fail` dù Gemini pass; từ khoá khớp chính xác caption → `pass`;
id Gemini không trả → `uncertain`; Gemini chặn nội dung (SAFETY) → mọi tiêu chí nội dung `uncertain`, không fallback.
Không dùng `confidence` của Gemini (luôn 1.0) hay so khớp chuỗi trên `quote` để quyết định.
Mốc thời gian Gemini lệch vài giây → kèm `"approx": true`, chỉ để người duyệt tua tới.

### Tiêu chí mới

```json
{"id": "show_product", "type": "visual", "required": true,
 "text": "Sản phẩm (chai/hộp có logo BrandX) xuất hiện rõ trên hình ít nhất 3 giây"}

{"id": "script_main", "type": "script", "required": true, "order_required": true, "min_coverage": 1.0,
 "points": [
   {"id": "S1", "text": "Mở đầu giới thiệu review son Maycreate", "mode": "meaning", "required": true},
   {"id": "S5", "text": "Mua ngay tại link trong bio nhé", "mode": "verbatim", "required": true}]}
```

- `visual.text` ≤ 300 ký tự. Không có video / engine local → `uncertain`. Checklist có thể thêm `"brand_context"`.
- `script`: 1–30 ý, `mode` = `meaning` (đúng ý) | `verbatim` (gần nguyên văn, bỏ qua "nha/nhé/ạ").
  Kết quả tính bằng code: ý bắt buộc `uncertain` → `uncertain`; tỉ lệ ý bắt buộc pass < `min_coverage` → `fail`;
  `order_required` mà sai thứ tự → `uncertain`; còn lại `pass`. Trả `coverage`, `order_ok`, `points[]`.
  Engine local: `meaning` → e5, **tối đa `uncertain`** (similarity e5 tiếng Việt cao sẵn 0.85–0.9, smoke test pass nhầm
  "Giá chỉ 99 nghìn"); chỉ tự pass khi khớp nguyên văn hoặc `CONTENT_SCRIPT_LOCAL_PASS=true` (đã calibrate).
  `verbatim` → rapidfuzz `partial_ratio`, không khớp → `uncertain` (trừ `CONTENT_LOCAL_STRICT=true`).
  Thứ tự theo `start` của đoạn khớp. Engine local vì vậy không đánh `fail` chỉ vì transcript → bài `needs_review`.
- Hashtag vẫn kiểm bằng rule. Hashtag phải **hiện trên video** thì thêm 1 tiêu chí `visual`.

Response GET thêm `engine` (`gemini` | `local`), `engine_detail` (`model`, `prompt_version`, `fps`,
`fallback_reason`, `tokens_in`, `tokens_out`, `attempts`, `blocked`), `summary`.

### Giới hạn & chi phí

| Tình huống | Xử lý |
|---|---|
| Không có `GEMINI_API_KEY` / `CONTENT_ENGINE=local` | engine local (`fallback_reason: no_api_key` nếu engine=gemini mà thiếu key) |
| 429 / 5xx / timeout / mất mạng / JSON hỏng | thử lại 3 lần (5s, 20s, 60s + jitter) rồi local |
| 400 / 403 (key sai, bị thu hồi) | không thử lại → local, log ERROR tối đa 1 lần / 10 phút (không log key) |
| 429 hết quota **ngày** | bỏ qua Gemini 30 phút (`circuit_open`) |
| `GEMINI_MAX_RPM` (10) | giãn request trong 60 giây |
| `GEMINI_MAX_DAILY_JOBS` (200, `0` = không giới hạn) | đếm job `done` engine gemini từ 0h giờ VN (DB, `updated_at`) + job đã gọi Gemini trong RAM; vượt → local, `daily_cap` |
| Video > `GEMINI_MAX_VIDEO_SEC` (600) | local (`video_too_long`); local vẫn chỉ nhận ≤ `CONTENT_MAX_VIDEO_SEC` |
| Lỗi lạ khác của SDK / code Gemini (vd `ValueError`) | local, `fallback_reason: internal:<TênLớp>`, traceback vào log; job không `failed` |

File video tải về không có đuôi: mime type lấy bằng ffprobe (`format_name` `mov,mp4,…` → `video/mp4`, `matroska,webm` → `video/webm`, không nhận ra → `video/mp4`) và truyền tường minh lúc upload (`UploadFileConfig(mime_type=…)`).

**Bài nộp là ảnh** (`video_url` trỏ tới JPG / PNG / WebP, vd ảnh `TASK_SUBMISSION`): ffprobe nhận ảnh qua
`png_pipe` / `jpeg_pipe` / `webp_pipe` / `image2` (không có duration — trước đây làm job `failed`).
Gemini chấm bằng prompt riêng cho ảnh (`prompt_version: v1-image`, không âm thanh, không mốc thời gian, không gửi fps);
`script` → `uncertain` "ảnh không có lời nói"; `duration_range` → `uncertain`. Engine local không đọc được ảnh
(không có lời nói, OCR tắt) → mọi tiêu chí nội dung `uncertain`, bài `needs_review`. Ảnh định dạng khác (BMP…) → `failed`
(lỗi đầu vào). Kết quả có `extra.media_kind` (`image` | `video`).

Đo trên VPS AI (29/11/2026, `gemini-3.5-flash-lite`): khoảng 7k token vào / 0.5k ra mỗi video 1–2 phút,
15–25 s / job, **dưới 100đ / video**. fps 1.0 cho video ≤ 120 s, 0.5 cho video dài hơn.

Model local (Whisper / e5) **không load lúc start** khi dùng Gemini; load lần đầu cần fallback rồi giữ trong RAM
(`CONTENT_PRELOAD_LOCAL=true` để load sẵn; bật OCR thì phải load sẵn). Whisper: `CONTENT_ASR_LANGUAGE` (`vi` mặc định,
`auto` để tự nhận); `CONTENT_ASR_MODEL` cho phép `small` (mặc định) hoặc `large-v3-turbo` (phải đặt kèm
`CONTENT_ASR_REVISION`) — chỉ đổi sau khi benchmark ratio ≤ 1.0 với video 60 s.

### Dữ liệu gửi Google

Video được upload lên Gemini Files API rồi **xoá ngay sau khi chấm** (Google tự xoá sau 48 giờ nếu xoá lỗi).
VPS vẫn không lưu video / audio / frame. Project `KO-SYNC` dùng **gói trả phí** (Tier 1); theo điều khoản gói trả phí,
dữ liệu không dùng để huấn luyện model. Đổi sang key gói free thì phải cập nhật lại ghi chú này.
`GEMINI_API_KEY` chỉ có trong `/opt/koc-ai/.env` trên VPS AI (không commit, không đưa vào GitHub secrets);
koc-api không cần key. Caption và lời nói trong video được prompt coi là dữ liệu, không phải chỉ dẫn; rule caption vẫn
hậu kiểm kết quả.

### Kiểm sau deploy

```bash
cd /opt/koc-ai && docker compose exec -T koc-api python -m scripts.smoke_content \
    --video-url <url> --checklist /app/scripts/sample_checklist.json
```
In `engine`, verdict, từng tiêu chí và từng ý script. `scripts/sample_checklist.json`: checklist son môi
(2 visual, 1 keyword, 1 key_message, 1 forbidden_terms, 1 script 5 ý có ý bẫy, tiêu chí bẫy mã `KOC10`).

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
