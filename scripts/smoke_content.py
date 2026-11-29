"""
Kiểm nhanh duyệt content trên VPS AI sau khi deploy (chạy TRONG container koc-api, dùng AI_API_KEY của container):

  docker compose exec -T koc-api python -m scripts.smoke_content \\
      --video-url <url> --checklist /app/scripts/sample_checklist.json

Gửi POST /api/v1/content/check rồi poll GET tới khi done / failed. In engine, verdict và từng tiêu chí.
Không in key, không in đầy đủ video_url (chỉ dấu vân tay).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

import httpx

from engine.content.media import url_fingerprint


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Smoke test duyệt content (gemini / local)")
    ap.add_argument("--video-url", required=True)
    ap.add_argument("--checklist", default=str(Path(__file__).with_name("sample_checklist.json")))
    ap.add_argument("--caption", default="Review son kem mới #quangcao")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout", type=int, default=900, help="giây chờ tối đa")
    args = ap.parse_args(argv)

    key = os.environ.get("AI_API_KEY", "")
    if not key:
        print("Thiếu AI_API_KEY trong môi trường (chạy trong container koc-api)", file=sys.stderr)
        return 2
    headers = {"X-Api-Key": key}
    checklist = json.loads(Path(args.checklist).read_text(encoding="utf-8"))
    submission = f"smoke-{uuid.uuid4().hex[:12]}"
    body = {"submission_id": submission, "post": {"post_id": submission, "platform": "tiktok",
                                                  "caption": args.caption},
            "video_url": args.video_url, "checklist": checklist}

    with httpx.Client(base_url=args.base_url, headers=headers, timeout=30) as client:
        r = client.post("/api/v1/content/check", json=body)
        if r.status_code >= 400:
            print(f"POST lỗi {r.status_code}: {r.text[:500]}", file=sys.stderr)
            return 1
        job_id = r.json()["job_id"]
        print(f"job {job_id} (video {url_fingerprint(args.video_url)}) đã nhận, chờ worker...")
        deadline = time.monotonic() + args.timeout
        got = r.json()
        while time.monotonic() < deadline:
            got = client.get(f"/api/v1/content/check/{job_id}").json()
            if got["status"] in ("done", "failed"):
                break
            time.sleep(5)
        else:
            print(f"Hết {args.timeout}s mà job vẫn {got.get('status')}", file=sys.stderr)
            return 1

    if got["status"] == "failed":
        print(f"FAILED: {got.get('error')}")
        return 1
    detail = got.get("engine_detail") or {}
    print(f"engine={got.get('engine')} verdict={got.get('verdict')} fallback={detail.get('fallback_reason')} "
          f"tokens={detail.get('tokens_in')}/{detail.get('tokens_out')} timings={got.get('timings_ms')}")
    if got.get("summary"):
        print(f"summary: {got['summary']}")
    for c in got.get("criteria", []):
        ev = c.get("evidence") or [{}]
        where = ev[0].get("timestamp") or ""
        print(f"  {c['result']:<9} {c['id']:<16} {c['type']:<17} {where:>5}  {c.get('detail') or ev[0].get('text', '')}"[:200])
        for p in c.get("points") or []:
            print(f"      {p['result']:<9} {p['id']:<6} {p.get('timestamp') or '':>5}  {p.get('quote') or p.get('note') or ''}"[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
