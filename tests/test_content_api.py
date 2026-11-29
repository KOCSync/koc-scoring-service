import socket
import uuid
from datetime import timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app import content_db, db
from app.config import Settings
from app.content_config import load_content_settings
from app.main import create_app
from engine.content import media
from engine.content.check import Segment
from engine.scoring import EngineConfig
from tests.test_content_check import CHECKLIST, FakeEmbedder
from worker.content import handle

KEY = "k" * 40
H = {"X-Api-Key": KEY}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTENT_WORK_DIR", str(tmp_path / "work"))
    url = f"sqlite:///{tmp_path / 'ai.db'}"
    settings = Settings(database_url=url, api_key=KEY, fraud_contamination=0.05, engine=EngineConfig())
    cfg = load_content_settings()
    with TestClient(create_app(settings, cfg)) as client:
        yield client, db.create_engine(url), cfg


def _req(submission="camp1-koc1-post1", video=None, checklist=None, **post):
    p = {"post_id": "fb_1", "platform": "facebook", "published_at": "2026-11-21T10:00:00+07:00",
         "caption": "Review serum vit c @brandx_official #BrandX #quangcao KOC10", "duration_sec": 45}
    p.update(post)
    body = {"submission_id": submission, "campaign_id": "camp1", "koc_id": "koc1", "post": p,
            "checklist": checklist or {"criteria": [c for c in CHECKLIST["criteria"]
                                                    if c["type"] not in ("key_message",)]}}
    if video:
        body["video_url"] = video
    return body


RULES_ONLY = {"criteria": [c for c in CHECKLIST["criteria"]
                           if c["type"] in ("hashtag_required", "mention_required", "disclosure_label",
                                            "link_or_code", "posting_window", "duration_range")]}


def test_auth_and_validation(env):
    client, _, _ = env
    assert client.post("/api/v1/content/check", json=_req()).status_code == 401
    assert client.get(f"/api/v1/content/check/{uuid.uuid4()}").status_code == 401
    bad = _req(checklist={"criteria": [{"id": "x", "type": "logo_visible", "values": ["a"]}]})
    assert client.post("/api/v1/content/check", json=bad, headers=H).status_code == 422
    assert client.post("/api/v1/content/check", json=_req(video="file:///etc/passwd"), headers=H).status_code == 422
    assert client.get(f"/api/v1/content/check/{uuid.uuid4()}", headers=H).status_code == 404


def test_no_video_rules_only_is_done_synchronously_and_idempotent(env):
    client, _, _ = env
    r = client.post("/api/v1/content/check", json=_req(checklist=RULES_ONLY), headers=H)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "done"
    assert {c["id"]: c["result"] for c in body["rule_precheck"]}["hashtag_brand"] == "pass"
    got = client.get(f"/api/v1/content/check/{body['job_id']}", headers=H).json()
    assert got["status"] == "done" and got["verdict"] == "pass" and len(got["criteria"]) == 6
    again = client.post("/api/v1/content/check", json=_req(checklist=RULES_ONLY, caption="khác"), headers=H).json()
    assert again["job_id"] == body["job_id"]


def test_no_video_with_transcript_sources_is_needs_review(env):
    client, _, _ = env
    body = client.post("/api/v1/content/check", json=_req(submission="s2"), headers=H).json()
    assert body["status"] == "done"
    got = client.get(f"/api/v1/content/check/{body['job_id']}", headers=H).json()
    assert got["verdict"] == "needs_review"   # từ cấm chưa kiểm được trên lời nói vì không có video


class FakeTranscriber:
    version = "fake-asr"

    def transcribe(self, audio, deadline):
        return [Segment(0, 4, "chào cả nhà, đây là serum vitamin c"),
                Segment(4, 9, "chiết xuất từ thiên nhiên nên da nhạy cảm dùng thoải mái")]


class FakeMedia:
    InputError = media.InputError
    TransientError = media.TransientError

    def __init__(self, duration=45.0, fail_download=None):
        self.duration = duration
        self.fail_download = fail_download
        self.dirs = []

    def download(self, url, dest, max_bytes, timeout):
        self.dirs.append(Path(dest).parent)
        if self.fail_download:
            raise self.fail_download
        Path(dest).write_bytes(b"fake")
        return 4

    def probe_duration(self, path):
        return self.duration

    def probe_mime(self, path):
        return "video/mp4"

    def probe(self, path):
        if getattr(self, "image_mime", None):
            return media.MediaInfo(kind="image", duration=None, mime=self.image_mime)
        return media.MediaInfo(kind="video", duration=self.duration, mime="video/mp4")

    def has_audio(self, path):
        return True

    def extract_audio(self, src, dst):
        Path(dst).write_bytes(b"wav")

    def extract_keyframes(self, *a, **k):
        return []


def _claim(engine):
    with engine.begin() as conn:
        return content_db.claim(conn)


def test_video_job_goes_through_worker(env):
    client, engine, cfg = env
    req = _req(submission="s3", video="https://cdn.example.com/v.mp4", duration_sec=None,
               checklist=CHECKLIST)
    body = client.post("/api/v1/content/check", json=req, headers=H).json()
    assert body["status"] == "queued"
    assert {c["id"] for c in body["rule_precheck"]} >= {"hashtag_brand", "window"}

    job = _claim(engine)
    assert job["job_id"] == uuid.UUID(body["job_id"]) and job["attempts"] == 1
    assert _claim(engine) is None   # đã bị lấy, worker khác không lấy trùng
    fm = FakeMedia()
    assert handle(engine, job, cfg, FakeTranscriber(), FakeEmbedder(), media_mod=fm) == "done"
    assert not any(d.exists() for d in fm.dirs)   # thư mục tạm đã xoá

    got = client.get(f"/api/v1/content/check/{body['job_id']}", headers=H).json()
    r = {c["id"]: c for c in got["criteria"]}
    assert got["status"] == "done"
    assert r["duration"]["result"] == "pass"          # đo bằng ffprobe
    assert r["msg_natural"]["result"] == "pass" and r["msg_natural"]["evidence"][0]["source"] == "transcript"
    assert r["kw_product"]["result"] == "pass"
    assert got["verdict"] == "pass"
    assert got["model_versions"]["asr"] == "fake-asr"
    assert got["transcript_excerpt"].startswith("chào cả nhà")
    with engine.begin() as conn:
        assert "[0.0-4.0]" in content_db.get(conn, job["job_id"])["transcript"]


def test_worker_retry_input_error_long_video_and_stale(env):
    client, engine, cfg = env
    url = "https://cdn.example.com/v.mp4"
    # Lỗi tạm thời → queued lại với backoff
    jid = client.post("/api/v1/content/check", json=_req(submission="r1", video=url), headers=H).json()["job_id"]
    job = _claim(engine)
    assert handle(engine, job, cfg, FakeTranscriber(), FakeEmbedder(),
                  media_mod=FakeMedia(fail_download=media.TransientError("mạng"))) == "queued"
    assert _claim(engine) is None   # chưa tới available_at
    # Lỗi đầu vào → failed ngay
    client.post("/api/v1/content/check", json=_req(submission="r2", video=url), headers=H)
    job = _claim(engine)
    assert handle(engine, job, cfg, FakeTranscriber(), FakeEmbedder(),
                  media_mod=FakeMedia(fail_download=media.InputError("HTTP 404"))) == "failed"
    assert "input" in client.get(f"/api/v1/content/check/{job['job_id']}", headers=H).json()["error"]
    # Video quá dài → không ASR, tiêu chí cần video uncertain
    client.post("/api/v1/content/check", json=_req(submission="r3", video=url, duration_sec=None), headers=H)
    job = _claim(engine)
    assert handle(engine, job, cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia(duration=900)) == "done"
    got = client.get(f"/api/v1/content/check/{job['job_id']}", headers=H).json()
    assert got["verdict"] == "fail"   # duration_range required: 900s ngoài 30–90
    assert {c["id"]: c for c in got["criteria"]}["no_claims"]["detail"].endswith("(video quá dài)")
    # Job treo → queued lại
    with engine.begin() as conn:
        conn.execute(content_db.content_jobs.update().where(content_db.content_jobs.c.job_id == uuid.UUID(jid))
                     .values(status="processing", locked_at=db.now_utc() - timedelta(hours=1)))
        assert content_db.requeue_stale(conn, timedelta(minutes=20)) == 1


@pytest.mark.parametrize("ip", ["127.0.0.1", "169.254.169.254", "10.1.2.3", "172.17.0.2", "192.168.1.5", "::1",
                                "0.0.0.0", "fd00::1"])
def test_ssrf_blocked(ip):
    fake = lambda host, port, proto=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]  # noqa: E731
    with pytest.raises(media.InputError):
        media.check_url("https://evil.example.com/v.mp4", resolver=fake)


def test_ssrf_scheme_and_public_ok():
    with pytest.raises(media.InputError):
        media.check_url("ftp://x.com/a")
    ok = lambda host, port, proto=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]  # noqa
    media.check_url("https://cdn.example.com/v.mp4", resolver=ok)
    assert media.parse_probe('{"format":{"duration":"62.5"},"streams":[{"codec_type":"video"}]}') == 62.5
    with pytest.raises(media.InputError):
        media.parse_probe('{"format":{"duration":"1"},"streams":[]}')


def test_redirect_to_private_ip_blocked(tmp_path):
    import httpx

    def handler(request):
        if request.url.host == "cdn.example.com":
            return httpx.Response(302, headers={"location": "http://internal.local/secret"})
        return httpx.Response(200, content=b"x")

    def resolver(host, port, proto=0):
        ip = "93.184.216.34" if host == "cdn.example.com" else "10.0.0.5"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    with pytest.raises(media.InputError, match="nội bộ"):
        media.download("https://cdn.example.com/v.mp4", tmp_path / "v", 1000, 5, client=client, resolver=resolver)

    big = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * 5000)))
    ok_resolver = lambda h, p, proto=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", p))]  # noqa
    with pytest.raises(media.InputError, match="lớn hơn"):
        media.download("https://cdn.example.com/v.mp4", tmp_path / "v", 1000, 5, client=big, resolver=ok_resolver)
