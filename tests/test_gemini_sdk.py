"""SDK google-genai THẬT qua SdkTransport, mock ở tầng HTTP (httpx2.MockTransport) — không gọi mạng.

Bắt được lỗi smoke test VPS: file tải về tên "video" (không đuôi) → SDK báo "Unknown mime type" nếu không truyền
mime_type tường minh lúc upload.
"""
import json

import httpx2
import pytest

from engine.content import media
from engine.content.gemini import GeminiChecker, GeminiFallback, SdkTransport
from tests.test_content_api import FakeMedia, FakeTranscriber, _claim, env  # noqa: F401  (fixture env)
from tests.test_content_check import FakeEmbedder
from tests.test_gemini_checker import CHECKLIST, FakeTransport, _checker, _cl, _good_json, _post
from tests.test_gemini_worker import _get, _submit
from worker.content import handle

MODEL = "gemini-3.5-flash-lite"


class FakeGeminiHttp:
    """Mô phỏng Files API (resumable upload, get, delete) + generateContent."""

    def __init__(self, generate_status=200, generate_body=None, polls=1):
        self.requests: list[httpx2.Request] = []
        self.generate_status = generate_status
        self.generate_body = generate_body
        self.polls = polls

    def __call__(self, req: httpx2.Request) -> httpx2.Response:
        self.requests.append(req)
        url = str(req.url)
        if req.headers.get("x-goog-upload-command", "").startswith("start"):
            return httpx2.Response(200, headers={"x-goog-upload-url": "https://upload.test/session/1",
                                                 "x-goog-upload-status": "active"})
        if url.startswith("https://upload.test/"):
            return httpx2.Response(200, headers={"x-goog-upload-status": "final"}, json={"file": self._file()})
        if req.method == "GET" and "/files/abc" in url:
            self.polls -= 1
            return httpx2.Response(200, json=self._file())
        if req.method == "DELETE" and "/files/abc" in url:
            return httpx2.Response(200, json={})
        if ":generateContent" in url:
            if self.generate_status != 200:
                return httpx2.Response(self.generate_status, json=self.generate_body)
            return httpx2.Response(200, json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": _good_json()}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 6967, "candidatesTokenCount": 493}})
        return httpx2.Response(404, json={"error": {"code": 404, "message": "not mocked", "status": "NOT_FOUND"}})

    def _file(self):
        return {"name": "files/abc", "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc",
                "mimeType": self.mime or "video/mp4", "state": "PROCESSING" if self.polls > 0 else "ACTIVE"}

    @property
    def mime(self):
        for r in self.requests:
            if "x-goog-upload-header-content-type" in r.headers:
                return r.headers["x-goog-upload-header-content-type"]
        return None

    def generate_json(self) -> dict:
        r = next(r for r in self.requests if ":generateContent" in str(r.url))
        return json.loads(r.content)


def _real_checker(http: FakeGeminiHttp) -> GeminiChecker:
    transport = SdkTransport("FAKE-KEY", MODEL, 30, http_client=httpx2.Client(transport=httpx2.MockTransport(http)))
    return GeminiChecker(transport, MODEL, sleep=lambda s: None, rand=lambda: 0.0)


def _video_without_extension(tmp_path):
    p = tmp_path / "video"          # đúng tên worker lưu: không có đuôi
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048)
    return p


def test_real_sdk_upload_file_without_extension_sends_mime(tmp_path):
    http = FakeGeminiHttp(polls=1)
    video = _video_without_extension(tmp_path)
    run = _real_checker(http).check(video, 73, _post(), _cl(), deadline=float("inf"), mime_type="video/webm")
    assert http.mime == "video/webm"                                   # header resumable upload
    body = http.generate_json()
    part = body["contents"][0]["parts"][0]
    file_data = part["fileData"]
    assert (file_data.get("mimeType") or file_data.get("mime_type")) == "video/webm"   # SDK 3.6.1 gửi snake_case
    assert part["videoMetadata"]["fps"] == 1.0
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["temperature"] == 0
    assert run.outcome.criteria["demo_use"].verdict == "pass" and (run.tokens_in, run.tokens_out) == (6967, 493)
    assert any(r.method == "DELETE" for r in http.requests)            # luôn xoá file
    assert "FAKE-KEY" not in str(run)


def test_real_sdk_without_mime_reproduces_bug(tmp_path):
    """Bản trước gọi files.upload(file=...) không có config → SDK không đoán được mime của file không đuôi."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key="FAKE-KEY", http_options=types.HttpOptions(
        httpx_client=httpx2.Client(transport=httpx2.MockTransport(FakeGeminiHttp()))))
    with pytest.raises(ValueError, match="mime"):
        client.files.upload(file=str(_video_without_extension(tmp_path)))


def test_real_sdk_http_errors_map_to_fallback(tmp_path):
    video = _video_without_extension(tmp_path)
    denied = FakeGeminiHttp(generate_status=403, generate_body={
        "error": {"code": 403, "message": "API key not valid. FAKE-KEY", "status": "PERMISSION_DENIED"}})
    with pytest.raises(GeminiFallback) as e:
        _real_checker(denied).check(video, 60, _post(), _cl(), deadline=float("inf"))
    assert e.value.reason == "http_403" and "FAKE-KEY" not in str(e.value)
    assert len([r for r in denied.requests if ":generateContent" in str(r.url)]) == 1     # 403 không retry

    quota = FakeGeminiHttp(generate_status=429, generate_body={"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "Quota exceeded for metric generate_content_requests, limit: GenerateRequestsPerDayPerProjectPerModel"}})
    checker = _real_checker(quota)
    with pytest.raises(GeminiFallback) as e:
        checker.check(video, 60, _post(), _cl(), deadline=float("inf"))
    assert e.value.reason == "quota_daily" and checker.unavailable_reason() == "circuit_open"


def test_mime_from_ffprobe_format():
    assert media.mime_from_format("mov,mp4,m4a,3gp,3g2,mj2") == "video/mp4"
    assert media.mime_from_format("matroska,webm") == "video/webm"
    assert media.mime_from_format("avi") == "video/avi"
    assert media.mime_from_format("flv") == "video/x-flv"
    assert media.mime_from_format(None) == media.mime_from_format("lạ") == "video/mp4"


def test_unexpected_gemini_error_falls_back_to_local(env):
    """Bug 2: lỗi không phải APIError / timeout / mạng (vd ValueError của SDK) → local, job vẫn done."""
    client, engine, cfg = env
    body = _submit(client, "unexpected1", CHECKLIST)

    class Boom(FakeTransport):
        def upload(self, path, mime_type):
            raise ValueError("Unknown mime type")

    gemini, _ = _checker(Boom())
    assert handle(engine, _claim(engine), cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia(),
                  gemini=gemini) == "done"
    got = _get(client, body["job_id"])
    assert got["status"] == "done" and got["engine"] == "local"
    assert got["engine_detail"]["fallback_reason"] == "internal:ValueError"
