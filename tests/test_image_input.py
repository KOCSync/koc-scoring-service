"""Bài nộp là ẢNH (jpg / png / webp): trước đây ffprobe không có duration → job failed; giờ chấm bằng Gemini."""
import json

import pytest

from engine.content import media
from engine.content.check import IMAGE_NO_SPEECH
from engine.content.gemini import IMAGE_PROMPT_VERSION, GenerateOutput, build_prompt
from engine.content.models import Post
from tests.test_content_api import FakeMedia, _claim, env  # noqa: F401  (fixture env)
from tests.test_content_check import FakeEmbedder
from tests.test_gemini_checker import FakeTransport, _checker, _cl
from tests.test_gemini_sdk import FakeGeminiHttp, _real_checker
from tests.test_gemini_worker import NoTranscriber, _get, _submit
from worker.content import handle


def _probe_json(format_name, codec, duration=None):
    fmt = {"format_name": format_name, "nb_streams": 1}
    if duration is not None:
        fmt["duration"] = str(duration)
    return json.dumps({"streams": [{"index": 0, "codec_name": codec, "codec_type": "video", "width": 1080,
                                    "height": 1350}], "format": fmt})


# Đúng dạng ffprobe in ra với file không đuôi (worker lưu tên "video"): demuxer *_pipe, không có duration
@pytest.mark.parametrize("format_name,codec,mime", [
    ("png_pipe", "png", "image/png"),
    ("jpeg_pipe", "mjpeg", "image/jpeg"),
    ("webp_pipe", "webp", "image/webp"),
    ("image2", "png", "image/png"),            # file có đuôi
])
def test_parse_media_detects_images(format_name, codec, mime):
    info = media.parse_media(_probe_json(format_name, codec))
    assert (info.kind, info.duration, info.mime) == ("image", None, mime)
    with pytest.raises(media.InputError, match="độ dài"):
        media.parse_probe(_probe_json(format_name, codec))      # lỗi cũ: đường video đòi duration


def test_parse_media_video_and_unsupported_image():
    info = media.parse_media(_probe_json("mov,mp4,m4a,3gp,3g2,mj2", "h264", 73.2))
    assert (info.kind, info.duration, info.mime) == ("video", 73.2, "video/mp4")
    with pytest.raises(media.InputError, match="JPG, PNG, WebP"):
        media.parse_media(_probe_json("bmp_pipe", "bmp"))


IMAGE_CHECKLIST = {
    "brand_context": "Maycreate – son kem",
    "criteria": [
        {"id": "hashtag_brand", "type": "hashtag_required", "values": ["Maycreate"]},
        {"id": "show_product", "type": "visual", "text": "Thỏi son có logo Maycreate xuất hiện rõ"},
        {"id": "kw_brand", "type": "keyword_required", "any_of": ["maycreate"], "sources": ["caption", "ocr"]},
        {"id": "duration", "type": "duration_range", "required": False, "min_sec": 15, "max_sec": 90},
        {"id": "script_main", "type": "script", "points": [
            {"id": "S1", "text": "Giới thiệu son", "mode": "meaning"}]},
    ],
}


def _image_json():
    return json.dumps({"language": "vi", "summary": "Ảnh KOC cầm thỏi son Maycreate", "criteria": [
        {"id": "show_product", "verdict": "pass", "evidence": "Thỏi son rõ logo ở giữa ảnh", "source": "visual"},
        {"id": "kw_brand", "verdict": "pass", "evidence": "Chữ Maycreate trên vỏ", "quote": "MAYCREATE",
         "source": "onscreen_text"}]}, ensure_ascii=False)


def test_image_prompt_has_no_audio_or_script():
    p = build_prompt(_cl(IMAGE_CHECKLIST), "caption", media_kind="image")
    assert "ẢNH" in p and "không có âm thanh" in p
    assert "SCRIPTS" not in p and "script_main" not in p and "MM:SS" not in p
    assert '"id": "show_product"' in p


def test_image_job_scored_by_gemini(env):
    client, engine, cfg = env
    body = _submit(client, "img1", IMAGE_CHECKLIST)
    tr = FakeTransport(outputs=[GenerateOutput(text=_image_json(), finish_reason="STOP", tokens_in=520,
                                               tokens_out=180)])
    gemini, _ = _checker(tr)
    fm = FakeMedia()
    fm.image_mime = "image/png"
    assert handle(engine, _claim(engine), cfg, NoTranscriber(), FakeEmbedder(), media_mod=fm, gemini=gemini) == "done"
    assert tr.mime == "image/png" and ("generate", None) in tr.calls      # không gửi fps / VideoMetadata

    got = _get(client, body["job_id"])
    assert got["status"] == "done" and got["engine"] == "gemini"
    assert got["engine_detail"]["prompt_version"] == IMAGE_PROMPT_VERSION and got["engine_detail"]["fps"] is None
    assert got["extra"]["media_kind"] == "image"
    r = {c["id"]: c for c in got["criteria"]}
    assert r["show_product"]["result"] == "pass" and r["kw_brand"]["result"] == "pass"
    assert r["script_main"]["result"] == "uncertain" and r["script_main"]["detail"] == IMAGE_NO_SPEECH
    assert r["duration"]["result"] == "uncertain"                     # ảnh không có độ dài, không fail
    assert got["verdict"] == "needs_review"                           # script bắt buộc không áp dụng → người xem


def test_image_job_local_engine_needs_review_not_failed(env):
    client, engine, cfg = env
    body = _submit(client, "img2", IMAGE_CHECKLIST)
    fm = FakeMedia()
    fm.image_mime = "image/jpeg"
    assert handle(engine, _claim(engine), cfg, NoTranscriber(), FakeEmbedder(), media_mod=fm) == "done"
    got = _get(client, body["job_id"])
    assert got["engine"] == "local" and got["status"] == "done"
    r = {c["id"]: c for c in got["criteria"]}
    assert r["show_product"]["result"] == "uncertain" and "ảnh" in r["show_product"]["detail"]
    assert r["hashtag_brand"]["result"] == "pass"
    assert not any(c["result"] == "fail" for c in got["criteria"]) and got["verdict"] == "needs_review"


def test_real_sdk_image_has_no_video_metadata(tmp_path):
    http = FakeGeminiHttp(polls=0)
    img = tmp_path / "video"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 512)
    _real_checker(http).check(img, None, Post.model_validate({"post_id": "p", "platform": "tiktok", "caption": "Son Maycreate"}),
                              _cl(IMAGE_CHECKLIST), deadline=float("inf"),
                              mime_type="image/png", media_kind="image")
    assert http.mime == "image/png"
    part = http.generate_json()["contents"][0]["parts"][0]
    assert "videoMetadata" not in part and "video_metadata" not in part

