"""Worker chọn engine gemini / local, fallback, daily cap, load model lười, config + compose."""
import re
import uuid
from pathlib import Path

import pytest

from app import content_db
from app.content_config import load_content_settings
from engine.content.gemini import GenerateOutput, PermanentGeminiError, TransientGeminiError, VN
from tests.test_content_api import H, FakeMedia, FakeTranscriber, _claim, env  # noqa: F401  (fixture env)
from tests.test_content_check import FakeEmbedder
from tests.test_gemini_checker import CHECKLIST, FakeTransport, _checker
from worker.content import LazyEmbedder, LazyTranscriber, LocalModels, handle

ROOT = Path(__file__).resolve().parents[1]


class NoTranscriber:
    version = "must-not-run"

    def transcribe(self, audio, deadline):
        raise AssertionError("engine gemini không được chạy Whisper")


def _submit(client, submission, checklist=CHECKLIST):
    body = {"submission_id": submission, "post": {
        "post_id": "tt_1", "platform": "tiktok", "caption": "Review son kem Maycreate #Maycreate"},
        "video_url": "https://cdn.example.com/v.mp4", "checklist": checklist}
    r = client.post("/api/v1/content/check", json=body, headers=H)
    assert r.status_code == 202, r.text
    return r.json()


def _get(client, job_id):
    return client.get(f"/api/v1/content/check/{job_id}", headers=H).json()


def test_gemini_engine_end_to_end(env):
    client, engine, cfg = env
    body = _submit(client, "g1")
    assert body["status"] == "queued"
    assert {c["id"] for c in body["rule_precheck"]} == {"hashtag_brand", "kw_caption_only"}
    gemini, _ = _checker(FakeTransport())
    fm = FakeMedia(duration=73)
    assert handle(engine, _claim(engine), cfg, NoTranscriber(), FakeEmbedder(), media_mod=fm, gemini=gemini) == "done"
    assert not any(d.exists() for d in fm.dirs)

    got = _get(client, body["job_id"])
    assert got["engine"] == "gemini" and got["summary"].startswith("KOC swatch")
    d = got["engine_detail"]
    assert (d["model"], d["prompt_version"], d["fps"], d["tokens_in"], d["fallback_reason"]) == \
        ("gemini-3.5-flash-lite", "v1", 1.0, 6967, None)
    r = {c["id"]: c for c in got["criteria"]}
    assert r["demo_use"]["result"] == "pass" and r["demo_use"]["evidence"][0]["approx"] is True
    assert r["script_main"]["result"] == "fail" and len(r["script_main"]["points"]) == 3
    assert got["verdict"] == "fail"                               # ý S5 bắt buộc không nói
    assert {"gemini_upload", "gemini_generate"} <= set(got["timings_ms"])
    assert got["transcript_excerpt"].startswith("Hôm nay")
    with engine.begin() as conn:
        n = content_db.count_engine_done_since(conn, "gemini", content_db.start_of_day(VN))
        assert n == 1 and content_db.get(conn, uuid.UUID(body["job_id"]))["transcript"] is None


def test_gemini_failure_falls_back_to_local(env):
    client, engine, cfg = env
    body = _submit(client, "g2")
    gemini, clock = _checker(FakeTransport(outputs=[TransientGeminiError("http_503")]))
    assert handle(engine, _claim(engine), cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia(),
                  gemini=gemini) == "done"
    got = _get(client, body["job_id"])
    assert got["engine"] == "local" and got["engine_detail"]["fallback_reason"] == "http_503"
    assert clock.slept == [5, 20, 60]
    r = {c["id"]: c for c in got["criteria"]}
    assert r["demo_use"]["result"] == "uncertain" and "engine local" in r["demo_use"]["detail"]
    assert got["verdict"] in ("needs_review", "fail")
    assert got["model_versions"]["asr"] == "fake-asr"

    # 403: không retry, vẫn local
    body = _submit(client, "g3")
    gemini, clock = _checker(FakeTransport(outputs=[PermanentGeminiError("http_403")]))
    handle(engine, _claim(engine), cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia(), gemini=gemini)
    got = _get(client, body["job_id"])
    assert got["engine_detail"]["fallback_reason"] == "http_403" and clock.slept == []


def test_no_key_and_long_video_use_local(env):
    client, engine, cfg = env
    body = _submit(client, "g4")
    handle(engine, _claim(engine), cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia())
    got = _get(client, body["job_id"])
    assert got["engine"] == "local" and got["engine_detail"]["fallback_reason"] == "no_api_key"

    body = _submit(client, "g5")
    gemini, _ = _checker(FakeTransport())
    handle(engine, _claim(engine), cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia(duration=700),
           gemini=gemini)
    got = _get(client, body["job_id"])
    assert got["engine_detail"]["fallback_reason"] == "video_too_long"
    assert got["extra"]["media_issue"] == "video quá dài"         # > 600s: local cũng không nhận (> 300s)


def test_daily_cap_from_db(env):
    client, engine, cfg = env

    def count():
        with engine.begin() as conn:
            return content_db.count_engine_done_since(conn, "gemini", content_db.start_of_day(VN))

    gemini, _ = _checker(FakeTransport(), max_daily_jobs=1, count_done_today=count)
    first = _submit(client, "cap1")
    handle(engine, _claim(engine), cfg, NoTranscriber(), FakeEmbedder(), media_mod=FakeMedia(), gemini=gemini)
    assert _get(client, first["job_id"])["engine"] == "gemini"
    assert gemini.used_today() == 1                     # DB đếm 1, RAM đã trừ sau khi ghi done
    second = _submit(client, "cap2")
    handle(engine, _claim(engine), cfg, FakeTranscriber(), FakeEmbedder(), media_mod=FakeMedia(), gemini=gemini)
    got = _get(client, second["job_id"])
    assert got["engine"] == "local" and got["engine_detail"]["fallback_reason"] == "daily_cap"


def test_lazy_local_models_load_only_on_fallback(env):
    client, engine, cfg = env
    loads = []

    def loader():
        loads.append(1)
        return FakeTranscriber(), FakeEmbedder(), None

    models = LocalModels(loader)
    t, e = LazyTranscriber(models), LazyEmbedder(models)
    _submit(client, "lazy1")
    gemini, _ = _checker(FakeTransport())
    handle(engine, _claim(engine), cfg, t, e, media_mod=FakeMedia(), gemini=gemini)
    assert loads == []                                   # gemini chạy ổn: không load Whisper / e5
    _submit(client, "lazy2")
    bad, _ = _checker(FakeTransport(outputs=[PermanentGeminiError("http_400")]))
    handle(engine, _claim(engine), cfg, t, e, media_mod=FakeMedia(), gemini=bad)
    assert loads == [1]

    broken = LocalModels(lambda: (_ for _ in ()).throw(RuntimeError("hf down")))
    _submit(client, "lazy3")
    assert handle(engine, _claim(engine), cfg, LazyTranscriber(broken), LazyEmbedder(broken),
                  media_mod=FakeMedia(), gemini=bad) == "queued"       # lỗi load model → thử lại sau


def test_api_rejects_bad_script(env):
    client, _, _ = env
    for i, points in enumerate(([], [{"id": f"P{n}", "text": "x"} for n in range(31)],
                                [{"id": "P1", "text": "x", "mode": "exact"}])):
        body = {"submission_id": f"bad-{i}", "post": {"post_id": "p", "platform": "tiktok"},
                "checklist": {"criteria": [{"id": "s", "type": "script", "points": points}]}}
        assert client.post("/api/v1/content/check", json=body, headers=H).status_code == 422


def test_safety_goes_to_review(env):
    client, engine, cfg = env
    body = _submit(client, "safe1")
    gemini, _ = _checker(FakeTransport(outputs=[GenerateOutput(text=None, finish_reason="SAFETY")]))
    handle(engine, _claim(engine), cfg, NoTranscriber(), FakeEmbedder(), media_mod=FakeMedia(), gemini=gemini)
    got = _get(client, body["job_id"])
    assert got["engine"] == "gemini" and got["engine_detail"]["blocked"] is True
    assert got["verdict"] == "needs_review"


# ------------------------------------------------------------------------------------------ config / compose


def test_config_gemini_and_asr(monkeypatch):
    cfg = load_content_settings()
    assert cfg.content_engine == "gemini" and not cfg.gemini_enabled and cfg.asr_language == "vi"
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-secret-value")
    cfg = load_content_settings()
    assert cfg.gemini_enabled and "AIzaSy-secret-value" not in repr(cfg)
    monkeypatch.setenv("CONTENT_ENGINE", "local")
    assert not load_content_settings().gemini_enabled
    monkeypatch.setenv("CONTENT_ENGINE", "openai")
    with pytest.raises(RuntimeError):
        load_content_settings()
    monkeypatch.delenv("CONTENT_ENGINE")
    monkeypatch.setenv("GEMINI_FPS", "5")
    with pytest.raises(RuntimeError):
        load_content_settings()
    monkeypatch.delenv("GEMINI_FPS")
    monkeypatch.setenv("CONTENT_ASR_LANGUAGE", "auto")
    assert load_content_settings().asr_language is None
    monkeypatch.setenv("CONTENT_ASR_MODEL", "large-v3-turbo")
    with pytest.raises(RuntimeError, match="REVISION"):
        load_content_settings()
    monkeypatch.setenv("CONTENT_ASR_REVISION", "abc123")
    assert load_content_settings().asr_model == "large-v3-turbo"
    for bad in ("medium", "large-v3", "Systran/faster-whisper-large-v2"):
        monkeypatch.setenv("CONTENT_ASR_MODEL", bad)
        with pytest.raises(RuntimeError):
            load_content_settings()


def test_compose_gemini_env_allows_empty():
    text = (ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    worker = text.split("koc-content-worker:")[1].split("\n  postgres:")[0]
    for var in ("GEMINI_API_KEY", "GEMINI_MODEL", "CONTENT_ENGINE", "GEMINI_FPS", "GEMINI_FPS_LONG",
                "GEMINI_TIMEOUT_SEC", "GEMINI_MAX_RPM", "GEMINI_MAX_DAILY_JOBS", "CONTENT_PRELOAD_LOCAL",
                "CONTENT_ASR_LANGUAGE"):
        m = re.search(rf"^\s+{var}: \$\{{{var}:(.)", worker, re.M)
        assert m and m.group(1) == "-", var       # ":-" chứ không ":?" — .env thiếu biến vẫn deploy được
    assert "GEMINI_API_KEY" not in text.split("koc-api:")[1].split("koc-content-worker:")[0]   # koc-api không cần key
