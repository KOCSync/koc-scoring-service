from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from engine.content.check import Context, Segment, Thresholds, evaluate, verdict
from engine.content.models import Checklist, CriterionResult, Post
from engine.content.normalize import find_phrase, hashtags_in, strip_accents, tag_key, variants

CHECKLIST = {
    "version": 1,
    "criteria": [
        {"id": "hashtag_brand", "type": "hashtag_required", "required": True, "values": ["BrandX"]},
        {"id": "tag_brand", "type": "mention_required", "required": True, "values": ["brandx_official"]},
        {"id": "disclosure", "type": "disclosure_label", "required": True,
         "values": ["#quangcao", "#ad", "hợp tác với", "được tài trợ"]},
        {"id": "promo", "type": "link_or_code", "required": False, "codes": ["KOC10"], "domains": ["brandx.vn"]},
        {"id": "window", "type": "posting_window", "required": True,
         "from": "2026-11-20T00:00:00+07:00", "to": "2026-11-30T23:59:59+07:00"},
        {"id": "duration", "type": "duration_range", "required": True, "min_sec": 30, "max_sec": 90},
        {"id": "kw_product", "type": "keyword_required", "required": True,
         "any_of": ["serum vitamin c", "serum vit c"], "sources": ["caption", "transcript", "ocr"]},
        {"id": "msg_natural", "type": "key_message", "required": True,
         "text": "chiết xuất từ thiên nhiên, an toàn cho da nhạy cảm", "sources": ["transcript", "caption"]},
        {"id": "no_claims", "type": "forbidden_terms", "required": True,
         "values": ["chữa khỏi", "trị dứt điểm", "số 1", "tốt nhất"], "sources": ["caption", "transcript", "ocr"]},
        {"id": "no_competitor", "type": "forbidden_terms", "required": True, "values": ["BrandY", "BrandZ"],
         "sources": ["caption", "transcript", "ocr"]},
    ],
}


def _post(**kw):
    base = dict(post_id="fb_1", platform="facebook", published_at="2026-11-21T10:00:00+07:00",
                caption="Review Serum Vit C mới của @brandx_official #BrandX #quangcao, nhập KOC10 giảm 10%",
                hashtags=[], mentions=[], duration_sec=62)
    base.update(kw)
    return Post.model_validate(base)


class FakeEmbedder:
    """Câu chứa 'thien nhien' + 'nhay cam' (bỏ dấu) = gần thông điệp; còn lại xa."""
    version = "fake"

    def _vec(self, text):
        t = strip_accents(text.lower())
        if "thien nhien" in t and "nhay cam" in t:
            return np.array([1.0, 0.0])
        if "tu nhien" in t:
            return np.array([0.8, 0.6])  # cos = 0.8 → uncertain
        return np.array([0.0, 1.0])

    def embed_query(self, text):
        return np.array([1.0, 0.0])

    def embed_passages(self, texts):
        return np.vstack([self._vec(t) for t in texts])


def _by_id(results):
    return {r.id: r for r in results}


# ------------------------------------------------------------------------------------------ normalize


def test_normalize_accents_hashtag_and_emoji():
    assert strip_accents("Đẹp da ĐẸP") == "Dep da DEP"
    assert variants("  Chiết   XUẤT​🌿 ") == ("chiết xuất 🌿", "chiet xuat 🌿")
    assert tag_key("#BrandX") == tag_key("brandx") == "brandx"
    assert hashtags_in("mua ngay #BrandX #QuảngCáo 🔥") == ["brandx", "quangcao"]
    assert find_phrase("serum vit c", "Dùng SERUM VIT C mỗi sáng") is not None
    assert find_phrase("số 1", "so 1 thi truong") is not None          # bỏ dấu
    assert find_phrase("ad", "ready to go") is None                     # không khớp giữa chữ


def test_checklist_validation():
    Checklist.model_validate(CHECKLIST)
    dup = {"criteria": [CHECKLIST["criteria"][0], CHECKLIST["criteria"][0]]}
    with pytest.raises(ValidationError):
        Checklist.model_validate(dup)
    with pytest.raises(ValidationError):
        Checklist.model_validate({"criteria": [{"id": "x", "type": "logo_visible", "values": ["a"]}]})
    with pytest.raises(ValidationError):
        Checklist.model_validate({"criteria": [{"id": "w", "type": "posting_window",
                                                "from": "2026-11-30T00:00:00+07:00", "to": "2026-11-20T00:00:00+07:00"}]})
    with pytest.raises(ValidationError):
        Checklist.model_validate({"criteria": [{"id": "h", "type": "hashtag_required", "values": ["x" * 301]}]})
    with pytest.raises(ValidationError):
        Checklist.model_validate({"criteria": [{"id": f"c{i}", "type": "hashtag_required", "values": ["a"]}
                                               for i in range(51)]})


# ------------------------------------------------------------------------------------------ rules


def test_rules_pass_fail_uncertain():
    cl = Checklist.model_validate(CHECKLIST)
    ctx = Context(caption=_post().caption)
    r = _by_id([x for x in evaluate(_post(), cl, ctx, FakeEmbedder()) if x])
    assert r["hashtag_brand"].result == "pass"
    assert r["tag_brand"].result == "pass"
    assert r["disclosure"].result == "pass"
    assert r["promo"].result == "pass" and r["promo"].evidence[0].text == "KOC10"
    assert r["window"].result == "pass"
    assert r["duration"].result == "pass"

    bad = _post(caption="Serum vit c xịn lắm", published_at="2026-12-05T10:00:00+07:00", duration_sec=120)
    r = _by_id(evaluate(bad, cl, Context(caption=bad.caption), FakeEmbedder()))
    assert r["hashtag_brand"].result == "fail" and "BrandX" in r["hashtag_brand"].detail
    assert r["tag_brand"].result == "fail"
    assert r["disclosure"].result == "fail"
    assert r["promo"].result == "fail"
    assert r["window"].result == "fail"
    assert r["duration"].result == "fail"

    unknown = _post(published_at=None, duration_sec=None)
    r = _by_id(evaluate(unknown, cl, Context(caption=unknown.caption), FakeEmbedder()))
    assert r["window"].result == "uncertain"
    assert r["duration"].result == "uncertain"


def test_link_domain_and_hashtag_field():
    cl = Checklist.model_validate({"criteria": [
        {"id": "promo", "type": "link_or_code", "domains": ["brandx.vn"]},
        {"id": "h", "type": "hashtag_required", "values": ["BrandX"]}]})
    p = _post(caption="Mua tại https://shop.brandx.vn/serum?ref=koc nhé", hashtags=["brandx"])
    r = _by_id(evaluate(p, cl, Context(caption=p.caption)))
    assert r["promo"].result == "pass" and r["h"].result == "pass"
    p2 = _post(caption="Mua tại https://brandx.vn.evil.com/serum")
    assert _by_id(evaluate(p2, cl, Context(caption=p2.caption)))["promo"].result == "fail"


# ------------------------------------------------------------------------------------------ text


def _transcript(*texts):
    return [Segment(start=i * 5.0, end=i * 5.0 + 4.5, text=t) for i, t in enumerate(texts)]


def test_text_checks_with_transcript():
    cl = Checklist.model_validate(CHECKLIST)
    post = _post(caption="#BrandX #quangcao @brandx_official KOC10")
    ctx = Context(caption=post.caption, video_expected=True, duration=62,
                  transcript=_transcript("chào mọi người hôm nay mình review", "sơ rum vitamin xê của brand ích",
                                         "sản phẩm chiết xuất từ thiên nhiên nên da nhạy cảm dùng được",
                                         "mình thấy đây là loại tốt nhất từng dùng"))
    r = _by_id(evaluate(post, cl, ctx, FakeEmbedder()))
    assert r["msg_natural"].result == "pass"
    assert r["msg_natural"].evidence[0].source == "transcript" and r["msg_natural"].evidence[0].start == 10.0
    # "tốt nhất" chỉ xuất hiện trong lời nói → uncertain (ASR có thể nghe nhầm), không fail
    assert r["no_claims"].result == "uncertain"
    assert r["no_claims"].evidence[0].source == "transcript"
    assert r["no_competitor"].result == "pass"
    # ASR nghe "serum vitamin C" thành "sơ rum vitamin xê": gần giống → uncertain, không đánh trượt
    assert r["kw_product"].result == "uncertain"
    assert verdict(evaluate(post, cl, ctx, FakeEmbedder())) == "needs_review"


def test_forbidden_in_caption_fails_and_fuzzy_transcript_is_uncertain():
    cl = Checklist.model_validate({"criteria": [
        {"id": "f", "type": "forbidden_terms", "values": ["trị dứt điểm"], "sources": ["caption", "transcript"]}]})
    p = _post(caption="Serum này TRI DUT DIEM mụn")
    assert _by_id(evaluate(p, cl, Context(caption=p.caption, transcript=[])))["f"].result == "fail"
    ctx = Context(caption="ok", transcript=_transcript("dùng là trị dức điểm luôn nha"))
    assert _by_id(evaluate(_post(caption="ok"), cl, ctx))["f"].result == "uncertain"
    ctx = Context(caption="ok", transcript=_transcript("dùng rất thích"))
    assert _by_id(evaluate(_post(caption="ok"), cl, ctx))["f"].result == "pass"


def test_keyword_fuzzy_on_transcript():
    cl = Checklist.model_validate({"criteria": [
        {"id": "k", "type": "keyword_required", "any_of": ["serum vitamin c"], "sources": ["transcript"]}]})
    ctx = Context(caption="", transcript=_transcript("hôm nay review serum vitamine c cực xịn"))
    res = _by_id(evaluate(_post(caption=""), cl, ctx))["k"]
    assert res.result == "pass" and "gần đúng" in res.detail


def test_key_message_thresholds_with_fake_embedder():
    cl = Checklist.model_validate({"criteria": [
        {"id": "m", "type": "key_message", "text": "chiết xuất từ thiên nhiên, an toàn cho da nhạy cảm",
         "sources": ["caption"]}]})
    th = Thresholds(sim_pass=0.85, sim_review=0.78)
    assert _by_id(evaluate(_post(caption="Thành phần tự nhiên lành tính"), cl,
                           Context(caption="Thành phần tự nhiên lành tính"), FakeEmbedder(), th))["m"].result == "uncertain"
    assert _by_id(evaluate(_post(caption="Giá rẻ. Mua ngay"), cl,
                           Context(caption="Giá rẻ. Mua ngay"), FakeEmbedder(), th))["m"].result == "fail"
    # Khớp nguyên văn (bỏ dấu) thì pass, không cần embedding
    cap = "chiet xuat tu thien nhien, an toan cho da nhay cam"
    assert _by_id(evaluate(_post(caption=cap), cl, Context(caption=cap), None))["m"].result == "pass"
    # Chưa có embedder (koc-api) → để worker xử lý
    assert evaluate(_post(caption="abc def"), cl, Context(caption="abc def"), None, final=False)[0] is None


def test_no_video_means_video_sources_uncertain_and_ocr_disabled_is_ignored():
    cl = Checklist.model_validate({"criteria": [
        {"id": "f", "type": "forbidden_terms", "values": ["BrandY"], "sources": ["caption", "transcript"]},
        {"id": "o", "type": "forbidden_terms", "values": ["BrandY"], "sources": ["caption", "ocr"]}]})
    r = _by_id(evaluate(_post(caption="ok"), cl, Context(caption="ok", video_expected=False)))
    assert r["f"].result == "uncertain" and "không có video_url" in r["f"].detail
    assert r["o"].result == "pass"   # OCR tắt toàn hệ thống → chỉ kiểm caption


def test_media_issue_and_disclosure_from_transcript():
    cl = Checklist.model_validate({"criteria": [
        {"id": "d", "type": "disclosure_label", "values": ["#quangcao", "hợp tác với"]},
        {"id": "k", "type": "keyword_required", "any_of": ["serum"], "sources": ["transcript"]}]})
    ctx = Context(caption="xin chào", video_expected=True, transcript=_transcript("video này hợp tác với brand x"))
    r = _by_id(evaluate(_post(caption="xin chào"), cl, ctx))
    assert r["d"].result == "pass" and r["d"].evidence[0].source == "transcript"
    long = Context(caption="xin chào", video_expected=True, duration=600, media_issue="video quá dài")
    r = _by_id(evaluate(_post(caption="xin chào"), cl, long))
    assert r["d"].result == "uncertain" and r["d"].detail == "video quá dài"
    assert r["k"].result == "uncertain" and "video quá dài" in r["k"].detail


def test_verdict_rules():
    def cr(i, res, req=True):
        return CriterionResult(id=i, type="hashtag_required", required=req, result=res)
    assert verdict([cr("a", "pass"), cr("b", "fail", req=False)]) == "pass"
    assert verdict([cr("a", "pass"), cr("b", "uncertain")]) == "needs_review"
    assert verdict([cr("a", "fail"), cr("b", "uncertain")]) == "fail"
    assert verdict([cr("a", "pass")]) == "pass"
