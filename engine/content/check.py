"""
Kiểm từng tiêu chí của checklist trên caption + transcript + OCR, và tính verdict.

Nguyên tắc: KHÔNG đánh trượt khi chưa chắc → `uncertain` (bài chuyển needs_review).
- Rule (hashtag, mention, disclosure, link/code, khung ngày, độ dài): thuần Python.
- Text (keyword, từ cấm, thông điệp): so khớp có dấu + bỏ dấu, fuzzy (rapidfuzz) cho transcript/OCR,
  thông điệp dùng embedding (embedder truyền vào để test được).

`evaluate(..., final=False)` (koc-api, chưa có video) trả None cho tiêu chí cần worker (video / embedding).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timezone
from typing import Protocol

import numpy as np
from rapidfuzz import fuzz

from engine.content.models import (ALL_SOURCES, Checklist, CriterionResult, DisclosureLabel, DurationRange,
                                   Evidence, ForbiddenTerms, HashtagRequired, KeyMessage, KeywordRequired,
                                   LinkOrCode, MentionRequired, PointResult, Post, PostingWindow, Script, Visual)
from engine.content.normalize import (find_phrase, hashtags_in, mentions_in, norm, strip_accents, tag_key,
                                      urls_in, variants)

EXCERPT = 160
GEMINI_EXCERPT = 400
MIN_FUZZY_LEN = 4        # cụm ngắn hơn chỉ so chính xác (fuzzy cụm ngắn quá nhiễu)
MAX_WINDOWS = 400
# Trợ từ cuối câu được bỏ qua khi so "verbatim" (sau khi bỏ dấu): nha / nhé / ạ / nhỉ / nè ...
PARTICLES = {"nha", "nhe", "nhen", "a", "nhi", "ne", "ha", "na"}
LOCAL_VISUAL_DETAIL = "cần xem hình, engine local không hỗ trợ"
IMAGE_NO_SPEECH = "ảnh không có lời nói — tiêu chí kịch bản không áp dụng"


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class OcrItem:
    frame_time: float
    text: str


@dataclass
class Context:
    """Dữ liệu đã có. transcript / ocr = None nghĩa là CHƯA có (không phải rỗng)."""
    caption: str | None = None
    transcript: list[Segment] | None = None
    ocr: list[OcrItem] | None = None
    ocr_enabled: bool = False
    video_expected: bool = False     # request có video_url
    duration: float | None = None    # đo bằng ffprobe
    media_issue: str | None = None   # vd "video quá dài" → tiêu chí cần video thành uncertain
    media_kind: str | None = None    # "video" | "image" sau khi ffprobe (None: chưa tải / không có file)

    def available(self, source: str) -> bool:
        if source == "caption":
            return True
        if source == "transcript":
            return self.transcript is not None
        return self.ocr is not None

    def skipped(self, source: str) -> bool:
        """OCR tắt toàn hệ thống → bỏ qua nguồn ocr, không coi là thiếu dữ liệu."""
        return source == "ocr" and not self.ocr_enabled


@dataclass(frozen=True)
class Thresholds:
    fuzzy_pass: float = 90
    fuzzy_review: float = 75
    sim_pass: float = 0.85
    sim_review: float = 0.78
    # Engine local (Whisper hay nghe sai từ mượn, vd "swatch" → "soát"): không khớp trên transcript / OCR
    # → uncertain thay vì fail. True = đánh fail như cũ (CONTENT_LOCAL_STRICT).
    local_strict: bool = False
    # Ý "meaning" của script chấm bằng e5: similarity tiếng Việt cao sẵn (0.85–0.9) nên mặc định tối đa uncertain.
    # True khi đã calibrate (CONTENT_SCRIPT_LOCAL_PASS).
    script_local_pass: bool = False


ASR_HINT = " (ASR có thể nghe sai)"


class Embedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class _Piece:
    source: str
    text: str
    start: float | None = None
    end: float | None = None
    frame_time: float | None = None

    def evidence(self, text: str | None = None) -> Evidence:
        return Evidence(source=self.source, text=(text or self.text)[:EXCERPT], start=self.start, end=self.end,
                        frame_time=self.frame_time)


@dataclass
class _Outcome:
    result: str
    evidence: list[Evidence] = field(default_factory=list)
    detail: str | None = None
    extra: dict = field(default_factory=dict)   # coverage / order_ok / points (tiêu chí script)


# ------------------------------------------------------------------------------------- kết quả Gemini


@dataclass(frozen=True)
class GeminiVerdict:
    """Kết quả 1 tiêu chí do Gemini trả (đã hậu kiểm kiểu dữ liệu trong engine.content.gemini)."""
    verdict: str                 # pass | fail | uncertain
    evidence: str = ""
    quote: str = ""
    source: str = "none"         # audio | visual | onscreen_text | none
    timestamp: str = ""          # "MM:SS", xấp xỉ


@dataclass(frozen=True)
class GeminiPoint:
    verdict: str
    quote: str = ""
    timestamp: str = ""
    note: str = ""


@dataclass(frozen=True)
class GeminiScript:
    order_ok: bool
    points: dict[str, GeminiPoint]


@dataclass
class GeminiOutcome:
    """Gemini xem + nghe video 1 lần cho mọi tiêu chí nội dung. blocked = Gemini chặn (SAFETY)."""
    criteria: dict[str, GeminiVerdict] = field(default_factory=dict)
    scripts: dict[str, GeminiScript] = field(default_factory=dict)
    blocked: bool = False


def needs_media(c) -> bool:
    """Tiêu chí cần xem / nghe video (gửi Gemini, hoặc ASR khi chạy local)."""
    if isinstance(c, (Visual, Script, DisclosureLabel)):
        return True
    if isinstance(c, (KeywordRequired, ForbiddenTerms, KeyMessage)):
        return any(s != "caption" for s in c.sources)
    return False


# ---------------------------------------------------------------------------------------------- entry


def evaluate(post: Post, checklist: Checklist, ctx: Context, embedder: Embedder | None = None,
             thresholds: Thresholds = Thresholds(), final: bool = True,
             gemini: GeminiOutcome | None = None) -> list[CriterionResult | None]:
    """gemini != None: tiêu chí nội dung lấy từ Gemini (+ hậu kiểm bằng rule caption); rule vẫn chạy bằng code."""
    out: list[CriterionResult | None] = []
    for c in checklist.criteria:
        if ctx.media_kind == "image" and isinstance(c, Script):
            o = _script_not_applicable(c)
        elif gemini is not None and needs_media(c):
            o = _from_gemini(c, post, gemini)
        else:
            o = _evaluate_one(c, post, ctx, embedder, thresholds, final)
        out.append(None if o is None else CriterionResult(
            id=c.id, type=c.type, required=c.required, result=o.result, evidence=o.evidence[:10], detail=o.detail,
            **o.extra))
    return out


def verdict(results: list[CriterionResult]) -> str:
    """required fail → fail; còn uncertain → needs_review; còn lại pass (tiêu chí không bắt buộc được fail)."""
    if any(r.required and r.result == "fail" for r in results):
        return "fail"
    if any(r.result == "uncertain" for r in results):
        return "needs_review"
    return "pass"


def _evaluate_one(c, post: Post, ctx: Context, embedder, th: Thresholds, final: bool) -> _Outcome | None:
    if isinstance(c, HashtagRequired):
        return _hashtags(c, post)
    if isinstance(c, MentionRequired):
        return _mentions(c, post)
    if isinstance(c, DisclosureLabel):
        return _disclosure(c, post, ctx, final)
    if isinstance(c, LinkOrCode):
        return _link_or_code(c, post)
    if isinstance(c, PostingWindow):
        return _window(c, post)
    if isinstance(c, DurationRange):
        return _duration(c, post, ctx, final)
    if isinstance(c, (Visual, Script)):
        if not final and ctx.video_expected:
            return None   # đợi worker
        if isinstance(c, Visual):
            return _Outcome("uncertain", detail=_media_detail(ctx) or LOCAL_VISUAL_DETAIL)
        return _script_local(c, ctx, embedder, th)
    # Tiêu chí text cần transcript (nếu có video) → đợi worker
    if not final and ctx.video_expected and any(s != "caption" and not ctx.skipped(s) for s in c.sources):
        return None
    if isinstance(c, KeywordRequired):
        return _keyword(c, ctx, th)
    if isinstance(c, ForbiddenTerms):
        return _forbidden(c, ctx, th)
    if isinstance(c, KeyMessage):
        return _key_message(c, ctx, embedder, th)
    raise ValueError(f"Loại tiêu chí chưa hỗ trợ: {c.type}")  # pragma: no cover


# ---------------------------------------------------------------------------------------------- rules


def _hashtags(c: HashtagRequired, post: Post) -> _Outcome:
    have = {tag_key(h) for h in post.hashtags} | set(hashtags_in(post.caption))
    missing = [v for v in c.values if tag_key(v) not in have]
    if missing:
        return _Outcome("fail", detail="thiếu hashtag: " + ", ".join(missing))
    return _Outcome("pass", [Evidence(source="caption", text=" ".join("#" + tag_key(v) for v in c.values))])


def _mentions(c: MentionRequired, post: Post) -> _Outcome:
    have = {tag_key(m) for m in post.mentions} | set(mentions_in(post.caption))
    missing = [v for v in c.values if tag_key(v) not in have]
    if missing:
        return _Outcome("fail", detail="thiếu tag tài khoản: " + ", ".join(missing))
    return _Outcome("pass", [Evidence(source="caption", text=" ".join("@" + tag_key(v) for v in c.values))])


def _disclosure_caption(c: DisclosureLabel, post: Post) -> _Outcome | None:
    tags = {tag_key(h) for h in post.hashtags} | set(hashtags_in(post.caption))
    for v in c.values:
        if v.strip().startswith("#"):
            if tag_key(v) in tags:
                return _Outcome("pass", [Evidence(source="caption", text="#" + tag_key(v))])
        else:
            span = find_phrase(v, post.caption or "")
            if span:
                return _Outcome("pass", [Evidence(source="caption", text=_snip(post.caption, span))])
    return None


def _disclosure(c: DisclosureLabel, post: Post, ctx: Context, final: bool) -> _Outcome | None:
    on_caption = _disclosure_caption(c, post)
    if on_caption:
        return on_caption
    # Caption không có: nhãn có thể nói / hiện trong video
    for piece in _media_pieces(ctx):
        for v in c.values:
            value = v.strip().lstrip("#")
            if find_phrase(value, piece.text) or _spaceless_hit(value, piece.text):
                return _Outcome("pass", [piece.evidence()], detail="nhãn quảng cáo có trong video")
    if ctx.video_expected and not final:
        return None
    if ctx.video_expected and ctx.transcript is None:
        return _Outcome("uncertain", detail=_media_detail(ctx))
    return _Outcome("fail", detail="không thấy nhãn quảng cáo / hợp tác")


def _link_or_code(c: LinkOrCode, post: Post) -> _Outcome:
    caption = post.caption or ""
    for code in c.codes:
        m = re.search(r"(?<![\w])" + re.escape(code) + r"(?![\w])", caption, re.IGNORECASE)
        if m:
            return _Outcome("pass", [Evidence(source="caption", text=m.group(0))])
    domains = [d.lower().lstrip(".").removeprefix("www.") for d in c.domains]
    for url in urls_in(caption):
        host = re.sub(r"^https?://", "", url, flags=re.IGNORECASE).split("/")[0].split(":")[0].lower()
        host = host.removeprefix("www.")
        if any(host == d or host.endswith("." + d) for d in domains):
            return _Outcome("pass", [Evidence(source="caption", text=url[:EXCERPT])])
    return _Outcome("fail", detail="không thấy mã giảm giá / link của brand")


def _window(c: PostingWindow, post: Post) -> _Outcome:
    if post.published_at is None:
        return _Outcome("uncertain", detail="thiếu published_at")
    at = post.published_at if post.published_at.tzinfo else post.published_at.replace(tzinfo=timezone.utc)
    ev = [Evidence(source="metadata", text=at.isoformat())]
    if c.from_ <= at <= c.to:
        return _Outcome("pass", ev)
    return _Outcome("fail", ev, detail=f"đăng ngoài khung {c.from_.isoformat()} – {c.to.isoformat()}")


def _duration(c: DurationRange, post: Post, ctx: Context, final: bool) -> _Outcome | None:
    d = post.duration_sec if post.duration_sec is not None else ctx.duration
    if d is None and ctx.media_kind == "image":
        return _Outcome("uncertain", detail="bài nộp là ảnh, không có độ dài")
    if d is None:
        if ctx.video_expected and not final:
            return None
        return _Outcome("uncertain", detail=_media_detail(ctx) or "không biết độ dài video")
    ev = [Evidence(source="metadata", text=f"{d:.1f}s")]
    if d < c.min_sec or (c.max_sec is not None and d > c.max_sec):
        return _Outcome("fail", ev, detail=f"độ dài {d:.0f}s ngoài khoảng {c.min_sec:.0f}–{c.max_sec or '∞'}s")
    return _Outcome("pass", ev)


# ---------------------------------------------------------------------------------------------- text


def _keyword(c: KeywordRequired, ctx: Context, th: Thresholds) -> _Outcome:
    pieces = _pieces(ctx, c.sources)
    for term in c.any_of:
        for p in pieces:
            span = find_phrase(term, p.text)
            if span:
                return _Outcome("pass", [p.evidence(_snip(p.text, span))])
    best, best_piece, best_term = _best_fuzzy(c.any_of, [p for p in pieces if p.source != "caption"])
    if best >= th.fuzzy_pass:
        return _Outcome("pass", [best_piece.evidence()], detail=f"khớp gần đúng '{best_term}' ({best:.0f})")
    missing = _missing_sources(ctx, c.sources)
    if best >= th.fuzzy_review:
        return _Outcome("uncertain", [best_piece.evidence()], detail=f"gần giống '{best_term}' ({best:.0f})")
    if missing:
        return _Outcome("uncertain", detail="không thấy trong nguồn đã có; chưa kiểm: " + ", ".join(missing)
                        + _issue_suffix(ctx))
    detail = f"không thấy từ khoá ({', '.join(c.any_of)})"
    if not th.local_strict and _checked_media(ctx, c.sources):
        # Chỉ kiểm được trên lời nói / chữ trên hình mà không khớp: không tự đánh trượt (ASR có thể nghe sai)
        return _Outcome("uncertain", detail=detail + ASR_HINT)
    return _Outcome("fail", detail=detail)


def _forbidden(c: ForbiddenTerms, ctx: Context, th: Thresholds) -> _Outcome:
    pieces = _pieces(ctx, c.sources)
    hits_caption, hits_media = [], []
    for term in c.values:
        for p in pieces:
            span = find_phrase(term, p.text)
            if span:
                (hits_caption if p.source == "caption" else hits_media).append(p.evidence(_snip(p.text, span)))
    if hits_caption:
        return _Outcome("fail", hits_caption + hits_media, detail="có từ cấm trong caption")
    if hits_media:
        return _Outcome("uncertain", hits_media, detail="có thể có từ cấm trong lời nói / chữ trên hình")
    long_terms = [t for t in c.values if len(strip_accents(norm(t))) >= MIN_FUZZY_LEN + 1]
    best, best_piece, best_term = _best_fuzzy(long_terms, [p for p in pieces if p.source != "caption"])
    if best >= th.fuzzy_pass:
        return _Outcome("uncertain", [best_piece.evidence()], detail=f"gần giống từ cấm '{best_term}' ({best:.0f})")
    missing = _missing_sources(ctx, c.sources)
    if missing:
        return _Outcome("uncertain", detail="chưa kiểm: " + ", ".join(missing) + _issue_suffix(ctx))
    return _Outcome("pass")


def _key_message(c: KeyMessage, ctx: Context, embedder: Embedder | None, th: Thresholds) -> _Outcome | None:
    pieces = _pieces(ctx, c.sources)
    for p in pieces:
        span = find_phrase(c.text, p.text)
        if span:
            return _Outcome("pass", [p.evidence(_snip(p.text, span))], detail="khớp nguyên văn")
    windows = _windows(pieces)
    missing = _missing_sources(ctx, c.sources)
    if not windows:
        if missing:
            return _Outcome("uncertain", detail="chưa có nội dung để kiểm; chưa kiểm: " + ", ".join(missing)
                            + _issue_suffix(ctx))
        return _Outcome("fail", detail="không có nội dung để so")
    if embedder is None:
        return None
    q = embedder.embed_query(c.text)
    m = embedder.embed_passages([w.text for w in windows])
    sims = m @ q
    i = int(np.argmax(sims))
    best = float(sims[i])
    ev = [windows[i].evidence()]
    detail = f"best_sim={best:.2f}"
    if best >= th.sim_pass:
        return _Outcome("pass", ev, detail=detail)
    if best >= th.sim_review:
        return _Outcome("uncertain", ev, detail=detail + f" trong [{th.sim_review}, {th.sim_pass})")
    if missing:
        return _Outcome("uncertain", ev, detail=detail + "; chưa kiểm: " + ", ".join(missing) + _issue_suffix(ctx))
    return _Outcome("fail", ev, detail=detail + f" < {th.sim_review}")


# ---------------------------------------------------------------------------------------------- script


def aggregate_script(c: Script, points: list[PointResult], order_ok: bool | None) -> _Outcome:
    """Kết quả tiêu chí script tính bằng code từ từng ý (không để model tự kết luận):
    ý required uncertain → uncertain; tỉ lệ ý required pass < min_coverage → fail;
    order_required mà sai thứ tự → uncertain (mốc thời gian chỉ xấp xỉ, để người duyệt xem); còn lại pass."""
    required = [p for p in points if p.required]
    base = required or points
    passed = sum(p.result == "pass" for p in base)
    coverage = round(passed / len(base), 3) if base else 1.0
    extra = {"coverage": coverage, "order_ok": order_ok, "points": points}
    if any(p.result == "uncertain" for p in required):
        return _Outcome("uncertain", detail="có ý chưa chắc chắn, cần người xem", extra=extra)
    if coverage < c.min_coverage:
        return _Outcome("fail", detail=f"đạt {passed}/{len(base)} ý bắt buộc (cần {c.min_coverage:.0%})",
                        extra=extra)
    if c.order_required and order_ok is False:
        return _Outcome("uncertain", detail="các ý không đúng thứ tự kịch bản, cần người xem", extra=extra)
    return _Outcome("pass", extra=extra)


def _script_not_applicable(c: Script) -> _Outcome:
    points = [PointResult(id=p.id, required=p.required, result="uncertain", note=IMAGE_NO_SPEECH) for p in c.points]
    o = aggregate_script(c, points, None)
    o.result, o.detail = "uncertain", IMAGE_NO_SPEECH   # không áp dụng ≠ trượt, kể cả khi mọi ý đều không bắt buộc
    return o


def _script_local(c: Script, ctx: Context, embedder: Embedder | None, th: Thresholds) -> _Outcome:
    """Engine local: meaning → e5 như key_message; verbatim → rapidfuzz partial_ratio; thứ tự theo start segment."""
    if ctx.transcript is None:
        detail = _media_detail(ctx) or "chưa có lời nói để kiểm"
        points = [PointResult(id=p.id, required=p.required, result="uncertain", note=detail) for p in c.points]
        return _Outcome("uncertain", detail=detail, extra={"coverage": 0.0, "order_ok": None, "points": points})
    pieces = _pieces(ctx, ["transcript"])
    windows = _windows(pieces)
    points: list[PointResult] = []
    for p in c.points:
        points.append(_verbatim_point(p, windows, th) if p.mode == "verbatim"
                      else _meaning_point(p, pieces, windows, embedder, th))
    starts = [x.start for x in points if x.result == "pass" and x.start is not None]
    order_ok = all(a <= b for a, b in zip(starts, starts[1:]))
    return aggregate_script(c, points, order_ok)


def _verbatim_point(p, windows: list[_Piece], th: Thresholds) -> PointResult:
    target = _drop_particles(p.text)
    if not windows or not target:
        return PointResult(id=p.id, required=p.required, result="fail", note="không có lời nói")
    best, best_w = 0.0, None
    for w in windows:
        score = fuzz.partial_ratio(target, _drop_particles(w.text))
        if score > best:
            best, best_w = score, w
    note = f"fuzzy={best:.0f}"
    if best >= th.fuzzy_pass:
        return PointResult(id=p.id, required=p.required, result="pass", quote=best_w.text[:EXCERPT],
                           start=best_w.start, note=note)
    if best >= th.fuzzy_review:
        return PointResult(id=p.id, required=p.required, result="uncertain", quote=best_w.text[:EXCERPT],
                           start=best_w.start, note=note)
    if not th.local_strict:
        # Có lời nói nhưng không khớp: không tự đánh trượt, để người duyệt xem đoạn gần nhất
        return PointResult(id=p.id, required=p.required, result="uncertain", quote=best_w.text[:EXCERPT],
                           start=best_w.start, note=note + ASR_HINT)
    return PointResult(id=p.id, required=p.required, result="fail", note=note)


def _meaning_point(p, pieces: list[_Piece], windows: list[_Piece], embedder: Embedder | None,
                   th: Thresholds) -> PointResult:
    for piece in pieces:
        span = find_phrase(p.text, piece.text)
        if span:
            return PointResult(id=p.id, required=p.required, result="pass", quote=_snip(piece.text, span),
                               start=piece.start, note="khớp nguyên văn")
    if not windows:
        return PointResult(id=p.id, required=p.required, result="fail", note="không có lời nói")
    if embedder is None:
        return PointResult(id=p.id, required=p.required, result="uncertain", note="chưa có embedding")
    sims = embedder.embed_passages([w.text for w in windows]) @ embedder.embed_query(p.text)
    i = int(np.argmax(sims))
    best, w = float(sims[i]), windows[i]
    note = f"best_sim={best:.2f}"
    if best >= th.sim_pass and th.script_local_pass:
        return PointResult(id=p.id, required=p.required, result="pass", quote=w.text[:EXCERPT], start=w.start,
                           note=note)
    if best >= th.sim_review or not th.local_strict:
        # e5 local chưa calibrate cho tiếng Việt: tối đa uncertain, người duyệt xem lời trích
        return PointResult(id=p.id, required=p.required, result="uncertain", quote=w.text[:EXCERPT],
                           start=w.start, note=note + ("" if best >= th.sim_review else ASR_HINT))
    return PointResult(id=p.id, required=p.required, result="fail", note=note)


def _drop_particles(text: str) -> str:
    words = re.findall(r"\w+", strip_accents(norm(text)))
    return " ".join(w for w in words if w not in PARTICLES)


# ---------------------------------------------------------------------------------------------- gemini


def _from_gemini(c, post: Post, g: GeminiOutcome) -> _Outcome:
    """Tiêu chí nội dung từ Gemini + hậu kiểm: rule trên caption thắng khi khớp chính xác."""
    if isinstance(c, DisclosureLabel):
        on_caption = _disclosure_caption(c, post)
        if on_caption:
            return on_caption
    if isinstance(c, Script):
        return _script_from_gemini(c, g)
    if g.blocked:
        return _Outcome("uncertain", detail="gemini chặn nội dung")
    v = g.criteria.get(c.id)
    if v is None:
        return _Outcome("uncertain", detail="gemini không trả kết quả")
    ev = [_gemini_evidence(v)] if (v.evidence or v.quote) else []
    caption = post.caption or ""
    if isinstance(c, ForbiddenTerms) and "caption" in c.sources:
        hits = [Evidence(source="caption", text=_snip(caption, span))
                for term in c.values if (span := find_phrase(term, caption))]
        if hits:
            return _Outcome("fail", hits + ev, detail="có từ cấm trong caption")
    if v.verdict != "pass" and "caption" in getattr(c, "sources", []):
        terms = c.any_of if isinstance(c, KeywordRequired) else [c.text] if isinstance(c, KeyMessage) else []
        for term in terms:
            span = find_phrase(term, caption)
            if span:
                return _Outcome("pass", [Evidence(source="caption", text=_snip(caption, span))] + ev,
                                detail="khớp chính xác trong caption")
    return _Outcome(v.verdict, ev, detail=f"gemini ({v.source})" if v.source and v.source != "none" else "gemini")


def _script_from_gemini(c: Script, g: GeminiOutcome) -> _Outcome:
    s = None if g.blocked else g.scripts.get(c.id)
    note_missing = "gemini chặn nội dung" if g.blocked else "gemini không trả kết quả"
    points: list[PointResult] = []
    for p in c.points:
        gp = s.points.get(p.id) if s else None
        if gp is None:
            points.append(PointResult(id=p.id, required=p.required, result="uncertain", note=note_missing))
        else:
            points.append(PointResult(id=p.id, required=p.required, result=gp.verdict, quote=gp.quote or None,
                                      timestamp=gp.timestamp or None, approx=True if gp.timestamp else None,
                                      note=gp.note or None))
    return aggregate_script(c, points, s.order_ok if s else None)


def _gemini_evidence(v: GeminiVerdict) -> Evidence:
    text = v.evidence
    if v.quote:
        text = f'{text} — "{v.quote}"' if text else f'"{v.quote}"'
    source = v.source if v.source and v.source != "none" else "gemini"
    return Evidence(source=source, text=text[:GEMINI_EXCERPT], timestamp=v.timestamp or None,
                    approx=True if v.timestamp else None)


# ---------------------------------------------------------------------------------------------- helpers


def _pieces(ctx: Context, sources: list[str]) -> list[_Piece]:
    out: list[_Piece] = []
    if "caption" in sources and ctx.caption:
        out.append(_Piece("caption", ctx.caption))
    if "transcript" in sources and ctx.transcript:
        out += [_Piece("transcript", s.text, start=s.start, end=s.end) for s in ctx.transcript if s.text.strip()]
    if "ocr" in sources and ctx.ocr and ctx.ocr_enabled:
        out += [_Piece("ocr", o.text, frame_time=o.frame_time) for o in ctx.ocr if o.text.strip()]
    return out


def _media_pieces(ctx: Context) -> list[_Piece]:
    return [p for p in _pieces(ctx, ALL_SOURCES) if p.source != "caption"]


def _checked_media(ctx: Context, sources: list[str]) -> bool:
    """Đã kiểm trên lời nói / chữ trên hình (nguồn khác caption, có dữ liệu, không bị tắt)."""
    return any(s != "caption" and not ctx.skipped(s) and ctx.available(s) for s in sources)


def _missing_sources(ctx: Context, sources: list[str]) -> list[str]:
    """Nguồn được yêu cầu nhưng chưa có (bỏ qua ocr khi OCR tắt; không có video thì transcript là thiếu)."""
    return [s for s in sources if not ctx.skipped(s) and not ctx.available(s)]


def _best_fuzzy(terms: list[str], pieces: list[_Piece]) -> tuple[float, _Piece | None, str | None]:
    best, best_piece, best_term = 0.0, None, None
    for term in terms:
        t = strip_accents(norm(term))
        if len(t) < MIN_FUZZY_LEN:
            continue
        for p in pieces:
            score = fuzz.partial_ratio(t, strip_accents(norm(p.text)))
            if score > best:
                best, best_piece, best_term = score, p, term
    return best, best_piece, best_term


def _windows(pieces: list[_Piece]) -> list[_Piece]:
    """Caption → từng câu + cặp câu liền nhau; transcript → từng đoạn + cặp đoạn liền nhau (có timestamp)."""
    out: list[_Piece] = []
    captions = [p for p in pieces if p.source == "caption"]
    for p in captions:
        sentences = [s.strip() for s in re.split(r"[.!?\n;]+", p.text) if len(s.strip()) >= 3]
        out += [_Piece("caption", s) for s in sentences]
        out += [_Piece("caption", a + ". " + b) for a, b in zip(sentences, sentences[1:])]
    seq = [p for p in pieces if p.source != "caption"]
    out += seq
    for a, b in zip(seq, seq[1:]):
        if a.source == b.source == "transcript":
            out.append(_Piece("transcript", a.text + " " + b.text, start=a.start, end=b.end))
    return out[:MAX_WINDOWS]


def _spaceless_hit(value: str, text: str) -> bool:
    """'#quangcao' khớp lời nói 'quảng cáo' (bỏ dấu, bỏ khoảng trắng). Chỉ cho cụm >= 6 ký tự."""
    v = strip_accents(norm(value)).replace(" ", "")
    return len(v) >= 6 and v in strip_accents(norm(text)).replace(" ", "")


def _snip(text: str | None, span: tuple[int, int]) -> str:
    t = norm(text)
    s, e = span
    return t[max(0, s - 40): min(len(t), e + 40)]


def _media_detail(ctx: Context) -> str | None:
    if ctx.media_issue:
        return ctx.media_issue
    if not ctx.video_expected:
        return "không có video_url"
    return None


def _issue_suffix(ctx: Context) -> str:
    d = _media_detail(ctx)
    return f" ({d})" if d else ""


def excerpt(transcript: list[Segment] | None, limit: int = 300) -> str | None:
    if not transcript:
        return None
    return " ".join(s.text.strip() for s in transcript)[:limit]


__all__ = ["Context", "Segment", "OcrItem", "Thresholds", "Embedder", "evaluate", "verdict", "excerpt", "variants",
           "GeminiOutcome", "GeminiVerdict", "GeminiScript", "GeminiPoint", "needs_media", "aggregate_script"]
