"""
Chuẩn hoá văn bản để so khớp tiêu chí: NFC, lowercase, gộp khoảng trắng, bỏ ký tự điều khiển,
và biến thể BỎ DẤU (KOC hay viết không dấu; ASR/OCR hay sai dấu). đ -> d.
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_HASHTAG = re.compile(r"#([\w]+)", re.UNICODE)
_MENTION = re.compile(r"@([\w.]+)", re.UNICODE)
_URL = re.compile(r"https?://[^\s<>\"']+|(?<![@\w])(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s<>\"']*)?", re.IGNORECASE)


def norm(text: str | None) -> str:
    """NFC + lowercase + bỏ ký tự điều khiển + gộp khoảng trắng."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", text)
    t = "".join(" " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in t)
    return _WS.sub(" ", t).strip().lower()


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (giữ chữ gốc): 'Đẹp' -> 'dep'. Đầu vào nên đã qua norm()."""
    t = text.replace("đ", "d").replace("Đ", "D")
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", t)


def variants(text: str | None) -> tuple[str, str]:
    """(có dấu, bỏ dấu) đã chuẩn hoá."""
    n = norm(text)
    return n, strip_accents(n)


def tag_key(tag: str | None) -> str:
    """Hashtag / mention để so: bỏ #/@, bỏ dấu, lowercase. '#BrandX' -> 'brandx'."""
    return strip_accents(norm(tag)).lstrip("#@").strip()


def hashtags_in(text: str | None) -> list[str]:
    return [tag_key(m) for m in _HASHTAG.findall(norm(text))]


def mentions_in(text: str | None) -> list[str]:
    return [tag_key(m) for m in _MENTION.findall(norm(text))]


def urls_in(text: str | None) -> list[str]:
    return _URL.findall(text or "")


def find_phrase(phrase: str, text: str) -> tuple[int, int] | None:
    """
    Tìm cụm từ nguyên từ (không khớp giữa chữ) trong text, so cả có dấu và bỏ dấu.
    Trả (start, end) trên chuỗi đã chuẩn hoá, hoặc None.
    """
    p_acc, p_bare = variants(phrase)
    if not p_acc:
        return None
    t_acc, t_bare = variants(text)
    for p, t in ((p_acc, t_acc), (p_bare, t_bare)):
        m = re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", t)
        if m:
            return m.start(), m.end()
    return None
