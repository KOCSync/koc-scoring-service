"""
OCR chữ trên hình — TẮT ở giai đoạn 1 (CONTENT_OCR_ENABLED=false).

Spec yêu cầu chỉ bật khi đã test giữ được dấu tiếng Việt. RapidOCR / PaddleOCR mặc định dùng model
Trung/Anh, chưa kiểm trên chữ tiếng Việt có dấu → chưa đưa vào image. Khi tắt, nguồn "ocr" của tiêu chí
được bỏ qua (không làm tiêu chí thành uncertain). Khi chọn được thư viện: cài vào requirements, cài đặt
class dưới đây, bật CONTENT_OCR_ENABLED=true.
"""
from __future__ import annotations

from pathlib import Path

from engine.content.check import OcrItem


class OcrReader:  # pragma: no cover - chưa dùng ở giai đoạn 1

    version = "disabled"

    def __init__(self) -> None:
        raise RuntimeError("OCR chưa được tích hợp — đặt CONTENT_OCR_ENABLED=false")

    def read(self, frames: list[tuple[float, Path]]) -> list[OcrItem]:
        raise NotImplementedError


def dedupe(items: list[OcrItem]) -> list[OcrItem]:
    """Bỏ chữ trùng giữa các frame liên tiếp (vd logo / phụ đề đứng yên)."""
    out: list[OcrItem] = []
    for it in items:
        if not out or out[-1].text.strip().lower() != it.text.strip().lower():
            out.append(it)
    return out
