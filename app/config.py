"""Cấu hình từ biến môi trường. Thiếu / sai thì dừng ngay lúc khởi động."""
from __future__ import annotations

import os
from dataclasses import dataclass

from engine.scoring import EngineConfig

MIN_API_KEY_LENGTH = 32


@dataclass(frozen=True)
class Settings:
    database_url: str
    api_key: str
    fraud_contamination: float
    engine: EngineConfig


def _float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    value = float(raw) if raw else default
    if not lo <= value <= hi:
        raise RuntimeError(f"{name} phải trong [{lo}, {hi}], đang là {value}")
    return value


def load_settings() -> Settings:
    api_key = os.environ.get("AI_API_KEY", "")
    if len(api_key) < MIN_API_KEY_LENGTH:
        raise RuntimeError(f"AI_API_KEY bắt buộc (>= {MIN_API_KEY_LENGTH} ký tự)")
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        user = os.environ.get("POSTGRES_USER", "")
        password = os.environ.get("POSTGRES_PASSWORD", "")
        db = os.environ.get("POSTGRES_DB", "")
        host = os.environ.get("POSTGRES_HOST", "postgres")
        if not (user and password and db):
            raise RuntimeError("Cần DATABASE_URL hoặc POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB")
        from urllib.parse import quote
        database_url = f"postgresql+psycopg://{quote(user)}:{quote(password)}@{host}:5432/{quote(db)}"
    engine = EngineConfig(
        half_life_days=_float("HALF_LIFE_DAYS", 30, 1, 365),
        min_posts=int(_float("MIN_POSTS", 3, 1, 50)),
        fraud_alpha=_float("FRAUD_ALPHA", 0.5, 0, 1),
    )
    return Settings(database_url=database_url, api_key=api_key,
                    fraud_contamination=_float("FRAUD_CONTAMINATION", 0.05, 0.001, 0.5), engine=engine)
