"""
koc-scoring-service — API chấm điểm KOC (chạy trên VPS AI, sau Caddy HTTPS).

  GET  /health                 không cần key
  POST /api/v1/ingest/posts    content-service đẩy daily snapshot + caption
  POST /api/v1/ingest/orders   content-service đẩy tổng đơn theo mã của KOC
  POST /api/v1/score           campaign-service hỏi điểm KOC cho chiến dịch
  POST /api/v1/content/check   duyệt bài đăng KOC theo checklist (202, xếp hàng cho worker nếu cần video)
  GET  /api/v1/content/check/{job_id}
Mọi /api/* cần header X-Api-Key = AI_API_KEY.
"""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

import sqlalchemy as sa
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from uuid import UUID

from app import content_db  # noqa: F401  (đăng ký bảng content_jobs vào metadata trước create_all)
from app import db
from app.config import Settings, load_settings
from app.content_config import ContentSettings, load_content_settings
from app.content_schemas import ContentCheckAccepted, ContentCheckRequest, ContentCheckResult
from app.content_service import ContentCheckService
from app.schemas import (IngestOrdersRequest, IngestPostsRequest, IngestResponse, ScoreRequest,
                         ScoreResponse)
from app.service import ScoringService

log = logging.getLogger("koc_scoring")


def create_app(settings: Settings | None = None, content_settings: ContentSettings | None = None) -> FastAPI:
    settings = settings or load_settings()
    content_settings = content_settings or load_content_settings()
    engine = db.create_engine(settings.database_url)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        db.init_schema(engine)
        yield
        engine.dispose()

    app = FastAPI(title="koc-scoring-service", version="1.0.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    service = ScoringService(engine, settings.engine, settings.fraud_contamination)
    content = ContentCheckService(engine, content_settings)
    expected = settings.api_key.encode("utf-8")

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if x_api_key is None or not hmac.compare_digest(x_api_key.encode("utf-8"), expected):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid api key")

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.exception("Lỗi không mong đợi: %s", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.get("/health")
    def health():
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
        return {"status": "ok"}

    @app.post("/api/v1/ingest/posts", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
    def ingest_posts(body: IngestPostsRequest):
        return IngestResponse(accepted=service.ingest_posts(body))

    @app.post("/api/v1/ingest/orders", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
    def ingest_orders(body: IngestOrdersRequest):
        return IngestResponse(accepted=service.ingest_orders(body))

    @app.post("/api/v1/score", response_model=ScoreResponse, response_model_by_alias=True,
              dependencies=[Depends(require_api_key)])
    def score(body: ScoreRequest):
        return ScoreResponse(scores=service.score(body))

    @app.post("/api/v1/content/check", status_code=202, response_model=ContentCheckAccepted,
              dependencies=[Depends(require_api_key)])
    def content_check(body: ContentCheckRequest):
        return content.submit(body)

    @app.get("/api/v1/content/check/{job_id}", response_model=ContentCheckResult,
             dependencies=[Depends(require_api_key)])
    def content_check_result(job_id: UUID):
        r = content.get(job_id)
        if r is None:
            raise HTTPException(status_code=404, detail="job not found")
        return r

    return app


def app_factory() -> FastAPI:  # uvicorn --factory app.main:app_factory
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app()
