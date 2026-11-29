"""
Nhận yêu cầu duyệt content: chạy ngay tiêu chí kiểm được bằng caption/metadata (không model),
phần cần video / embedding thì xếp hàng cho koc-content-worker.
"""
from __future__ import annotations

from sqlalchemy.engine import Engine

from app import content_db
from app.content_config import ContentSettings
from app.content_schemas import ContentCheckAccepted, ContentCheckRequest, ContentCheckResult
from engine.content.check import Context, evaluate, verdict
from engine.content.models import CriterionResult


class ContentCheckService:

    def __init__(self, engine: Engine, settings: ContentSettings):
        self.engine = engine
        self.settings = settings

    def submit(self, req: ContentCheckRequest) -> ContentCheckAccepted:
        with self.engine.begin() as conn:
            existing = content_db.get_by_submission(conn, req.submission_id)
        if existing:
            return _accepted(existing)

        ctx = Context(caption=req.post.caption, video_expected=req.video_url is not None,
                      ocr_enabled=self.settings.ocr_enabled)
        results = evaluate(req.post, req.checklist, ctx, embedder=None, thresholds=self.settings.thresholds,
                           final=False)
        done = all(r is not None for r in results)
        precheck = [r for r in results if r is not None]
        payload = {"post": req.post.model_dump(mode="json"), "checklist": req.checklist.model_dump(mode="json",
                   by_alias=True), "video_url": req.video_url}
        if done:
            result = {"criteria": [r.model_dump() for r in precheck], "timings_ms": {}, "model_versions": {}}
            status, v = "done", verdict(precheck)
        else:
            result = {"rule_precheck": [r.model_dump() for r in precheck]}
            status, v = "queued", None
        with self.engine.begin() as conn:
            job, _created = content_db.insert_job(conn, req.submission_id, req.campaign_id, req.koc_id,
                                                  req.post.post_id, req.post.platform, payload, status, v, result)
        return _accepted(job)

    def get(self, job_id) -> ContentCheckResult | None:
        with self.engine.begin() as conn:
            job = content_db.get(conn, job_id)
        return None if job is None else to_result(job)


def _accepted(job: dict) -> ContentCheckAccepted:
    r = to_result(job)
    return ContentCheckAccepted(job_id=r.job_id, status=r.status,
                                rule_precheck=r.criteria if r.status == "done" else r.rule_precheck)


def to_result(job: dict) -> ContentCheckResult:
    res = job.get("result") or {}
    return ContentCheckResult(
        job_id=str(job["job_id"]), submission_id=job["submission_id"], status=job["status"],
        verdict=job.get("verdict"),
        criteria=[CriterionResult(**c) for c in res.get("criteria", [])],
        rule_precheck=[CriterionResult(**c) for c in res.get("rule_precheck", [])],
        transcript_excerpt=res.get("transcript_excerpt"), timings_ms=res.get("timings_ms", {}),
        model_versions=res.get("model_versions", {}), engine=res.get("engine"),
        engine_detail=res.get("engine_detail") or {}, summary=res.get("summary"),
        error=job.get("error"), attempts=job.get("attempts") or 0,
        extra={k: v for k, v in res.items() if k in ("duration_sec", "media_issue", "media_kind")})
