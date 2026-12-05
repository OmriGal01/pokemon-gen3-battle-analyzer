from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from backend.media_worker.ingestion import SUPPORTED_VIDEO_EXTENSIONS
from backend.shared.config import AppSettings
from backend.shared.database import SQLiteJobStore
from backend.shared.models import (
    AnalysisJobCreate,
    AnalysisJobRecord,
    CoachJobMessage,
    CoachProviderName,
    JobStatus,
    MediaJobMessage,
    PipelineStage,
    ReferencePokemon,
    VideoSourceType,
)
from backend.shared.queue import QueuePublisher, RabbitMQClient


class UrlJobRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    url: str = Field(min_length=1)
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, gt=0.0)
    coach_provider: CoachProviderName = CoachProviderName.NONE
    coach_model: str | None = None
    optional_reference_team: list[ReferencePokemon] = Field(default_factory=list, max_length=6)


class CoachRerunRequest(BaseModel):
    coach_provider: CoachProviderName
    coach_model: str | None = None


class JobListItem(BaseModel):
    job: AnalysisJobRecord
    overall_risk_rating: str | None = None
    mvp_species: str | None = None
    battle_count: int | None = None


class JobDetailResponse(BaseModel):
    job: AnalysisJobRecord
    video_url: str | None = None
    media_summary: dict[str, Any] | None = None
    transcript: dict[str, Any] | None = None
    strategy: dict[str, Any] | None = None
    coach: dict[str, Any] | None = None


def _read_json_if_exists(path_str: str | None) -> dict[str, Any] | None:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.exists() or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_http_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Video URL must start with http:// or https://",
        )


def _rewrite_evidence_urls(job_id: str, strategy: dict[str, Any] | None) -> dict[str, Any] | None:
    """Attach browser-safe `/api/jobs/{job_id}/frames/<name>` URLs to findings."""
    if strategy is None:
        return None
    for battle in strategy.get("battles", []):
        for finding in battle.get("findings", []):
            raw_path = finding.get("evidence_frame_path")
            if raw_path:
                filename = Path(str(raw_path)).name
                finding["evidence_frame_url"] = f"/api/jobs/{job_id}/frames/{filename}"
    return strategy


def create_app(
    *,
    settings: AppSettings | None = None,
    job_store: SQLiteJobStore | None = None,
    publisher: QueuePublisher | None = None,
) -> FastAPI:
    active_settings = settings or AppSettings()
    active_store = job_store or SQLiteJobStore(active_settings.app_sqlite_path)
    active_store.initialize()
    active_publisher: QueuePublisher = publisher or RabbitMQClient(active_settings)

    app = FastAPI(
        title="Pokémon Gen 3 Game Analyzer API",
        version="0.1.0",
        description="Video-only Pokémon Ruby/Sapphire/Emerald battle analyzer backend.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "null",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        has_openrouter_key = (
            active_settings.openrouter_api_key is not None
            and bool(active_settings.openrouter_api_key.get_secret_value().strip())
        )
        return {
            "ocr_engine": active_settings.ocr_engine,
            "default_coach_provider": active_settings.default_coach_provider.value,
            "openrouter_configured": has_openrouter_key,
            "openrouter_default_model": active_settings.openrouter_model,
            "ollama_default_model": active_settings.ollama_model,
            "supported_video_extensions": sorted(SUPPORTED_VIDEO_EXTENSIONS),
        }

    @app.post("/api/jobs/url", response_model=AnalysisJobRecord, status_code=status.HTTP_202_ACCEPTED)
    def submit_url_job(payload: UrlJobRequest) -> AnalysisJobRecord:
        _validate_http_url(payload.url)
        try:
            job_create = AnalysisJobCreate(
                title=payload.title,
                source_type=VideoSourceType.YOUTUBE_URL,
                source_uri=payload.url,
                start_seconds=payload.start_seconds,
                end_seconds=payload.end_seconds,
                coach_provider=payload.coach_provider,
                coach_model=payload.coach_model,
                optional_reference_team=payload.optional_reference_team,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        record = active_store.create_job(job_create)
        active_publisher.publish_media_job(MediaJobMessage(job_id=record.job_id))
        return record

    @app.post("/api/jobs/upload", response_model=AnalysisJobRecord, status_code=status.HTTP_202_ACCEPTED)
    def submit_upload_job(
        file: UploadFile = File(...),
        title: str = Form(...),
        start_seconds: float | None = Form(default=None),
        end_seconds: float | None = Form(default=None),
        coach_provider: CoachProviderName = Form(default=CoachProviderName.NONE),
        coach_model: str | None = Form(default=None),
        optional_reference_team_json: str = Form(default="[]"),
    ) -> AnalysisJobRecord:
        original_name = Path(file.filename or "upload.mp4").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported video format '{suffix}'. Supported formats: {supported}",
            )

        try:
            raw_team = json.loads(optional_reference_team_json or "[]")
            reference_team = [ReferencePokemon.model_validate(item) for item in raw_team]
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid optional_reference_team_json: {exc}",
            ) from exc

        uploads_dir = active_settings.app_workspace_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        saved_path = uploads_dir / f"{uuid4().hex[:12]}{suffix}"
        with saved_path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)

        try:
            job_create = AnalysisJobCreate(
                title=title.strip() or original_name,
                source_type=VideoSourceType.LOCAL_FILE,
                source_uri=str(saved_path),
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                coach_provider=coach_provider,
                coach_model=coach_model or None,
                optional_reference_team=reference_team,
            )
        except ValidationError as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        record = active_store.create_job(job_create)
        active_publisher.publish_media_job(MediaJobMessage(job_id=record.job_id))
        return record

    @app.get("/api/jobs", response_model=list[JobListItem])
    def list_jobs() -> list[JobListItem]:
        items: list[JobListItem] = []
        for record in active_store.list_jobs():
            strategy = _read_json_if_exists(record.strategy_result_path)
            items.append(
                JobListItem(
                    job=record,
                    overall_risk_rating=strategy.get("overall_risk_rating") if strategy else None,
                    mvp_species=strategy.get("mvp_species") if strategy else None,
                    battle_count=len(strategy.get("battles", [])) if strategy else None,
                )
            )
        return items

    @app.get("/api/jobs/{job_id}", response_model=JobDetailResponse)
    def get_job_detail(job_id: str) -> JobDetailResponse:
        record = active_store.get_job(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

        manifest = _read_json_if_exists(record.media_manifest_path)
        media_summary: dict[str, Any] | None = None
        if manifest is not None:
            media_summary = {
                "duration_seconds": manifest.get("duration_seconds"),
                "source_width": manifest.get("source_width"),
                "source_height": manifest.get("source_height"),
                "viewport": manifest.get("viewport"),
                "battle_interval_count": len(manifest.get("battle_intervals", [])),
                "party_menu_interval_count": len(manifest.get("party_menu_intervals", [])),
                "scene_summary_seconds": manifest.get("scene_summary_seconds", {}),
            }

        clip_path = active_settings.get_job_directory(job_id) / "source_clip.mp4"
        video_url = f"/api/jobs/{job_id}/video" if clip_path.exists() else None

        transcript = _read_json_if_exists(record.transcript_path)
        strategy = _rewrite_evidence_urls(job_id, _read_json_if_exists(record.strategy_result_path))
        coach = _read_json_if_exists(record.coach_result_path)

        return JobDetailResponse(
            job=record,
            video_url=video_url,
            media_summary=media_summary,
            transcript=transcript,
            strategy=strategy,
            coach=coach,
        )

    @app.post("/api/jobs/{job_id}/coach", response_model=AnalysisJobRecord, status_code=status.HTTP_202_ACCEPTED)
    def rerun_coach(job_id: str, payload: CoachRerunRequest) -> AnalysisJobRecord:
        record = active_store.get_job(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        if not record.strategy_result_path or not Path(record.strategy_result_path).exists():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Deterministic strategy analysis must finish before running the LLM coach",
            )

        if payload.coach_provider == CoachProviderName.NONE:
            return active_store.update_job_progress(
                job_id,
                status=JobStatus.FINISHED,
                stage=PipelineStage.COMPLETED,
                progress_percent=100,
                coach_provider=CoachProviderName.NONE,
                coach_model=None,
            )

        resolved_model = active_settings.resolve_coach_model(
            payload.coach_provider,
            override=payload.coach_model,
        )
        updated = active_store.update_job_progress(
            job_id,
            status=JobStatus.RUNNING,
            stage=PipelineStage.QUEUED_COACH,
            progress_percent=85,
            coach_provider=payload.coach_provider,
            coach_model=resolved_model,
        )
        active_publisher.publish_coach_job(
            CoachJobMessage(
                job_id=job_id,
                coach_provider=payload.coach_provider,
                coach_model=resolved_model,
            )
        )
        return updated

    @app.get("/api/jobs/{job_id}/video")
    def stream_job_video(job_id: str) -> FileResponse:
        clip_path = active_settings.get_job_directory(job_id) / "source_clip.mp4"
        if not clip_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video clip not ready")
        return FileResponse(path=clip_path, media_type="video/mp4", filename=f"{job_id}.mp4")

    @app.get("/api/jobs/{job_id}/frames/{filename}")
    def get_evidence_frame(job_id: str, filename: str) -> FileResponse:
        # Reject path separators or non-PNG names so callers cannot read arbitrary host files.
        if Path(filename).name != filename or not filename.lower().endswith(".png"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid frame name")
        frame_path = active_settings.get_job_directory(job_id) / "normalized_frames" / filename
        if not frame_path.exists() or not frame_path.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frame not found")
        return FileResponse(path=frame_path, media_type="image/png")

    return app


def run_api() -> None:
    uvicorn.run(
        "backend.api.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run_api()
