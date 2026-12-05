from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class JobStatus(StrEnum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


class PipelineStage(StrEnum):
    QUEUED_MEDIA = "queued_media"
    EXTRACTING_MEDIA = "extracting_media"
    QUEUED_RECOGNIZE = "queued_recognize"
    RECOGNIZING_BATTLES = "recognizing_battles"
    EVALUATING_STRATEGY = "evaluating_strategy"
    QUEUED_COACH = "queued_coach"
    GENERATING_COACH = "generating_coach"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoSourceType(StrEnum):
    LOCAL_FILE = "local_file"
    YOUTUBE_URL = "youtube_url"


class CoachProviderName(StrEnum):
    NONE = "none"
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"


OcrEngineName = Literal["rapidocr", "tesseract"]


class ReferencePokemon(BaseModel):
    """Optional user-supplied party entry used only as supplementary switch context."""

    species: str = Field(min_length=1, max_length=64)
    level: int | None = Field(default=None, ge=1, le=100)
    moves: list[str] = Field(default_factory=list, max_length=4)


class AnalysisJobCreate(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    source_type: VideoSourceType
    source_uri: str = Field(min_length=1)
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, gt=0.0)
    coach_provider: CoachProviderName = CoachProviderName.NONE
    coach_model: str | None = None
    optional_reference_team: list[ReferencePokemon] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def validate_excerpt_window(self) -> AnalysisJobCreate:
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds <= self.start_seconds
        ):
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class AnalysisJobRecord(BaseModel):
    job_id: str
    title: str
    source_type: VideoSourceType
    source_uri: str
    start_seconds: float | None = None
    end_seconds: float | None = None
    coach_provider: CoachProviderName = CoachProviderName.NONE
    coach_model: str | None = None
    optional_reference_team: list[ReferencePokemon] = Field(default_factory=list)
    status: JobStatus = JobStatus.WAITING
    stage: PipelineStage = PipelineStage.QUEUED_MEDIA
    progress_percent: int = Field(default=0, ge=0, le=100)
    error_message: str | None = None
    media_manifest_path: str | None = None
    transcript_path: str | None = None
    strategy_result_path: str | None = None
    coach_result_path: str | None = None
    transcript_hash: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MediaJobMessage(BaseModel):
    """Payload published to `media_jobs` when a video is submitted."""

    job_id: str


class RecognizeJobMessage(BaseModel):
    """Payload published to `recognize_jobs` once media extraction completes."""

    job_id: str
    media_manifest_path: str


class CoachJobMessage(BaseModel):
    """Payload published to `coach_jobs` for optional LLM coaching generation."""

    job_id: str
    coach_provider: CoachProviderName
    coach_model: str | None = None
