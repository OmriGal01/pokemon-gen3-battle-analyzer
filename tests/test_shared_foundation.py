from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.shared.config import AppSettings
from backend.shared.database import JobNotFoundError, SQLiteJobStore
from backend.shared.models import (
    AnalysisJobCreate,
    CoachProviderName,
    JobStatus,
    PipelineStage,
    ReferencePokemon,
    VideoSourceType,
)


def test_app_settings_masks_openrouter_api_key_in_repr() -> None:
    settings = AppSettings(
        _env_file=None,
        openrouter_api_key="sk-or-fake-secret-value",
    )

    assert "sk-or-fake-secret-value" not in repr(settings)
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "sk-or-fake-secret-value"


def test_app_settings_resolves_default_coach_models() -> None:
    settings = AppSettings(_env_file=None, ocr_engine="")  # type: ignore[arg-type]

    assert settings.ocr_engine == "tesseract"
    assert settings.resolve_coach_model(CoachProviderName.NONE) is None
    assert settings.resolve_coach_model(CoachProviderName.OPENROUTER) == settings.openrouter_model
    assert settings.resolve_coach_model(CoachProviderName.OLLAMA) == settings.ollama_model
    assert (
        settings.resolve_coach_model(CoachProviderName.OLLAMA, override="llama3.2:3b")
        == "llama3.2:3b"
    )


def test_job_create_rejects_invalid_excerpt_window() -> None:
    with pytest.raises(ValidationError, match="end_seconds must be greater than start_seconds"):
        AnalysisJobCreate(
            title="Flannery Gym Fight",
            source_type=VideoSourceType.YOUTUBE_URL,
            source_uri="https://example.com/watch?v=demo",
            start_seconds=120.0,
            end_seconds=90.0,
        )


def test_sqlite_job_store_lifecycle_and_artifact_preservation(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "nested" / "jobs.db")
    store.initialize()

    created = store.create_job(
        AnalysisJobCreate(
            title="Lavaridge Gym Excerpt",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri="recordings/emerald_flannery.mp4",
            start_seconds=10.0,
            end_seconds=180.0,
            coach_provider=CoachProviderName.OLLAMA,
            coach_model="qwen2.5:1.5b",
            optional_reference_team=[
                ReferencePokemon(species="Marshtomp", level=28, moves=["Mud Shot", "Water Gun"])
            ],
        ),
        job_id="job-001",
    )

    assert created.job_id == "job-001"
    assert created.status == JobStatus.WAITING
    assert created.stage == PipelineStage.QUEUED_MEDIA
    assert created.optional_reference_team[0].species == "Marshtomp"

    after_media = store.update_job_progress(
        "job-001",
        status=JobStatus.RUNNING,
        stage=PipelineStage.QUEUED_RECOGNIZE,
        progress_percent=35,
        media_manifest_path="workspace/jobs/job-001/media_manifest.json",
    )
    assert after_media.media_manifest_path == "workspace/jobs/job-001/media_manifest.json"
    assert after_media.progress_percent == 35

    after_strategy = store.update_job_progress(
        "job-001",
        status=JobStatus.RUNNING,
        stage=PipelineStage.QUEUED_COACH,
        progress_percent=80,
        transcript_path="workspace/jobs/job-001/transcript.json",
        strategy_result_path="workspace/jobs/job-001/strategy.json",
        transcript_hash="abc123",
    )
    # Earlier artifact paths must stay intact when later stages update progress.
    assert after_strategy.media_manifest_path == "workspace/jobs/job-001/media_manifest.json"
    assert after_strategy.transcript_path == "workspace/jobs/job-001/transcript.json"
    assert after_strategy.strategy_result_path == "workspace/jobs/job-001/strategy.json"
    assert after_strategy.transcript_hash == "abc123"

    listed = store.list_jobs()
    assert len(listed) == 1
    assert listed[0].job_id == "job-001"


def test_sqlite_job_store_raises_when_updating_missing_job(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "jobs.db")
    store.initialize()

    with pytest.raises(JobNotFoundError):
        store.update_job_progress(
            "does-not-exist",
            status=JobStatus.FAILED,
            stage=PipelineStage.FAILED,
            progress_percent=0,
            error_message="boom",
        )


def test_sqlite_coach_cache_roundtrip_and_overwrite(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "jobs.db")
    store.initialize()

    assert (
        store.get_cached_coach_response(
            transcript_hash="hash-1",
            coach_provider=CoachProviderName.OPENROUTER,
            coach_model="google/gemini-2.0-flash-lite-001",
        )
        is None
    )

    store.save_cached_coach_response(
        transcript_hash="hash-1",
        coach_provider=CoachProviderName.OPENROUTER,
        coach_model="google/gemini-2.0-flash-lite-001",
        response_json='{"summary": "First version"}',
    )
    assert (
        store.get_cached_coach_response(
            transcript_hash="hash-1",
            coach_provider=CoachProviderName.OPENROUTER,
            coach_model="google/gemini-2.0-flash-lite-001",
        )
        == '{"summary": "First version"}'
    )

    # A different provider or model with the same transcript must not collide.
    assert (
        store.get_cached_coach_response(
            transcript_hash="hash-1",
            coach_provider=CoachProviderName.OLLAMA,
            coach_model="qwen2.5:1.5b",
        )
        is None
    )

    store.save_cached_coach_response(
        transcript_hash="hash-1",
        coach_provider=CoachProviderName.OPENROUTER,
        coach_model="google/gemini-2.0-flash-lite-001",
        response_json='{"summary": "Updated version"}',
    )
    assert (
        store.get_cached_coach_response(
            transcript_hash="hash-1",
            coach_provider=CoachProviderName.OPENROUTER,
            coach_model="google/gemini-2.0-flash-lite-001",
        )
        == '{"summary": "Updated version"}'
    )
