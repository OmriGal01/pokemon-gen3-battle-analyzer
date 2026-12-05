from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.shared.config import AppSettings
from backend.shared.database import SQLiteJobStore
from backend.shared.models import (
    CoachJobMessage,
    CoachProviderName,
    JobStatus,
    MediaJobMessage,
    PipelineStage,
    RecognizeJobMessage,
)
from tests.test_coach_providers import _make_sample_strategy_report


@dataclass
class FakePublisher:
    media_messages: list[MediaJobMessage] = field(default_factory=list)
    recognize_messages: list[RecognizeJobMessage] = field(default_factory=list)
    coach_messages: list[CoachJobMessage] = field(default_factory=list)

    def publish_media_job(self, message: MediaJobMessage) -> None:
        self.media_messages.append(message)

    def publish_recognize_job(self, message: RecognizeJobMessage) -> None:
        self.recognize_messages.append(message)

    def publish_coach_job(self, message: CoachJobMessage) -> None:
        self.coach_messages.append(message)


def _build_test_client(tmp_path: Path) -> tuple[TestClient, SQLiteJobStore, FakePublisher, AppSettings]:
    settings = AppSettings(
        _env_file=None,
        app_workspace_dir=tmp_path / "workspace",
        app_sqlite_path=tmp_path / "workspace" / "jobs.db",
        openrouter_api_key="sk-or-super-secret",
    )
    store = SQLiteJobStore(settings.app_sqlite_path)
    store.initialize()
    publisher = FakePublisher()
    app = create_app(settings=settings, job_store=store, publisher=publisher)
    return TestClient(app), store, publisher, settings


def test_health_and_config_never_expose_api_key(tmp_path: Path) -> None:
    client, _store, _pub, _settings = _build_test_client(tmp_path)

    assert client.get("/api/health").json() == {"status": "ok"}

    config_resp = client.get("/api/config")
    assert config_resp.status_code == 200
    payload = config_resp.json()
    assert payload["openrouter_configured"] is True
    assert "sk-or-super-secret" not in config_resp.text


def test_submit_url_job_enqueues_media_job_and_rejects_bad_inputs(tmp_path: Path) -> None:
    client, _store, publisher, _settings = _build_test_client(tmp_path)

    resp = client.post(
        "/api/jobs/url",
        json={
            "title": "Emerald Flannery Run",
            "url": "https://www.youtube.com/watch?v=demo123",
            "start_seconds": 30.0,
            "end_seconds": 180.0,
            "coach_provider": "ollama",
            "optional_reference_team": [{"species": "Marshtomp", "level": 28}],
        },
    )
    assert resp.status_code == 202
    job = resp.json()
    assert job["status"] == "waiting"
    assert job["stage"] == "queued_media"
    assert len(publisher.media_messages) == 1
    assert publisher.media_messages[0].job_id == job["job_id"]

    bad_url = client.post("/api/jobs/url", json={"title": "Bad", "url": "ftp://invalid"})
    assert bad_url.status_code == 400

    bad_window = client.post(
        "/api/jobs/url",
        json={
            "title": "Bad Window",
            "url": "https://example.com/v",
            "start_seconds": 100.0,
            "end_seconds": 50.0,
        },
    )
    assert bad_window.status_code == 400


def test_submit_upload_job_saves_file_and_rejects_unsupported_extension(tmp_path: Path) -> None:
    client, _store, publisher, _settings = _build_test_client(tmp_path)

    resp = client.post(
        "/api/jobs/upload",
        data={
            "title": "Local Gym Clip",
            "coach_provider": "none",
            "optional_reference_team_json": json.dumps([{"species": "Breloom", "level": 26}]),
        },
        files={"file": ("gym_clip.mp4", b"fake-mp4-content", "video/mp4")},
    )
    assert resp.status_code == 202
    job = resp.json()
    assert Path(job["source_uri"]).exists()
    assert len(publisher.media_messages) == 1

    bad_ext = client.post(
        "/api/jobs/upload",
        data={"title": "Text File"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400


def test_job_detail_rerun_coach_video_stream_and_frame_security(tmp_path: Path) -> None:
    client, store, publisher, settings = _build_test_client(tmp_path)

    created = client.post(
        "/api/jobs/url",
        json={"title": "Winona Gym", "url": "https://example.com/winona"},
    ).json()
    job_id = created["job_id"]

    # Rerunning coach before strategy exists returns 409 Conflict.
    too_early = client.post(f"/api/jobs/{job_id}/coach", json={"coach_provider": "ollama"})
    assert too_early.status_code == 409

    # Seed finished artifacts on disk as workers would.
    job_dir = settings.get_job_directory(job_id)
    frames_dir = job_dir / "normalized_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "source_clip.mp4").write_bytes(b"mp4-stream-bytes")
    evidence_frame = frames_dir / "norm_000010.png"
    evidence_frame.write_bytes(b"\x89PNG\r\n\x1a\n")

    strategy = _make_sample_strategy_report().model_copy(update={"job_id": job_id})
    strategy.battles[0].findings[0].evidence_frame_path = str(evidence_frame)
    strategy_path = job_dir / "strategy.json"
    strategy_path.write_text(strategy.model_dump_json(), encoding="utf-8")

    store.update_job_progress(
        job_id,
        status=JobStatus.FINISHED,
        stage=PipelineStage.COMPLETED,
        progress_percent=100,
        strategy_result_path=str(strategy_path),
        transcript_hash=strategy.transcript_hash,
    )

    detail = client.get(f"/api/jobs/{job_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["video_url"] == f"/api/jobs/{job_id}/video"
    assert body["strategy"]["mvp_species"] == "Marshtomp"
    assert (
        body["strategy"]["battles"][0]["findings"][0]["evidence_frame_url"]
        == f"/api/jobs/{job_id}/frames/norm_000010.png"
    )

    # Video and valid frame stream properly.
    assert client.get(f"/api/jobs/{job_id}/video").content == b"mp4-stream-bytes"
    assert client.get(f"/api/jobs/{job_id}/frames/norm_000010.png").status_code == 200
    # Path traversal or non-PNG filenames are rejected.
    assert client.get(f"/api/jobs/{job_id}/frames/secret.txt").status_code == 400

    # Re-running LLM coach queues only CoachJobMessage without re-queuing media!
    rerun = client.post(
        f"/api/jobs/{job_id}/coach",
        json={"coach_provider": "openrouter", "coach_model": "google/gemini-2.0-flash-lite-001"},
    )
    assert rerun.status_code == 202
    assert len(publisher.coach_messages) == 1
    assert publisher.coach_messages[0].coach_provider == CoachProviderName.OPENROUTER
    assert len(publisher.media_messages) == 1
