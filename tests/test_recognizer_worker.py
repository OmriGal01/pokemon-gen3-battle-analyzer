from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from backend.recognizer_worker.worker import RecognizerWorker
from backend.shared.config import AppSettings
from backend.shared.database import SQLiteJobStore
from backend.shared.models import (
    AnalysisJobCreate,
    CoachJobMessage,
    CoachProviderName,
    JobStatus,
    MediaJobMessage,
    PipelineStage,
    RecognizeJobMessage,
    VideoSourceType,
)
from tests.test_transcript import SequenceStubRecognizer, _write_manifest_fixture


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


def _make_stub_ocr() -> SequenceStubRecognizer:
    return SequenceStubRecognizer(
        {
            "party": ["MARSHTOMP Lv28", "BRELOOM Lv26", "", "", "", ""],
            "nameplate": [
                "MARSHTOMP Lv28",
                "TORKOAL Lv29",
                "MARSHTOMP Lv28",
                "TORKOAL Lv29",
                "MARSHTOMP Lv28",
                "TORKOAL Lv29",
            ],
            "dialogue": [
                "MARSHTOMP used MUD SHOT!",
                "It's super effective!",
            ],
        }
    )


def test_recognizer_worker_completes_immediately_when_coach_disabled(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,
        app_workspace_dir=tmp_path / "workspace",
        app_sqlite_path=tmp_path / "workspace" / "jobs.db",
    )
    store = SQLiteJobStore(settings.app_sqlite_path)
    store.initialize()
    publisher = FakePublisher()

    store.create_job(
        AnalysisJobCreate(
            title="Deterministic Only Fight",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri="demo.mp4",
            coach_provider=CoachProviderName.NONE,
        ),
        job_id="job-rec-none",
    )

    manifest = _write_manifest_fixture(tmp_path / "fixtures", "job-rec-none")
    manifest_path = settings.get_job_directory("job-rec-none") / "media_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")

    worker = RecognizerWorker(
        settings=settings,
        job_store=store,
        publisher=publisher,
        recognizer=_make_stub_ocr(),
    )

    transcript, strategy = worker.process_job(
        RecognizeJobMessage(job_id="job-rec-none", media_manifest_path=str(manifest_path))
    )

    assert len(transcript.battles) == 1
    assert strategy.mvp_species == "Marshtomp"
    assert publisher.coach_messages == []

    job = store.get_job("job-rec-none")
    assert job is not None
    assert job.status == JobStatus.FINISHED
    assert job.stage == PipelineStage.COMPLETED
    assert job.progress_percent == 100
    assert job.transcript_path is not None and Path(job.transcript_path).exists()
    assert job.strategy_result_path is not None and Path(job.strategy_result_path).exists()


def test_recognizer_worker_queues_coach_job_when_llm_provider_enabled(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,
        app_workspace_dir=tmp_path / "workspace",
        app_sqlite_path=tmp_path / "workspace" / "jobs.db",
    )
    store = SQLiteJobStore(settings.app_sqlite_path)
    store.initialize()
    publisher = FakePublisher()

    store.create_job(
        AnalysisJobCreate(
            title="Ollama Coached Fight",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri="demo.mp4",
            coach_provider=CoachProviderName.OLLAMA,
        ),
        job_id="job-rec-ollama",
    )

    manifest = _write_manifest_fixture(tmp_path / "fixtures", "job-rec-ollama")
    manifest_path = settings.get_job_directory("job-rec-ollama") / "media_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")

    worker = RecognizerWorker(
        settings=settings,
        job_store=store,
        publisher=publisher,
        recognizer=_make_stub_ocr(),
    )

    worker.process_job(
        RecognizeJobMessage(job_id="job-rec-ollama", media_manifest_path=str(manifest_path))
    )

    job = store.get_job("job-rec-ollama")
    assert job is not None
    assert job.status == JobStatus.RUNNING
    assert job.stage == PipelineStage.QUEUED_COACH
    assert job.progress_percent == 85
    assert job.transcript_hash is not None

    assert len(publisher.coach_messages) == 1
    assert publisher.coach_messages[0].job_id == "job-rec-ollama"
    assert publisher.coach_messages[0].coach_provider == CoachProviderName.OLLAMA
    assert publisher.coach_messages[0].coach_model == settings.ollama_model


def test_recognizer_worker_marks_job_failed_when_manifest_missing(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,
        app_workspace_dir=tmp_path / "workspace",
        app_sqlite_path=tmp_path / "workspace" / "jobs.db",
    )
    store = SQLiteJobStore(settings.app_sqlite_path)
    store.initialize()
    publisher = FakePublisher()

    store.create_job(
        AnalysisJobCreate(
            title="Broken Manifest Job",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri="demo.mp4",
        ),
        job_id="job-rec-fail",
    )

    worker = RecognizerWorker(
        settings=settings,
        job_store=store,
        publisher=publisher,
        recognizer=_make_stub_ocr(),
    )

    with pytest.raises(FileNotFoundError):
        worker.process_job(
            RecognizeJobMessage(
                job_id="job-rec-fail",
                media_manifest_path=str(tmp_path / "missing_manifest.json"),
            )
        )

    job = store.get_job("job-rec-fail")
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert job.stage == PipelineStage.FAILED
    assert job.error_message is not None
    assert publisher.coach_messages == []
