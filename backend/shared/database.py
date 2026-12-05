from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from backend.shared.models import (
    AnalysisJobCreate,
    AnalysisJobRecord,
    CoachProviderName,
    JobStatus,
    PipelineStage,
    ReferencePokemon,
    VideoSourceType,
)


class JobNotFoundError(KeyError):
    """Raised when an update targets a job_id that does not exist in SQLite."""


class SQLiteJobStore:
    """SQLite-backed store for job lifecycle tracking and LLM coach response caching."""

    def __init__(self, database_path: Path) -> None:
        self._database_path = Path(database_path)

    @property
    def database_path(self) -> Path:
        return self._database_path

    def _connect(self) -> sqlite3.Connection:
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._database_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        # WAL mode allows the API and multiple local workers to read and write
        # concurrently without tripping immediate database lock errors.
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA busy_timeout=5000;")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    start_seconds REAL,
                    end_seconds REAL,
                    coach_provider TEXT NOT NULL,
                    coach_model TEXT,
                    optional_reference_team_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress_percent INTEGER NOT NULL,
                    error_message TEXT,
                    media_manifest_path TEXT,
                    transcript_path TEXT,
                    strategy_result_path TEXT,
                    coach_result_path TEXT,
                    transcript_hash TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS coach_cache (
                    transcript_hash TEXT NOT NULL,
                    coach_provider TEXT NOT NULL,
                    coach_model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (transcript_hash, coach_provider, coach_model)
                );
                """
            )

    def create_job(
        self,
        job_create: AnalysisJobCreate,
        *,
        job_id: str | None = None,
    ) -> AnalysisJobRecord:
        now = datetime.now(timezone.utc)
        record = AnalysisJobRecord(
            job_id=job_id or uuid4().hex[:12],
            title=job_create.title,
            source_type=job_create.source_type,
            source_uri=job_create.source_uri,
            start_seconds=job_create.start_seconds,
            end_seconds=job_create.end_seconds,
            coach_provider=job_create.coach_provider,
            coach_model=job_create.coach_model,
            optional_reference_team=job_create.optional_reference_team,
            status=JobStatus.WAITING,
            stage=PipelineStage.QUEUED_MEDIA,
            progress_percent=0,
            created_at=now,
            updated_at=now,
        )
        team_json = json.dumps([member.model_dump() for member in record.optional_reference_team])
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, title, source_type, source_uri, start_seconds, end_seconds,
                    coach_provider, coach_model, optional_reference_team_json,
                    status, stage, progress_percent, error_message,
                    media_manifest_path, transcript_path, strategy_result_path,
                    coach_result_path, transcript_hash, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.job_id,
                    record.title,
                    record.source_type.value,
                    record.source_uri,
                    record.start_seconds,
                    record.end_seconds,
                    record.coach_provider.value,
                    record.coach_model,
                    team_json,
                    record.status.value,
                    record.stage.value,
                    record.progress_percent,
                    record.error_message,
                    record.media_manifest_path,
                    record.transcript_path,
                    record.strategy_result_path,
                    record.coach_result_path,
                    record.transcript_hash,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )
        return record

    def get_job(self, job_id: str) -> AnalysisJobRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_jobs(self) -> list[AnalysisJobRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def update_job_progress(
        self,
        job_id: str,
        *,
        status: JobStatus,
        stage: PipelineStage,
        progress_percent: int,
        error_message: str | None = None,
        media_manifest_path: str | None = None,
        transcript_path: str | None = None,
        strategy_result_path: str | None = None,
        coach_result_path: str | None = None,
        transcript_hash: str | None = None,
        coach_provider: CoachProviderName | None = None,
        coach_model: str | None = None,
    ) -> AnalysisJobRecord:
        existing = self.get_job(job_id)
        if existing is None:
            raise JobNotFoundError(f"Job '{job_id}' does not exist")

        updated_at = datetime.now(timezone.utc)
        next_media_manifest = (
            media_manifest_path if media_manifest_path is not None else existing.media_manifest_path
        )
        next_transcript = transcript_path if transcript_path is not None else existing.transcript_path
        next_strategy = (
            strategy_result_path if strategy_result_path is not None else existing.strategy_result_path
        )
        next_coach = coach_result_path if coach_result_path is not None else existing.coach_result_path
        next_hash = transcript_hash if transcript_hash is not None else existing.transcript_hash
        next_provider = coach_provider if coach_provider is not None else existing.coach_provider
        next_model = coach_model if coach_model is not None else existing.coach_model

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = ?,
                    stage = ?,
                    progress_percent = ?,
                    error_message = ?,
                    media_manifest_path = ?,
                    transcript_path = ?,
                    strategy_result_path = ?,
                    coach_result_path = ?,
                    transcript_hash = ?,
                    coach_provider = ?,
                    coach_model = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status.value,
                    stage.value,
                    progress_percent,
                    error_message,
                    next_media_manifest,
                    next_transcript,
                    next_strategy,
                    next_coach,
                    next_hash,
                    next_provider.value,
                    next_model,
                    updated_at.isoformat(),
                    job_id,
                ),
            )
        updated = self.get_job(job_id)
        assert updated is not None
        return updated

    def get_cached_coach_response(
        self,
        *,
        transcript_hash: str,
        coach_provider: CoachProviderName,
        coach_model: str,
    ) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT response_json
                FROM coach_cache
                WHERE transcript_hash = ? AND coach_provider = ? AND coach_model = ?
                """,
                (transcript_hash, coach_provider.value, coach_model),
            ).fetchone()
        return None if row is None else str(row["response_json"])

    def save_cached_coach_response(
        self,
        *,
        transcript_hash: str,
        coach_provider: CoachProviderName,
        coach_model: str,
        response_json: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO coach_cache (
                    transcript_hash, coach_provider, coach_model, response_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(transcript_hash, coach_provider, coach_model)
                DO UPDATE SET response_json = excluded.response_json, created_at = excluded.created_at
                """,
                (transcript_hash, coach_provider.value, coach_model, response_json, now),
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AnalysisJobRecord:
        raw_team = json.loads(row["optional_reference_team_json"])
        reference_team = [ReferencePokemon.model_validate(item) for item in raw_team]
        return AnalysisJobRecord(
            job_id=row["job_id"],
            title=row["title"],
            source_type=VideoSourceType(row["source_type"]),
            source_uri=row["source_uri"],
            start_seconds=row["start_seconds"],
            end_seconds=row["end_seconds"],
            coach_provider=CoachProviderName(row["coach_provider"]),
            coach_model=row["coach_model"],
            optional_reference_team=reference_team,
            status=JobStatus(row["status"]),
            stage=PipelineStage(row["stage"]),
            progress_percent=row["progress_percent"],
            error_message=row["error_message"],
            media_manifest_path=row["media_manifest_path"],
            transcript_path=row["transcript_path"],
            strategy_result_path=row["strategy_result_path"],
            coach_result_path=row["coach_result_path"],
            transcript_hash=row["transcript_hash"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
