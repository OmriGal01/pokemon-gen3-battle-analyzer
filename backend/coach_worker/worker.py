from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from backend.coach_worker.providers import (
    CoachProvider,
    CoachProviderError,
    CoachReport,
    create_coach_provider,
)
from backend.recognizer_worker.strategy import StrategyReport
from backend.shared.config import AppSettings
from backend.shared.database import JobNotFoundError, SQLiteJobStore
from backend.shared.models import (
    CoachJobMessage,
    CoachProviderName,
    JobStatus,
    PipelineStage,
)
from backend.shared.queue import RabbitMQClient

logger = logging.getLogger(__name__)

CoachProviderFactory = Callable[[CoachProviderName, AppSettings, str | None], CoachProvider]


def _default_provider_factory(
    provider: CoachProviderName,
    settings: AppSettings,
    model_override: str | None,
) -> CoachProvider:
    return create_coach_provider(provider, settings, model_override=model_override)


class CoachWorker:
    """Consumes `coach_jobs`, reuses cached LLM responses when possible, and writes `coach.json`."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        job_store: SQLiteJobStore,
        provider_factory: CoachProviderFactory = _default_provider_factory,
    ) -> None:
        self._settings = settings
        self._job_store = job_store
        self._provider_factory = provider_factory

    def process_job(self, message: CoachJobMessage) -> CoachReport | None:
        job = self._job_store.get_job(message.job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{message.job_id}' was not found in SQLite")

        provider_name = message.coach_provider
        if provider_name == CoachProviderName.NONE:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.FINISHED,
                stage=PipelineStage.COMPLETED,
                progress_percent=100,
                coach_provider=CoachProviderName.NONE,
            )
            return None

        resolved_model = self._settings.resolve_coach_model(
            provider_name,
            override=message.coach_model or job.coach_model,
        )
        if resolved_model is None:
            raise CoachProviderError(f"No model resolved for coach provider '{provider_name.value}'")

        job_dir = self._settings.get_job_directory(job.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        coach_path = job_dir / "coach.json"

        try:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.RUNNING,
                stage=PipelineStage.GENERATING_COACH,
                progress_percent=90,
                coach_provider=provider_name,
                coach_model=resolved_model,
            )

            if not job.strategy_result_path:
                raise FileNotFoundError(f"Job '{job.job_id}' has no deterministic strategy report yet")
            strategy_path = Path(job.strategy_result_path)
            if not strategy_path.exists():
                raise FileNotFoundError(f"Strategy report not found at '{strategy_path}'")

            strategy_report = StrategyReport.model_validate_json(
                strategy_path.read_text(encoding="utf-8")
            )
            transcript_hash = job.transcript_hash or strategy_report.transcript_hash

            cached_json = self._job_store.get_cached_coach_response(
                transcript_hash=transcript_hash,
                coach_provider=provider_name,
                coach_model=resolved_model,
            )
            if cached_json is not None:
                logger.info(
                    "Coach cache hit for job=%s provider=%s model=%s",
                    job.job_id,
                    provider_name.value,
                    resolved_model,
                )
                cached_report = CoachReport.model_validate_json(cached_json)
                coach_report = cached_report.model_copy(
                    update={"job_id": job.job_id, "cached": True}
                )
            else:
                coach_provider = self._provider_factory(
                    provider_name,
                    self._settings,
                    resolved_model,
                )
                coach_report = coach_provider.generate_coaching(strategy_report)
                self._job_store.save_cached_coach_response(
                    transcript_hash=transcript_hash,
                    coach_provider=provider_name,
                    coach_model=resolved_model,
                    response_json=coach_report.model_dump_json(),
                )

            coach_path.write_text(coach_report.model_dump_json(indent=2), encoding="utf-8")
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.FINISHED,
                stage=PipelineStage.COMPLETED,
                progress_percent=100,
                coach_result_path=str(coach_path),
                coach_provider=provider_name,
                coach_model=resolved_model,
            )
            return coach_report
        except Exception as exc:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.FAILED,
                stage=PipelineStage.FAILED,
                progress_percent=85,
                error_message=str(exc),
            )
            raise


def run_coach_worker() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [coach-worker] %(levelname)s %(message)s",
    )
    settings = AppSettings()
    job_store = SQLiteJobStore(settings.app_sqlite_path)
    job_store.initialize()
    queue_client = RabbitMQClient(settings)
    worker = CoachWorker(settings=settings, job_store=job_store)

    logger.info("Listening for jobs on queue '%s'", settings.rabbitmq_coach_queue)
    queue_client.consume_queue(
        queue_name=settings.rabbitmq_coach_queue,
        payload_model=CoachJobMessage,
        handler=worker.process_job,
    )


if __name__ == "__main__":
    run_coach_worker()
