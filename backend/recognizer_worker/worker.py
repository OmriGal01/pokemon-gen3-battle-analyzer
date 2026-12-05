from __future__ import annotations

import logging
from pathlib import Path

from backend.media_worker.segmentation import MediaManifest
from backend.recognizer_worker.gen3_data import Gen3KnowledgeBase, load_gen3_knowledge_base
from backend.recognizer_worker.ocr import TextRecognizer, create_text_recognizer
from backend.recognizer_worker.strategy import StrategyReport, analyze_battle_strategy
from backend.recognizer_worker.transcript import BattleTranscript, build_battle_transcript
from backend.shared.config import AppSettings
from backend.shared.database import JobNotFoundError, SQLiteJobStore
from backend.shared.models import (
    CoachJobMessage,
    CoachProviderName,
    JobStatus,
    PipelineStage,
    RecognizeJobMessage,
)
from backend.shared.queue import QueuePublisher, RabbitMQClient

logger = logging.getLogger(__name__)


class RecognizerWorker:
    """Consumes `recognize_jobs`, extracts battle transcripts, and runs Gen 3 strategy analysis."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        job_store: SQLiteJobStore,
        publisher: QueuePublisher,
        recognizer: TextRecognizer | None = None,
        knowledge_base: Gen3KnowledgeBase | None = None,
    ) -> None:
        self._settings = settings
        self._job_store = job_store
        self._publisher = publisher
        self._recognizer = recognizer or create_text_recognizer(settings.ocr_engine)
        self._kb = knowledge_base or load_gen3_knowledge_base()

    def process_job(self, message: RecognizeJobMessage) -> tuple[BattleTranscript, StrategyReport]:
        job = self._job_store.get_job(message.job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{message.job_id}' was not found in SQLite")

        job_dir = self._settings.get_job_directory(job.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = job_dir / "transcript.json"
        strategy_path = job_dir / "strategy.json"

        try:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.RUNNING,
                stage=PipelineStage.RECOGNIZING_BATTLES,
                progress_percent=45,
            )

            manifest_path = Path(message.media_manifest_path)
            if not manifest_path.exists():
                raise FileNotFoundError(f"Media manifest not found at '{manifest_path}'")
            manifest = MediaManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

            transcript = build_battle_transcript(
                manifest=manifest,
                recognizer=self._recognizer,
                species_vocabulary=self._kb.species_names,
                move_vocabulary=self._kb.move_names,
            )
            transcript_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.RUNNING,
                stage=PipelineStage.EVALUATING_STRATEGY,
                progress_percent=70,
                transcript_path=str(transcript_path),
                transcript_hash=transcript.transcript_hash,
            )

            strategy_report = analyze_battle_strategy(
                transcript,
                optional_reference_team=job.optional_reference_team,
                kb=self._kb,
            )
            strategy_path.write_text(strategy_report.model_dump_json(indent=2), encoding="utf-8")

            if job.coach_provider == CoachProviderName.NONE:
                self._job_store.update_job_progress(
                    job.job_id,
                    status=JobStatus.FINISHED,
                    stage=PipelineStage.COMPLETED,
                    progress_percent=100,
                    strategy_result_path=str(strategy_path),
                )
            else:
                resolved_model = self._settings.resolve_coach_model(
                    job.coach_provider,
                    override=job.coach_model,
                )
                self._job_store.update_job_progress(
                    job.job_id,
                    status=JobStatus.RUNNING,
                    stage=PipelineStage.QUEUED_COACH,
                    progress_percent=85,
                    strategy_result_path=str(strategy_path),
                    coach_model=resolved_model,
                )
                self._publisher.publish_coach_job(
                    CoachJobMessage(
                        job_id=job.job_id,
                        coach_provider=job.coach_provider,
                        coach_model=resolved_model,
                    )
                )

            return transcript, strategy_report
        except Exception as exc:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.FAILED,
                stage=PipelineStage.FAILED,
                progress_percent=0,
                error_message=str(exc),
            )
            raise


def run_recognizer_worker() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [recognizer-worker] %(levelname)s %(message)s",
    )
    settings = AppSettings()
    job_store = SQLiteJobStore(settings.app_sqlite_path)
    job_store.initialize()
    queue_client = RabbitMQClient(settings)
    worker = RecognizerWorker(settings=settings, job_store=job_store, publisher=queue_client)

    logger.info(
        "Listening for jobs on queue '%s' (OCR engine: %s)",
        settings.rabbitmq_recognize_queue,
        settings.ocr_engine,
    )
    queue_client.consume_queue(
        queue_name=settings.rabbitmq_recognize_queue,
        payload_model=RecognizeJobMessage,
        handler=worker.process_job,
    )


if __name__ == "__main__":
    run_recognizer_worker()
