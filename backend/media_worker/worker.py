from __future__ import annotations

import logging
from pathlib import Path

import cv2

from backend.media_worker.ingestion import (
    CommandRunner,
    default_command_runner,
    extract_sampled_frames,
    ingest_video_clip,
    probe_video_metadata,
)
from backend.media_worker.segmentation import (
    ClassifiedFrame,
    MediaManifest,
    SceneLabel,
    classify_normalized_frame,
    segment_scene_intervals,
    summarize_scene_durations,
)
from backend.media_worker.viewport import (
    crop_and_normalize_frame,
    detect_viewport_from_paths,
)
from backend.shared.config import AppSettings
from backend.shared.database import JobNotFoundError, SQLiteJobStore
from backend.shared.models import (
    JobStatus,
    MediaJobMessage,
    PipelineStage,
    RecognizeJobMessage,
)
from backend.shared.queue import QueuePublisher, RabbitMQClient

logger = logging.getLogger(__name__)


class MediaWorker:
    """Consumes `media_jobs`, extracts/normalizes GBA frames, and queues recognition."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        job_store: SQLiteJobStore,
        publisher: QueuePublisher,
        command_runner: CommandRunner = default_command_runner,
        sample_fps: float = 2.0,
    ) -> None:
        self._settings = settings
        self._job_store = job_store
        self._publisher = publisher
        self._command_runner = command_runner
        self._sample_fps = sample_fps

    def process_job(self, message: MediaJobMessage) -> MediaManifest:
        job = self._job_store.get_job(message.job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{message.job_id}' was not found in SQLite")

        job_dir = self._settings.get_job_directory(job.job_id)
        raw_frames_dir = job_dir / "raw_frames"
        normalized_frames_dir = job_dir / "normalized_frames"
        manifest_path = job_dir / "media_manifest.json"

        try:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.RUNNING,
                stage=PipelineStage.EXTRACTING_MEDIA,
                progress_percent=10,
            )

            clip_path = ingest_video_clip(
                source_type=job.source_type,
                source_uri=job.source_uri,
                job_dir=job_dir,
                start_seconds=job.start_seconds,
                end_seconds=job.end_seconds,
                command_runner=self._command_runner,
            )
            metadata = probe_video_metadata(clip_path, command_runner=self._command_runner)

            sampled_frames = extract_sampled_frames(
                video_path=clip_path,
                frames_dir=raw_frames_dir,
                sample_fps=self._sample_fps,
                command_runner=self._command_runner,
            )
            viewport = detect_viewport_from_paths([frame.image_path for frame in sampled_frames])

            normalized_frames_dir.mkdir(parents=True, exist_ok=True)
            classified_frames: list[ClassifiedFrame] = []
            for sampled in sampled_frames:
                raw_image = cv2.imread(str(sampled.image_path))
                if raw_image is None:
                    raise RuntimeError(f"Failed to read extracted frame '{sampled.image_path}'")
                normalized = crop_and_normalize_frame(raw_image, viewport)
                normalized_path = normalized_frames_dir / f"norm_{sampled.index:06d}.png"
                cv2.imwrite(str(normalized_path), normalized)

                scene, battle_conf, party_conf = classify_normalized_frame(normalized)
                classified_frames.append(
                    ClassifiedFrame(
                        index=sampled.index,
                        timestamp_seconds=sampled.timestamp_seconds,
                        normalized_image_path=str(normalized_path),
                        scene=scene,
                        battle_confidence=battle_conf,
                        party_menu_confidence=party_conf,
                    )
                )

            battle_intervals = segment_scene_intervals(
                classified_frames,
                target_scene=SceneLabel.BATTLE,
                max_gap_seconds=4.0,
                min_duration_seconds=1.0,
                bridge_scenes=(SceneLabel.BAG_MENU, SceneLabel.PARTY_MENU),
                max_bridge_gap_seconds=30.0,
            )
            party_menu_intervals = segment_scene_intervals(
                classified_frames,
                target_scene=SceneLabel.PARTY_MENU,
                max_gap_seconds=2.0,
                min_duration_seconds=0.5,
            )
            scene_summary = summarize_scene_durations(
                classified_frames,
                sample_fps=self._sample_fps,
            )

            manifest = MediaManifest(
                job_id=job.job_id,
                clip_path=str(clip_path),
                source_width=metadata.width,
                source_height=metadata.height,
                duration_seconds=metadata.duration_seconds,
                source_fps=metadata.fps,
                sample_fps=self._sample_fps,
                viewport=viewport,
                frames=classified_frames,
                battle_intervals=battle_intervals,
                party_menu_intervals=party_menu_intervals,
                scene_summary_seconds=scene_summary,
            )
            manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.RUNNING,
                stage=PipelineStage.QUEUED_RECOGNIZE,
                progress_percent=35,
                media_manifest_path=str(manifest_path),
            )
            self._publisher.publish_recognize_job(
                RecognizeJobMessage(
                    job_id=job.job_id,
                    media_manifest_path=str(manifest_path),
                )
            )
            return manifest
        except Exception as exc:
            self._job_store.update_job_progress(
                job.job_id,
                status=JobStatus.FAILED,
                stage=PipelineStage.FAILED,
                progress_percent=0,
                error_message=str(exc),
            )
            raise


def run_media_worker() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [media-worker] %(levelname)s %(message)s")
    settings = AppSettings()
    job_store = SQLiteJobStore(settings.app_sqlite_path)
    job_store.initialize()
    queue_client = RabbitMQClient(settings)
    worker = MediaWorker(settings=settings, job_store=job_store, publisher=queue_client)

    logger.info("Listening for jobs on queue '%s'", settings.rabbitmq_media_queue)
    queue_client.consume_queue(
        queue_name=settings.rabbitmq_media_queue,
        payload_model=MediaJobMessage,
        handler=worker.process_job,
    )


if __name__ == "__main__":
    run_media_worker()
