from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.media_worker.segmentation import (
    BAG_DESCRIPTION_BOX_ROI,
    BAG_LIST_PANEL_ROI,
    BATTLE_BOTTOM_LEFT_ROI,
    BATTLE_BOTTOM_RIGHT_ROI,
    ENEMY_HP_BAR_ROI,
    ENEMY_HUD_CARD_ROI,
    PARTY_MAIN_AREA_ROI,
    PARTY_PROMPT_BAR_ROI,
    PLAYER_HP_BAR_ROI,
    PLAYER_HUD_CARD_ROI,
    ClassifiedFrame,
    SceneLabel,
    classify_normalized_frame,
    segment_scene_intervals,
)
from backend.media_worker.viewport import CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH
from backend.media_worker.worker import MediaWorker
from backend.shared.config import AppSettings
from backend.shared.database import SQLiteJobStore
from backend.shared.models import (
    AnalysisJobCreate,
    CoachJobMessage,
    JobStatus,
    MediaJobMessage,
    PipelineStage,
    RecognizeJobMessage,
    VideoSourceType,
)


def _fill_roi(canvas: np.ndarray, roi: tuple[int, int, int, int], bgr: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = roi
    canvas[y1:y2, x1:x2] = bgr


def _make_synthetic_battle_frame() -> np.ndarray:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (170, 215, 195), dtype=np.uint8)
    _fill_roi(frame, ENEMY_HUD_CARD_ROI, (216, 248, 248))
    _fill_roi(frame, PLAYER_HUD_CARD_ROI, (216, 248, 248))
    _fill_roi(frame, ENEMY_HP_BAR_ROI, (80, 220, 70))
    _fill_roi(frame, PLAYER_HP_BAR_ROI, (80, 220, 70))
    _fill_roi(frame, BATTLE_BOTTOM_LEFT_ROI, (105, 82, 42))
    _fill_roi(frame, BATTLE_BOTTOM_RIGHT_ROI, (105, 82, 42))
    return frame


def _make_synthetic_party_menu_frame() -> np.ndarray:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (140, 130, 45), dtype=np.uint8)
    _fill_roi(frame, PARTY_MAIN_AREA_ROI, (150, 145, 50))
    _fill_roi(frame, PARTY_PROMPT_BAR_ROI, (245, 245, 245))
    return frame


def _make_synthetic_overworld_frame() -> np.ndarray:
    # Green grass tiles + dirt path, no battle panels or party menu backdrop.
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (90, 175, 100), dtype=np.uint8)
    frame[100:220, 180:300] = (120, 165, 195)
    return frame


def _embed_in_16_by_9_pillarbox(gba_frame: np.ndarray) -> np.ndarray:
    # 480x320 embedded centered in 640x320 with 80px black sidebars.
    canvas = np.zeros((320, 640, 3), dtype=np.uint8)
    canvas[:, 80:560] = gba_frame
    return canvas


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


def test_classify_normalized_frame_distinguishes_battle_party_and_overworld() -> None:
    battle_scene, battle_conf, _ = classify_normalized_frame(_make_synthetic_battle_frame())
    party_scene, _, party_conf = classify_normalized_frame(_make_synthetic_party_menu_frame())
    overworld_scene, ow_battle_conf, ow_party_conf = classify_normalized_frame(
        _make_synthetic_overworld_frame()
    )

    assert battle_scene == SceneLabel.BATTLE
    assert battle_conf >= 0.8
    assert party_scene == SceneLabel.PARTY_MENU
    assert party_conf >= 0.9
    assert overworld_scene == SceneLabel.OVERWORLD
    assert ow_battle_conf < 0.6
    assert ow_party_conf < 0.7


def test_classify_normalized_frame_recognizes_emerald_teal_and_rejects_overworld_text_box() -> None:
    emerald_battle = _make_synthetic_battle_frame()
    _fill_roi(emerald_battle, BATTLE_BOTTOM_LEFT_ROI, (161, 157, 105))
    _fill_roi(emerald_battle, BATTLE_BOTTOM_RIGHT_ROI, (248, 248, 248))
    scene, conf, _ = classify_normalized_frame(emerald_battle)
    assert scene == SceneLabel.BATTLE
    assert conf >= 0.85

    # Overworld white NPC speech box with bright floor but NO HP bars must stay OVERWORLD.
    overworld_speech = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (225, 235, 240), dtype=np.uint8)
    _fill_roi(overworld_speech, BATTLE_BOTTOM_LEFT_ROI, (248, 248, 248))
    _fill_roi(overworld_speech, BATTLE_BOTTOM_RIGHT_ROI, (248, 248, 248))
    ow_scene, ow_conf, _ = classify_normalized_frame(overworld_speech)
    assert ow_scene == SceneLabel.OVERWORLD
    assert ow_conf < 0.6


def test_classify_normalized_frame_detects_emerald_party_and_bag_menus_and_bridges_battle() -> None:
    # Emerald Party Menu: olive-green stripes + sky-blue party cards + white prompt box.
    emerald_party = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (88, 175, 165), dtype=np.uint8)
    _fill_roi(emerald_party, (180, 30, 450, 140), (200, 145, 70))
    _fill_roi(emerald_party, PARTY_PROMPT_BAR_ROI, (248, 248, 248))
    party_scene, _, _ = classify_normalized_frame(emerald_party)
    assert party_scene == SceneLabel.PARTY_MENU

    # Gen 3 Bag Screen: large cream item list on right + white description box on bottom-left.
    bag_screen = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (220, 120, 190), dtype=np.uint8)
    _fill_roi(bag_screen, BAG_LIST_PANEL_ROI, (216, 248, 248))
    _fill_roi(bag_screen, BAG_DESCRIPTION_BOX_ROI, (248, 248, 248))
    bag_scene, _, _ = classify_normalized_frame(bag_screen)
    assert bag_scene == SceneLabel.BAG_MENU

    # Black fade-to-black screen between Battle <-> Bag <-> Party is classified as TRANSITION.
    fade_frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), 10, dtype=np.uint8)
    fade_scene, _, _ = classify_normalized_frame(fade_frame)
    assert fade_scene == SceneLabel.TRANSITION

    # Opening Bag -> Party Menu surrounded by black fades for 9s mid-battle must stay ONE
    # continuous battle, whereas 10s of genuine OVERWORLD walking must split into TWO battles.
    frames = [
        ClassifiedFrame(index=0, timestamp_seconds=0.0, normalized_image_path="f0.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        ClassifiedFrame(index=1, timestamp_seconds=1.0, normalized_image_path="f1.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        ClassifiedFrame(index=2, timestamp_seconds=2.0, normalized_image_path="f2.png", scene=SceneLabel.TRANSITION, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=3, timestamp_seconds=3.0, normalized_image_path="f3.png", scene=SceneLabel.BAG_MENU, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=4, timestamp_seconds=4.5, normalized_image_path="f4.png", scene=SceneLabel.TRANSITION, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=5, timestamp_seconds=5.5, normalized_image_path="f5.png", scene=SceneLabel.OVERWORLD, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=6, timestamp_seconds=7.0, normalized_image_path="f6.png", scene=SceneLabel.PARTY_MENU, battle_confidence=0.0, party_menu_confidence=0.9),
        ClassifiedFrame(index=7, timestamp_seconds=8.5, normalized_image_path="f7.png", scene=SceneLabel.TRANSITION, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=8, timestamp_seconds=10.0, normalized_image_path="f8.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        ClassifiedFrame(index=9, timestamp_seconds=11.0, normalized_image_path="f9.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        # Genuine 10s overworld walk between two separate battles
        ClassifiedFrame(index=10, timestamp_seconds=15.0, normalized_image_path="f10.png", scene=SceneLabel.OVERWORLD, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=11, timestamp_seconds=18.0, normalized_image_path="f11.png", scene=SceneLabel.OVERWORLD, battle_confidence=0.0, party_menu_confidence=0.0),
        ClassifiedFrame(index=12, timestamp_seconds=22.0, normalized_image_path="f12.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        ClassifiedFrame(index=13, timestamp_seconds=23.0, normalized_image_path="f13.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
    ]
    intervals = segment_scene_intervals(
        frames,
        target_scene=SceneLabel.BATTLE,
        max_gap_seconds=4.0,
        bridge_scenes=(SceneLabel.BAG_MENU, SceneLabel.PARTY_MENU),
        max_bridge_gap_seconds=30.0,
    )
    assert len(intervals) == 2
    assert (intervals[0].start_seconds, intervals[0].end_seconds) == (0.0, 11.0)
    assert (intervals[1].start_seconds, intervals[1].end_seconds) == (22.0, 23.0)


def test_segment_scene_intervals_bridges_brief_animation_flash_mid_battle() -> None:
    frames = [
        ClassifiedFrame(index=0, timestamp_seconds=0.0, normalized_image_path="f0.png", scene=SceneLabel.OVERWORLD, battle_confidence=0.1, party_menu_confidence=0.0),
        ClassifiedFrame(index=1, timestamp_seconds=0.5, normalized_image_path="f1.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        ClassifiedFrame(index=2, timestamp_seconds=1.0, normalized_image_path="f2.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        # Brief 1-second attack flash causes one frame to look non-battle.
        ClassifiedFrame(index=3, timestamp_seconds=1.5, normalized_image_path="f3.png", scene=SceneLabel.OVERWORLD, battle_confidence=0.2, party_menu_confidence=0.0),
        ClassifiedFrame(index=4, timestamp_seconds=2.0, normalized_image_path="f4.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        # Long gap (>4s) separates a second distinct battle.
        ClassifiedFrame(index=5, timestamp_seconds=9.0, normalized_image_path="f5.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
        ClassifiedFrame(index=6, timestamp_seconds=10.0, normalized_image_path="f6.png", scene=SceneLabel.BATTLE, battle_confidence=0.9, party_menu_confidence=0.0),
    ]

    intervals = segment_scene_intervals(frames, target_scene=SceneLabel.BATTLE, max_gap_seconds=4.0)

    assert len(intervals) == 2
    assert intervals[0].start_seconds == 0.5
    assert intervals[0].end_seconds == 2.0
    assert intervals[0].frame_indices == [1, 2, 3, 4]
    assert intervals[1].start_seconds == 9.0
    assert intervals[1].end_seconds == 10.0


def test_media_worker_processes_job_writes_manifest_and_publishes_recognize_job(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,
        app_workspace_dir=tmp_path / "workspace",
        app_sqlite_path=tmp_path / "workspace" / "jobs.db",
    )
    store = SQLiteJobStore(settings.app_sqlite_path)
    store.initialize()
    publisher = FakePublisher()

    source_video = tmp_path / "recording.mp4"
    source_video.write_bytes(b"fake-mp4")
    store.create_job(
        AnalysisJobCreate(
            title="Test Gym Recording",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri=str(source_video),
        ),
        job_id="job-media-1",
    )

    synthetic_sequence = [
        _embed_in_16_by_9_pillarbox(_make_synthetic_overworld_frame()),
        _embed_in_16_by_9_pillarbox(_make_synthetic_party_menu_frame()),
        _embed_in_16_by_9_pillarbox(_make_synthetic_party_menu_frame()),
        _embed_in_16_by_9_pillarbox(_make_synthetic_battle_frame()),
        _embed_in_16_by_9_pillarbox(_make_synthetic_battle_frame()),
        _embed_in_16_by_9_pillarbox(_make_synthetic_battle_frame()),
    ]

    def stub_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "ffprobe":
            payload = {
                "streams": [
                    {"codec_type": "video", "width": 640, "height": 320, "avg_frame_rate": "30/1"}
                ],
                "format": {"duration": "3.0"},
            }
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

        if command[0] == "ffmpeg":
            output_pattern = Path(command[-1])
            output_pattern.parent.mkdir(parents=True, exist_ok=True)
            for idx, frame in enumerate(synthetic_sequence, start=1):
                cv2.imwrite(str(output_pattern.parent / f"frame_{idx:06d}.png"), frame)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        raise AssertionError(f"Unexpected command: {command}")

    worker = MediaWorker(
        settings=settings,
        job_store=store,
        publisher=publisher,
        command_runner=stub_runner,
        sample_fps=2.0,
    )

    manifest = worker.process_job(MediaJobMessage(job_id="job-media-1"))

    assert manifest.viewport.x == 80
    assert manifest.viewport.width == 480
    assert manifest.viewport.matches_gba_aspect is True
    assert len(manifest.battle_intervals) == 1
    assert len(manifest.party_menu_intervals) == 1
    assert manifest.scene_summary_seconds["battle"] == 1.5
    assert manifest.scene_summary_seconds["party_menu"] == 1.0
    assert manifest.scene_summary_seconds["overworld"] == 0.5

    updated_job = store.get_job("job-media-1")
    assert updated_job is not None
    assert updated_job.status == JobStatus.RUNNING
    assert updated_job.stage == PipelineStage.QUEUED_RECOGNIZE
    assert updated_job.media_manifest_path is not None
    assert Path(updated_job.media_manifest_path).exists()

    assert len(publisher.recognize_messages) == 1
    assert publisher.recognize_messages[0].job_id == "job-media-1"


def test_media_worker_marks_job_failed_when_ingestion_fails(tmp_path: Path) -> None:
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
            title="Missing File Job",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri=str(tmp_path / "missing.mp4"),
        ),
        job_id="job-media-fail",
    )

    worker = MediaWorker(settings=settings, job_store=store, publisher=publisher)

    with pytest.raises(Exception, match="does not exist"):
        worker.process_job(MediaJobMessage(job_id="job-media-fail"))

    failed_job = store.get_job("job-media-fail")
    assert failed_job is not None
    assert failed_job.status == JobStatus.FAILED
    assert failed_job.stage == PipelineStage.FAILED
    assert failed_job.error_message is not None
    assert publisher.recognize_messages == []
