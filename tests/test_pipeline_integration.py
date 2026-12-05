from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import httpx
import numpy as np

from backend.coach_worker.providers import create_coach_provider
from backend.coach_worker.worker import CoachWorker
from backend.media_worker.segmentation import (
    BATTLE_BOTTOM_LEFT_ROI,
    BATTLE_BOTTOM_RIGHT_ROI,
    ENEMY_HP_BAR_ROI,
    ENEMY_HUD_CARD_ROI,
    PLAYER_HP_BAR_ROI,
    PLAYER_HUD_CARD_ROI,
)
from backend.media_worker.viewport import CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH
from backend.media_worker.worker import MediaWorker
from backend.recognizer_worker.strategy import FindingCategory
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
from tests.test_transcript import SequenceStubRecognizer, _draw_battle_frame


def _embed_in_white_bezel(gba_frame: np.ndarray) -> np.ndarray:
    """Embed a 480x320 GBA screen inside a 640x320 frame with static white Pokeball-style sidebars."""
    canvas = np.full((320, 640, 3), (242, 242, 242), dtype=np.uint8)
    canvas[:, 76:80] = (20, 20, 20)
    canvas[:, 560:564] = (20, 20, 20)
    canvas[:, 80:560] = gba_frame
    return canvas


def _draw_overworld_npc_speech() -> np.ndarray:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (215, 225, 230), dtype=np.uint8)
    x1, y1, x2, y2 = BATTLE_BOTTOM_LEFT_ROI
    frame[y1:y2, x1:x2] = (248, 248, 248)
    rx1, ry1, rx2, ry2 = BATTLE_BOTTOM_RIGHT_ROI
    frame[ry1:ry2, rx1:rx2] = (248, 248, 248)
    return frame


def _draw_emerald_teal_battle(dialogue_marker: str, player_hp: float, enemy_hp: float) -> np.ndarray:
    frame = _draw_battle_frame(
        dialogue_marker=dialogue_marker,
        player_hp=player_hp,
        enemy_hp=enemy_hp,
    )
    # Use authentic Emerald teal BGR (~[161, 157, 105]) in the battle dialogue panel.
    for x1, y1, x2, y2 in (BATTLE_BOTTOM_LEFT_ROI, BATTLE_BOTTOM_RIGHT_ROI):
        frame[y1:y2, x1:x2] = (161, 157, 105)
    # Re-draw white text marker on top of the Emerald teal box.
    cv2.putText(
        frame,
        dialogue_marker,
        (BATTLE_BOTTOM_LEFT_ROI[0] + 16, BATTLE_BOTTOM_LEFT_ROI[1] + 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (248, 248, 248),
        2,
    )
    return frame


@dataclass
class InMemoryPipelineBroker:
    media_queue: list[MediaJobMessage] = field(default_factory=list)
    recognize_queue: list[RecognizeJobMessage] = field(default_factory=list)
    coach_queue: list[CoachJobMessage] = field(default_factory=list)

    def publish_media_job(self, message: MediaJobMessage) -> None:
        self.media_queue.append(message)

    def publish_recognize_job(self, message: RecognizeJobMessage) -> None:
        self.recognize_queue.append(message)

    def publish_coach_job(self, message: CoachJobMessage) -> None:
        self.coach_queue.append(message)


def test_full_three_worker_pipeline_with_real_world_regressions_and_zero_paid_calls(
    tmp_path: Path,
) -> None:
    settings = AppSettings(
        _env_file=None,
        app_workspace_dir=tmp_path / "workspace",
        app_sqlite_path=tmp_path / "workspace" / "jobs.db",
        ollama_model="qwen2.5:1.5b",
    )
    store = SQLiteJobStore(settings.app_sqlite_path)
    store.initialize()
    broker = InMemoryPipelineBroker()

    source_video = tmp_path / "emerald_clip.mp4"
    source_video.write_bytes(b"fake-mp4")

    store.create_job(
        AnalysisJobCreate(
            title="Integration Regression Battle",
            source_type=VideoSourceType.LOCAL_FILE,
            source_uri=str(source_video),
            coach_provider=CoachProviderName.OLLAMA,
        ),
        job_id="job-int-1",
    )

    # Sequence includes: overworld NPC white speech box (must be ignored), then 1 Emerald teal
    # battle with 5 stabilized dialogue states covering every bug spotted on real Clip #1.
    frame_sequence = [
        _embed_in_white_bezel(_draw_overworld_npc_speech()),
        _embed_in_white_bezel(_draw_overworld_npc_speech()),
        _embed_in_white_bezel(_draw_emerald_teal_battle("LOUDRED USED UPROAR!", player_hp=1.0, enemy_hp=1.0)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("LOUDRED USED UPROAR!", player_hp=1.0, enemy_hp=1.0)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("FOE SLUGMA MISSED!", player_hp=1.0, enemy_hp=0.6)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("FOE SLUGMA MISSED!", player_hp=1.0, enemy_hp=0.6)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("TORKOAL BODY SLAM!", player_hp=0.14, enemy_hp=0.5)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("TORKOAL BODY SLAM!", player_hp=0.14, enemy_hp=0.5)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("BRELOOM MACH PUNCH!", player_hp=0.85, enemy_hp=0.5)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("BRELOOM MACH PUNCH!", player_hp=0.85, enemy_hp=0.5)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("MY POKEMON CONFUSED", player_hp=0.85, enemy_hp=0.0)),
        _embed_in_white_bezel(_draw_emerald_teal_battle("MY POKEMON CONFUSED", player_hp=0.85, enemy_hp=0.0)),
    ]

    def stub_media_commands(command: list[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "ffprobe":
            payload = {
                "streams": [
                    {"codec_type": "video", "width": 640, "height": 320, "avg_frame_rate": "30/1"}
                ],
                "format": {"duration": "6.0"},
            }
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")
        if command[0] == "ffmpeg":
            out_dir = Path(command[-1]).parent
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, img in enumerate(frame_sequence, start=1):
                cv2.imwrite(str(out_dir / f"frame_{idx:06d}.png"), img)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {command}")

    # Stage 1: MediaWorker
    media_worker = MediaWorker(
        settings=settings,
        job_store=store,
        publisher=broker,
        command_runner=stub_media_commands,
        sample_fps=2.0,
    )
    manifest = media_worker.process_job(MediaJobMessage(job_id="job-int-1"))

    assert manifest.viewport.matches_gba_aspect is True
    assert manifest.viewport.x == 80 and manifest.viewport.width == 480
    assert len(manifest.battle_intervals) == 1
    assert manifest.scene_summary_seconds["overworld"] == 1.0
    assert len(broker.recognize_queue) == 1

    # Stage 2: RecognizerWorker (real Gen3KnowledgeBase + real StrategyEngine, stubbed OCR)
    stub_ocr = SequenceStubRecognizer(
        {
            "nameplate": [
                "LOUDRED Lv27",
                "SLUGMA Lv24",
                "LOUDRED Lv27",
                "SLUGMA Lv24",
                "LOUDRED Lv27",
                "SLUGMA Lv24",
                "LOUDRED Lv27",
                "TORKOAL Lv29",
                "BRELOOM Lv26",
                "TORKOAL Lv29",
                "BRELOOM Lv26",
                "TORKOAL Lv29",
            ],
            "dialogue": [
                "LOUDRED Used UPROAR!",
                "Foe SLUGMA's attack missed!",
                "TORKOAL Foe Used BOOY SLAM!",
                "BRELOOM used MACH PUNCH!",
                "If I don't, my POKEMON will be confused!",
            ],
        }
    )
    recognizer_worker = RecognizerWorker(
        settings=settings,
        job_store=store,
        publisher=broker,
        recognizer=stub_ocr,
    )
    transcript, strategy = recognizer_worker.process_job(broker.recognize_queue.pop(0))

    # Regression checks for every real-world bug caught on Clip #1:
    observed_names = [m.species for m in transcript.observed_party]
    assert "Torkoal" not in observed_names  # Reordered "TORKOAL Foe" must stay opponent!
    assert "Loudred" in observed_names and "Breloom" in observed_names

    events = transcript.battles[0].events
    assert events[0].move_name == "Uproar"  # Not mis-matched to "Roar"!
    assert events[1].actor_side.value == "opponent"  # Foe Slugma's miss belongs to opponent!
    assert events[2].actor_side.value == "opponent"
    assert events[2].move_name == "Body Slam"  # Not partial-matched to "Slam"!
    assert events[4].event_type.value == "other"  # Trainer defeat quote is NOT a status event!

    assert strategy.rng_audit.opponent_misses == 1
    assert strategy.rng_audit.player_misses == 0
    assert strategy.rng_audit.statuses_inflicted_on_player == 0
    finding_categories = {f.category for f in strategy.battles[0].findings}
    assert FindingCategory.SUBOPTIMAL_MATCHUP in finding_categories
    assert FindingCategory.CLOSE_CALL in finding_categories
    assert len(broker.coach_queue) == 1

    # Stage 3: CoachWorker with mocked Ollama HTTP transport (zero network/paid API calls!)
    llm_calls = {"count": 0}

    def mock_ollama_handler(_request: httpx.Request) -> httpx.Response:
        llm_calls["count"] += 1
        first_finding_ts = strategy.battles[0].findings[0].timestamp_seconds
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "summary": "Good Loudred opening, but Breloom took a risky Fire matchup.",
                                "takeaways": [
                                    {
                                        "timestamp_seconds": first_finding_ts,
                                        "advice": "Avoid staying in red HP or unfavorable Fire matchups.",
                                    }
                                ],
                                "next_battle_tip": "Bring a Water resist for Torkoal.",
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=payload)

    mock_http = httpx.Client(transport=httpx.MockTransport(mock_ollama_handler))
    coach_worker = CoachWorker(
        settings=settings,
        job_store=store,
        provider_factory=lambda provider, cfg, model: create_coach_provider(
            provider,
            cfg,
            model_override=model,
            http_client=mock_http,
        ),
    )
    coach_report = coach_worker.process_job(broker.coach_queue.pop(0))

    assert coach_report is not None
    assert coach_report.cached is False
    assert len(coach_report.takeaways) == 1
    assert coach_report.rejected_takeaways == []
    assert llm_calls["count"] == 1

    final_job = store.get_job("job-int-1")
    assert final_job is not None
    assert final_job.status == JobStatus.FINISHED
    assert final_job.stage == PipelineStage.COMPLETED
    assert final_job.progress_percent == 100
