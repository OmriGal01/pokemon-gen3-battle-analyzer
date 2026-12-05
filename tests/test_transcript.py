from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.media_worker.segmentation import (
    ENEMY_HP_BAR_ROI,
    ENEMY_HUD_CARD_ROI,
    PLAYER_HP_BAR_ROI,
    PLAYER_HUD_CARD_ROI,
    ClassifiedFrame,
    MediaManifest,
    SceneInterval,
    SceneLabel,
)
from backend.media_worker.viewport import CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, ViewportBox
from backend.recognizer_worker.ocr import OcrResult
from backend.recognizer_worker.transcript import (
    ActorSide,
    BattleEventType,
    HpSnapshot,
    build_battle_transcript,
    parse_battle_dialogue_event,
    smooth_hp_timeline,
)
from backend.recognizer_worker.visual_extractors import (
    BATTLE_DIALOGUE_ROI,
    ENEMY_NAMEPLATE_ROI,
    PARTY_SLOT_ROIS,
    PLAYER_NAMEPLATE_ROI,
    HpBarColor,
)

SPECIES = ("Marshtomp", "Breloom", "Swellow", "Numel", "Torkoal")
MOVES = ("Mud Shot", "Water Gun", "Mach Punch", "Overheat")


def test_parse_battle_dialogue_event_handles_core_gen3_messages() -> None:
    player_move = parse_battle_dialogue_event(
        raw_text="MARSHT0MP used MUD SH0T!",
        timestamp_seconds=12.5,
        ocr_confidence=0.94,
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
        active_player_species="Marshtomp",
        active_opponent_species="Numel",
    )
    assert player_move is not None
    assert player_move.event_type == BattleEventType.MOVE_USED
    assert player_move.actor_side == ActorSide.PLAYER
    assert player_move.actor_species == "Marshtomp"
    assert player_move.target_species == "Numel"
    assert player_move.move_name == "Mud Shot"

    effective = parse_battle_dialogue_event(
        raw_text="It's super effective!",
        timestamp_seconds=13.5,
        ocr_confidence=0.98,
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
        active_player_species="Marshtomp",
        active_opponent_species="Numel",
        last_move_actor_side=ActorSide.PLAYER,
    )
    assert effective is not None
    assert effective.event_type == BattleEventType.SUPER_EFFECTIVE
    assert effective.actor_side == ActorSide.PLAYER
    assert effective.actor_species == "Marshtomp"

    foe_move = parse_battle_dialogue_event(
        raw_text="Foe's TORKOAL used OVERHEAT!",
        timestamp_seconds=25.0,
        ocr_confidence=0.92,
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
        active_player_species="Breloom",
        active_opponent_species="Torkoal",
    )
    assert foe_move is not None
    assert foe_move.actor_side == ActorSide.OPPONENT
    assert foe_move.actor_species == "Torkoal"
    assert foe_move.move_name == "Overheat"

    heal = parse_battle_dialogue_event(
        raw_text="MAY used HYPER POTION!",
        timestamp_seconds=31.0,
        ocr_confidence=0.91,
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
        active_player_species="Marshtomp",
    )
    assert heal is not None
    assert heal.event_type == BattleEventType.HEAL_ITEM
    assert heal.actor_side == ActorSide.PLAYER
    assert heal.item_name == "Hyper Potion"

    faint = parse_battle_dialogue_event(
        raw_text="BRELOOM fainted!",
        timestamp_seconds=40.0,
        ocr_confidence=0.95,
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
    )
    assert faint is not None
    assert faint.event_type == BattleEventType.FAINTED
    assert faint.actor_side == ActorSide.PLAYER
    assert faint.actor_species == "Breloom"

    crit = parse_battle_dialogue_event(
        raw_text="A critical hit!",
        timestamp_seconds=26.0,
        ocr_confidence=0.96,
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
        last_move_actor_side=ActorSide.OPPONENT,
        active_opponent_species="Torkoal",
        active_player_species="Marshtomp",
    )
    assert crit is not None
    assert crit.event_type == BattleEventType.CRITICAL_HIT
    assert crit.actor_side == ActorSide.OPPONENT


def _draw_battle_frame(
    *,
    dialogue_marker: str,
    player_hp: float,
    enemy_hp: float,
    player_plate_marker: str = "P1",
    enemy_plate_marker: str = "E1",
) -> np.ndarray:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (120, 150, 130), dtype=np.uint8)

    # Cream cards and HP bars
    px1, py1, px2, py2 = PLAYER_HUD_CARD_ROI
    frame[py1:py2, px1:px2] = (216, 248, 248)
    ex1, ey1, ex2, ey2 = ENEMY_HUD_CARD_ROI
    frame[ey1:ey2, ex1:ex2] = (216, 248, 248)

    for (bx1, by1, bx2, by2), fill in ((PLAYER_HP_BAR_ROI, player_hp), (ENEMY_HP_BAR_ROI, enemy_hp)):
        frame[by1:by2, bx1:bx2] = (70, 75, 70)
        filled_w = int(round((bx2 - bx1) * fill))
        if filled_w > 0:
            color = (70, 225, 70) if fill > 0.5 else ((40, 210, 235) if fill > 0.2 else (45, 55, 235))
            frame[by1:by2, bx1 : bx1 + filled_w] = color

    # Draw distinct text shapes in nameplates & dialogue box so stability detector detects changes.
    pnx1, pny1, _, _ = PLAYER_NAMEPLATE_ROI
    cv2.putText(frame, player_plate_marker, (pnx1 + 8, pny1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (45, 45, 45), 2)
    enx1, eny1, _, _ = ENEMY_NAMEPLATE_ROI
    cv2.putText(frame, enemy_plate_marker, (enx1 + 8, eny1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (45, 45, 45), 2)

    dx1, dy1, dx2, dy2 = BATTLE_DIALOGUE_ROI
    frame[dy1:dy2, dx1:dx2] = (105, 82, 42)
    if dialogue_marker:
        cv2.putText(frame, dialogue_marker, (dx1 + 16, dy1 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (248, 248, 248), 2)
    return frame


def _draw_party_frame() -> np.ndarray:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (150, 145, 50), dtype=np.uint8)
    for idx, (x1, y1, x2, y2) in enumerate(PARTY_SLOT_ROIS[:2]):
        frame[y1:y2, x1:x2] = (230, 245, 245)
        cv2.putText(frame, f"SLOT{idx}", (x1 + 10, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 2)
    return frame


class SequenceStubRecognizer:
    """Maps preprocessed ROI shapes & call counts to deterministic OCR strings."""

    def __init__(self, responses_by_shape_bucket: dict[str, list[str]]) -> None:
        self._responses = {key: list(values) for key, values in responses_by_shape_bucket.items()}

    @property
    def engine_name(self) -> str:
        return "stub-ocr"

    def recognize(self, image: np.ndarray) -> OcrResult:
        height, width = image.shape[:2]
        # Dialogue ROI is much wider (~1320px at 3x) than nameplate/party ROIs (~570-840px).
        if width > 1000:
            bucket = "dialogue"
        elif height > 120:
            bucket = "party"
        else:
            bucket = "nameplate"

        queue = self._responses.get(bucket, [])
        text = queue.pop(0) if queue else ""
        return OcrResult(text=text, confidence=0.95 if text else 0.0, engine=self.engine_name)


def _write_manifest_fixture(tmp_path: Path, job_id: str) -> MediaManifest:
    frames_dir = tmp_path / job_id
    frames_dir.mkdir(parents=True, exist_ok=True)

    images = [
        (SceneLabel.PARTY_MENU, _draw_party_frame()),
        (SceneLabel.BATTLE, _draw_battle_frame(dialogue_marker="MUD SHOT", player_hp=1.0, enemy_hp=1.0)),
        (SceneLabel.BATTLE, _draw_battle_frame(dialogue_marker="MUD SHOT", player_hp=1.0, enemy_hp=1.0)),
        (SceneLabel.BATTLE, _draw_battle_frame(dialogue_marker="SUPER EFF", player_hp=1.0, enemy_hp=0.15)),
        (SceneLabel.BATTLE, _draw_battle_frame(dialogue_marker="SUPER EFF", player_hp=1.0, enemy_hp=0.15)),
    ]

    classified: list[ClassifiedFrame] = []
    for idx, (scene, img) in enumerate(images):
        path = frames_dir / f"norm_{idx:06d}.png"
        cv2.imwrite(str(path), img)
        classified.append(
            ClassifiedFrame(
                index=idx,
                timestamp_seconds=idx * 0.5,
                normalized_image_path=str(path),
                scene=scene,
                battle_confidence=0.95 if scene == SceneLabel.BATTLE else 0.0,
                party_menu_confidence=0.95 if scene == SceneLabel.PARTY_MENU else 0.0,
            )
        )

    return MediaManifest(
        job_id=job_id,
        clip_path=str(frames_dir / "source_clip.mp4"),
        source_width=480,
        source_height=320,
        duration_seconds=2.5,
        source_fps=30.0,
        sample_fps=2.0,
        viewport=ViewportBox(
            x=0, y=0, width=480, height=320, source_width=480, source_height=320, aspect_ratio=1.5, matches_gba_aspect=True
        ),
        frames=classified,
        battle_intervals=[SceneInterval(scene=SceneLabel.BATTLE, start_seconds=0.5, end_seconds=2.0, frame_indices=[1, 2, 3, 4])],
        party_menu_intervals=[SceneInterval(scene=SceneLabel.PARTY_MENU, start_seconds=0.0, end_seconds=0.0, frame_indices=[0])],
        scene_summary_seconds={"battle": 2.0, "party_menu": 0.5, "overworld": 0.0},
    )


def test_build_battle_transcript_extracts_party_events_and_deterministic_hash(tmp_path: Path) -> None:
    manifest_a = _write_manifest_fixture(tmp_path, "job-a")
    manifest_b = _write_manifest_fixture(tmp_path, "job-b")

    def make_stub() -> SequenceStubRecognizer:
        return SequenceStubRecognizer(
            {
                "party": ["MARSHTOMP Lv28", "SWELLOW Lv25", "", "", "", ""],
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

    transcript_a = build_battle_transcript(
        manifest=manifest_a,
        recognizer=make_stub(),
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
    )
    transcript_b = build_battle_transcript(
        manifest=manifest_b,
        recognizer=make_stub(),
        species_vocabulary=SPECIES,
        move_vocabulary=MOVES,
    )

    assert [member.species for member in transcript_a.observed_party] == ["Marshtomp", "Swellow"]
    assert len(transcript_a.battles) == 1
    battle = transcript_a.battles[0]
    assert battle.player_pokemon_seen == ["Marshtomp"]
    assert battle.opponent_pokemon_seen == ["Torkoal"]
    assert [event.event_type for event in battle.events] == [
        BattleEventType.MOVE_USED,
        BattleEventType.SUPER_EFFECTIVE,
    ]
    assert battle.events[0].move_name == "Mud Shot"
    assert battle.events[1].actor_side == ActorSide.PLAYER
    assert battle.hp_timeline[-1].opponent_hp_percent is not None
    assert battle.hp_timeline[-1].opponent_hp_percent < 20.0

    # Identical battle content under different job_ids must share the exact same cache hash.
    assert transcript_a.transcript_hash == transcript_b.transcript_hash


def test_smooth_hp_timeline_repairs_hit_flash_dropout_while_preserving_real_faint() -> None:
    raw_timeline = [
        HpSnapshot(timestamp_seconds=1.0, opponent_species="Numel", opponent_hp_percent=80.0, opponent_hp_color=HpBarColor.GREEN),
        # 1-frame hit-shake/flash glitch drops to 0% before bouncing back to 60%.
        HpSnapshot(timestamp_seconds=1.5, opponent_species="Numel", opponent_hp_percent=0.0, opponent_hp_color=HpBarColor.EMPTY),
        HpSnapshot(timestamp_seconds=2.0, opponent_species="Numel", opponent_hp_percent=60.0, opponent_hp_color=HpBarColor.GREEN),
        # Genuine faint stays at 0% and never recovers.
        HpSnapshot(timestamp_seconds=2.5, opponent_species="Numel", opponent_hp_percent=0.0, opponent_hp_color=HpBarColor.EMPTY),
        HpSnapshot(timestamp_seconds=3.0, opponent_species="Numel", opponent_hp_percent=0.0, opponent_hp_color=HpBarColor.EMPTY),
    ]

    cleaned = smooth_hp_timeline(raw_timeline)

    assert cleaned[1].opponent_hp_percent == 70.0
    assert cleaned[1].opponent_hp_color == HpBarColor.GREEN
    assert cleaned[3].opponent_hp_percent == 0.0
    assert cleaned[4].opponent_hp_percent == 0.0


def test_smooth_hp_timeline_clears_leading_slide_in_and_partial_menu_occlusion_dips() -> None:
    raw_timeline = [
        # Battle start slide-in reads 3.1% before settling at 100%.
        HpSnapshot(timestamp_seconds=0.5, player_species="Loudred", player_hp_percent=3.1, player_hp_color=HpBarColor.RED),
        HpSnapshot(timestamp_seconds=1.0, player_species="Loudred", player_hp_percent=100.0, player_hp_color=HpBarColor.GREEN),
        # Temporary 2-frame partial occlusion (e.g., YES/NO prompt reads ~48% then rebounds to 100%).
        HpSnapshot(timestamp_seconds=1.5, player_species="Loudred", player_hp_percent=48.0, player_hp_color=HpBarColor.YELLOW),
        HpSnapshot(timestamp_seconds=2.0, player_species="Loudred", player_hp_percent=48.0, player_hp_color=HpBarColor.YELLOW),
        HpSnapshot(timestamp_seconds=2.5, player_species="Loudred", player_hp_percent=100.0, player_hp_color=HpBarColor.GREEN),
        # Real damage stays down at 62% and must NOT be erased.
        HpSnapshot(timestamp_seconds=3.0, player_species="Loudred", player_hp_percent=62.0, player_hp_color=HpBarColor.GREEN),
        HpSnapshot(timestamp_seconds=3.5, player_species="Loudred", player_hp_percent=62.0, player_hp_color=HpBarColor.GREEN),
    ]

    cleaned = smooth_hp_timeline(raw_timeline)

    assert cleaned[0].player_hp_percent is None
    assert cleaned[2].player_hp_percent == 100.0
    assert cleaned[3].player_hp_percent == 100.0
    assert cleaned[5].player_hp_percent == 62.0


