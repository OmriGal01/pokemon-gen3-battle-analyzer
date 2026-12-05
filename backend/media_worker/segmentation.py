from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import cv2
import numpy as np
from pydantic import BaseModel, Field

from backend.media_worker.viewport import (
    CANONICAL_GBA_HEIGHT,
    CANONICAL_GBA_WIDTH,
    ViewportBox,
)
from backend.shared.ui_layout import load_ui_layout

_UI_LAYOUT = load_ui_layout()
ENEMY_HUD_CARD_ROI = _UI_LAYOUT.enemy_hud_card
PLAYER_HUD_CARD_ROI = _UI_LAYOUT.player_hud_card
BATTLE_BOTTOM_LEFT_ROI = _UI_LAYOUT.battle_bottom_left
BATTLE_BOTTOM_RIGHT_ROI = _UI_LAYOUT.battle_bottom_right
ENEMY_HP_BAR_ROI = _UI_LAYOUT.enemy_hp_bar
PLAYER_HP_BAR_ROI = _UI_LAYOUT.player_hp_bar
PARTY_MAIN_AREA_ROI = _UI_LAYOUT.party_main_area
PARTY_PROMPT_BAR_ROI = _UI_LAYOUT.party_prompt_bar


class SceneLabel(StrEnum):
    BATTLE = "battle"
    PARTY_MENU = "party_menu"
    OVERWORLD = "overworld"


class ClassifiedFrame(BaseModel):
    index: int
    timestamp_seconds: float
    normalized_image_path: str
    scene: SceneLabel
    battle_confidence: float = Field(ge=0.0, le=1.0)
    party_menu_confidence: float = Field(ge=0.0, le=1.0)


class SceneInterval(BaseModel):
    scene: SceneLabel
    start_seconds: float
    end_seconds: float
    frame_indices: list[int]


class MediaManifest(BaseModel):
    """Artifact handoff written by MediaWorker and consumed by RecognizerWorker."""

    job_id: str
    clip_path: str
    source_width: int
    source_height: int
    duration_seconds: float
    source_fps: float
    sample_fps: float
    viewport: ViewportBox
    frames: list[ClassifiedFrame]
    battle_intervals: list[SceneInterval]
    party_menu_intervals: list[SceneInterval]
    scene_summary_seconds: dict[str, float]


def _crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = roi
    return frame[y1:y2, x1:x2]


def _fraction_cream_card(roi_bgr: np.ndarray) -> float:
    """Measure the share of bright off-white/cream pixels typical of Gen 3 HUD info plates."""
    b, g, r = cv2.split(roi_bgr)
    cream_mask = (r >= 205) & (g >= 205) & (b >= 175) & (np.abs(r.astype(int) - g.astype(int)) <= 25)
    return float(cream_mask.mean())


def _fraction_dark_battle_box(roi_bgr: np.ndarray) -> float:
    """Measure the teal/slate dialogue panel shown across Ruby, Sapphire, and Emerald battles."""
    b, g, r = cv2.split(roi_bgr)
    b_i, g_i, r_i = b.astype(int), g.astype(int), r.astype(int)
    # Covers both darker R/S slate (~[105, 82, 42]) and brighter Emerald teal (~[161, 157, 105]).
    teal_slate = (
        (b_i >= 60)
        & (b_i <= 205)
        & (g_i >= 50)
        & (g_i <= 195)
        & (r_i >= 20)
        & (r_i <= 135)
        & (b_i >= r_i + 15)
        & (g_i >= r_i + 10)
    )
    return float(teal_slate.mean())


def _fraction_white_panel(roi_bgr: np.ndarray) -> float:
    b, g, r = cv2.split(roi_bgr)
    white_mask = (r >= 220) & (g >= 220) & (b >= 220)
    return float(white_mask.mean())


def _has_hp_bar_color(roi_bgr: np.ndarray) -> bool:
    """Check for Gen 3 green, yellow, or red HP bar pixels inside an HP bar strip."""
    b, g, r = cv2.split(roi_bgr)
    b_i, g_i, r_i = b.astype(int), g.astype(int), r.astype(int)
    green = (g_i >= 150) & (g_i - r_i >= 40) & (g_i - b_i >= 20)
    yellow = (r_i >= 190) & (g_i >= 165) & (b_i <= 110)
    red = (r_i >= 180) & (g_i <= 105) & (b_i <= 105)
    return float((green | yellow | red).mean()) >= 0.08


def _fraction_party_teal(roi_bgr: np.ndarray) -> float:
    """Measure the saturated cyan/teal backdrop characteristic of the Gen 3 Party screen."""
    b, g, r = cv2.split(roi_bgr)
    b_i, g_i, r_i = b.astype(int), g.astype(int), r.astype(int)
    party_teal = (
        (b_i >= 110)
        & (g_i >= 100)
        & (r_i <= 90)
        & (b_i - r_i >= 45)
        & (g_i - r_i >= 35)
    )
    return float(party_teal.mean())


def classify_normalized_frame(frame: np.ndarray) -> tuple[SceneLabel, float, float]:
    """Classify a canonical 480x320 GBA frame into BATTLE, PARTY_MENU, or OVERWORLD."""
    if frame.shape[0] != CANONICAL_GBA_HEIGHT or frame.shape[1] != CANONICAL_GBA_WIDTH:
        frame = cv2.resize(
            frame,
            (CANONICAL_GBA_WIDTH, CANONICAL_GBA_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

    enemy_card = _fraction_cream_card(_crop_roi(frame, ENEMY_HUD_CARD_ROI))
    player_card = _fraction_cream_card(_crop_roi(frame, PLAYER_HUD_CARD_ROI))
    bottom_left_teal = _fraction_dark_battle_box(_crop_roi(frame, BATTLE_BOTTOM_LEFT_ROI))
    bottom_right_teal = _fraction_dark_battle_box(_crop_roi(frame, BATTLE_BOTTOM_RIGHT_ROI))
    bottom_left_white = _fraction_white_panel(_crop_roi(frame, BATTLE_BOTTOM_LEFT_ROI))
    bottom_right_white = _fraction_white_panel(_crop_roi(frame, BATTLE_BOTTOM_RIGHT_ROI))

    has_enemy_hp = _has_hp_bar_color(_crop_roi(frame, ENEMY_HP_BAR_ROI))
    has_player_hp = _has_hp_bar_color(_crop_roi(frame, PLAYER_HP_BAR_ROI))

    has_teal_panel = bottom_left_teal >= 0.45 or (
        bottom_left_teal >= 0.35 and bottom_right_white >= 0.45
    )
    has_move_menu_panel = (
        bottom_left_white >= 0.50
        and bottom_right_white >= 0.45
        and (has_enemy_hp or has_player_hp)
    )

    battle_score = 0.0
    if has_teal_panel:
        battle_score += 0.45
    elif has_move_menu_panel:
        battle_score += 0.40
    if bottom_left_teal >= 0.45 and bottom_right_teal >= 0.45:
        battle_score += 0.20
    if enemy_card >= 0.35:
        battle_score += 0.15
    if player_card >= 0.35:
        battle_score += 0.15
    if has_enemy_hp or has_player_hp:
        battle_score += 0.15
    battle_confidence = round(min(1.0, battle_score), 3)

    party_backdrop = _fraction_party_teal(_crop_roi(frame, PARTY_MAIN_AREA_ROI))
    party_prompt = _fraction_white_panel(_crop_roi(frame, PARTY_PROMPT_BAR_ROI))
    party_score = 0.0
    if party_backdrop >= 0.40:
        party_score += 0.60
    if party_prompt >= 0.45:
        party_score += 0.35
    # Battle HUD cards should not falsely count as a party menu screen.
    if enemy_card >= 0.35 and player_card >= 0.35:
        party_score *= 0.25
    party_confidence = round(min(1.0, party_score), 3)

    if battle_confidence >= 0.60 and battle_confidence >= party_confidence:
        return SceneLabel.BATTLE, battle_confidence, party_confidence
    if party_confidence >= 0.70:
        return SceneLabel.PARTY_MENU, battle_confidence, party_confidence
    return SceneLabel.OVERWORLD, battle_confidence, party_confidence


def segment_scene_intervals(
    frames: Sequence[ClassifiedFrame],
    *,
    target_scene: SceneLabel,
    max_gap_seconds: float = 4.0,
    min_duration_seconds: float = 1.0,
) -> list[SceneInterval]:
    """Group matching frames into contiguous intervals, bridging brief animation/fade gaps."""
    matching = [frame for frame in frames if frame.scene == target_scene]
    if not matching:
        return []

    raw_groups: list[list[ClassifiedFrame]] = [[matching[0]]]
    for frame in matching[1:]:
        previous = raw_groups[-1][-1]
        if frame.timestamp_seconds - previous.timestamp_seconds <= max_gap_seconds:
            raw_groups[-1].append(frame)
        else:
            raw_groups.append([frame])

    intervals: list[SceneInterval] = []
    for group in raw_groups:
        start_ts = group[0].timestamp_seconds
        end_ts = group[-1].timestamp_seconds
        # Include all intermediate frame indices inside a bridged interval so attack frames
        # between the first and last detected frame stay available to the recognizer.
        first_idx = group[0].index
        last_idx = group[-1].index
        if (end_ts - start_ts) >= min_duration_seconds or len(group) >= 2:
            intervals.append(
                SceneInterval(
                    scene=target_scene,
                    start_seconds=start_ts,
                    end_seconds=end_ts,
                    frame_indices=list(range(first_idx, last_idx + 1)),
                )
            )
    return intervals


def summarize_scene_durations(
    frames: Sequence[ClassifiedFrame],
    *,
    sample_fps: float,
) -> dict[str, float]:
    """Estimate total seconds spent in each gameplay scene."""
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    seconds_per_frame = 1.0 / sample_fps
    totals = {label.value: 0.0 for label in SceneLabel}
    for frame in frames:
        totals[frame.scene.value] = round(totals[frame.scene.value] + seconds_per_frame, 2)
    return totals
