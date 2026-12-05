from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.media_worker.segmentation import (
    ENEMY_HP_BAR_ROI,
    ENEMY_HUD_CARD_ROI,
    PLAYER_HP_BAR_ROI,
    PLAYER_HUD_CARD_ROI,
)
from backend.media_worker.viewport import CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH
from backend.recognizer_worker.visual_extractors import (
    BATTLE_BOTTOM_LEFT_ROI,
    BATTLE_BOTTOM_RIGHT_ROI,
    BATTLE_DIALOGUE_ROI,
    PLAYER_NAMEPLATE_ROI,
    HpBarColor,
    ink_fraction,
    is_full_battle_dialogue_box,
    preprocess_battle_dialogue_roi,
    preprocess_nameplate_roi,
    read_hp_bar,
    select_stable_text_frames,
)


def _make_battle_canvas_with_hp(
    *,
    player_fill: float | None,
    player_bgr: tuple[int, int, int] = (75, 225, 70),
    enemy_fill: float | None = 1.0,
    enemy_bgr: tuple[int, int, int] = (75, 225, 70),
) -> np.ndarray:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (40, 40, 40), dtype=np.uint8)

    if player_fill is not None:
        x1, y1, x2, y2 = PLAYER_HUD_CARD_ROI
        frame[y1:y2, x1:x2] = (216, 248, 248)
        bx1, by1, bx2, by2 = PLAYER_HP_BAR_ROI
        frame[by1:by2, bx1:bx2] = (72, 82, 72)
        filled_w = int(round((bx2 - bx1) * player_fill))
        if filled_w > 0:
            frame[by1:by2, bx1 : bx1 + filled_w] = player_bgr

    if enemy_fill is not None:
        x1, y1, x2, y2 = ENEMY_HUD_CARD_ROI
        frame[y1:y2, x1:x2] = (216, 248, 248)
        bx1, by1, bx2, by2 = ENEMY_HP_BAR_ROI
        frame[by1:by2, bx1:bx2] = (72, 82, 72)
        filled_w = int(round((bx2 - bx1) * enemy_fill))
        if filled_w > 0:
            frame[by1:by2, bx1 : bx1 + filled_w] = enemy_bgr

    return frame


def test_read_hp_bar_measures_green_yellow_red_and_empty_accurately() -> None:
    green_frame = _make_battle_canvas_with_hp(player_fill=0.75, player_bgr=(75, 225, 70))
    yellow_frame = _make_battle_canvas_with_hp(player_fill=0.375, player_bgr=(40, 210, 235))
    red_frame = _make_battle_canvas_with_hp(player_fill=0.125, player_bgr=(50, 60, 235))
    empty_frame = _make_battle_canvas_with_hp(player_fill=0.0)

    green = read_hp_bar(green_frame, side="player")
    yellow = read_hp_bar(yellow_frame, side="player")
    red = read_hp_bar(red_frame, side="player")
    empty = read_hp_bar(empty_frame, side="player")

    assert green.is_visible and green.color == HpBarColor.GREEN and green.hp_percent == pytest.approx(75.0, abs=1.5)
    assert yellow.is_visible and yellow.color == HpBarColor.YELLOW and yellow.hp_percent == pytest.approx(37.5, abs=1.5)
    assert red.is_visible and red.color == HpBarColor.RED and red.hp_percent == pytest.approx(12.5, abs=1.5)
    assert empty.is_visible and empty.color == HpBarColor.EMPTY and empty.hp_percent == 0.0


def test_read_hp_bar_returns_hidden_when_hud_card_is_offscreen() -> None:
    hidden_hud_frame = _make_battle_canvas_with_hp(player_fill=None, enemy_fill=None)

    player_reading = read_hp_bar(hidden_hud_frame, side="player")
    enemy_reading = read_hp_bar(hidden_hud_frame, side="enemy")

    assert player_reading.is_visible is False
    assert player_reading.hp_percent is None
    assert player_reading.color == HpBarColor.HIDDEN
    assert enemy_reading.is_visible is False


def test_preprocess_battle_dialogue_strips_teal_background_and_gray_drop_shadow() -> None:
    frame = np.zeros((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), dtype=np.uint8)
    x1, y1, x2, y2 = BATTLE_DIALOGUE_ROI
    frame[y1:y2, x1:x2] = (105, 82, 42)  # Dark teal battle box background

    # Draw a gray drop shadow offset by 2px, then pure white text on top.
    cv2.putText(frame, "MUD SHOT!", (x1 + 22, y1 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (125, 130, 135), 2)
    cv2.putText(frame, "MUD SHOT!", (x1 + 20, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (248, 248, 248), 2)

    cleaned = preprocess_battle_dialogue_roi(frame, scale_factor=2)

    # Background & drop shadow become pure white (255), while white text becomes black ink (0).
    assert cleaned.shape == ((y2 - y1) * 2 + 24, (x2 - x1) * 2 + 24)
    assert set(np.unique(cleaned).tolist()) == {0, 255}
    assert 0.01 < ink_fraction(cleaned) < 0.25


def test_preprocess_nameplate_strips_cream_card_and_light_drop_shadow() -> None:
    frame = np.zeros((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), dtype=np.uint8)
    x1, y1, x2, y2 = PLAYER_NAMEPLATE_ROI
    frame[y1:y2, x1:x2] = (216, 248, 248)  # Cream card

    # Light-gray drop shadow (~185 luminance) vs. dark charcoal foreground ink (~55 luminance).
    cv2.putText(frame, "MARSHTOMP", (x1 + 8, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (185, 190, 190), 2)
    cv2.putText(frame, "MARSHTOMP", (x1 + 6, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (55, 55, 55), 2)

    cleaned = preprocess_nameplate_roi(frame, roi=PLAYER_NAMEPLATE_ROI, scale_factor=2)

    assert set(np.unique(cleaned).tolist()) == {0, 255}
    assert 0.02 < ink_fraction(cleaned) < 0.35


def _render_text_box(text: str) -> np.ndarray:
    canvas = np.full((80, 300), 255, dtype=np.uint8)
    if text:
        cv2.putText(canvas, text, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2)
    return canvas


def test_select_stable_text_frames_skips_typewriter_and_duplicates() -> None:
    boxes = [
        _render_text_box(""),  # 0: empty
        _render_text_box(""),  # 1: empty (still skipped)
        _render_text_box("MARSHTOMP u"),  # 2: typewriter mid-print
        _render_text_box("MARSHTOMP used MUD SHOT!"),  # 3: just finished
        _render_text_box("MARSHTOMP used MUD SHOT!"),  # 4: STABLE -> select!
        _render_text_box("MARSHTOMP used MUD SHOT!"),  # 5: duplicate -> skip
        _render_text_box("It's super"),  # 6: typewriter mid-print
        _render_text_box("It's super effective!"),  # 7: just finished
        _render_text_box("It's super effective!"),  # 8: STABLE -> select!
    ]

    selected = select_stable_text_frames(boxes)

    assert selected == [4, 8]


def test_read_hp_bar_tracks_vertically_shaken_hp_strip_during_hit_animation() -> None:
    frame = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (40, 40, 40), dtype=np.uint8)
    x1, y1, x2, y2 = PLAYER_HUD_CARD_ROI
    frame[y1:y2, x1:x2] = (216, 248, 248)
    # Shift the 4px HP bar DOWN by 6px to simulate a hit-shake outside the nominal y=182..190 box.
    bx1, by1, bx2, _by2 = PLAYER_HP_BAR_ROI
    shifted_y1 = by1 + 6
    filled_w = int(round((bx2 - bx1) * 0.75))
    frame[shifted_y1 : shifted_y1 + 4, bx1 : bx1 + filled_w] = (75, 225, 70)

    reading = read_hp_bar(frame, side="player")

    assert reading.is_visible is True
    assert reading.color == HpBarColor.GREEN
    assert reading.hp_percent == pytest.approx(75.0, abs=1.5)


def test_read_hp_bar_returns_hidden_over_bright_cream_gym_sky() -> None:
    # Indoor Gym battle backgrounds are cream-colored; without a dark HP trough or colored bar,
    # the HUD must be detected as hidden rather than 0% HP.
    cream_sky = np.full((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), (220, 240, 245), dtype=np.uint8)

    enemy_reading = read_hp_bar(cream_sky, side="enemy")
    player_reading = read_hp_bar(cream_sky, side="player")

    assert enemy_reading.is_visible is False
    assert enemy_reading.hp_percent is None
    assert player_reading.is_visible is False
    assert player_reading.hp_percent is None


def test_read_hp_bar_returns_hidden_when_yes_no_menu_occludes_bar_or_card_slides_in() -> None:
    # Case 1: White YES/NO popup covering the right half of the player HP bar.
    occluded = _make_battle_canvas_with_hp(player_fill=1.0)
    bx1, by1, bx2, by2 = PLAYER_HP_BAR_ROI
    mid_x = (bx1 + bx2) // 2
    occluded[by1 - 6 : by2 + 6, mid_x:bx2] = (248, 248, 248)
    occluded_reading = read_hp_bar(occluded, side="player")
    assert occluded_reading.is_visible is False
    assert occluded_reading.hp_percent is None

    # Case 2: HUD card sliding in from the right edge (only rightmost 4px filled, left edge empty).
    sliding = _make_battle_canvas_with_hp(player_fill=0.0)
    sliding[by1:by2, bx2 - 4 : bx2] = (75, 225, 70)
    sliding_reading = read_hp_bar(sliding, side="player")
    assert sliding_reading.is_visible is False
    assert sliding_reading.hp_percent is None


def test_is_full_battle_dialogue_box_skips_command_menu_with_white_right_panel() -> None:
    dialogue_frame = np.zeros((CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3), dtype=np.uint8)
    lx1, ly1, lx2, ly2 = BATTLE_BOTTOM_LEFT_ROI
    rx1, ry1, rx2, ry2 = BATTLE_BOTTOM_RIGHT_ROI
    dialogue_frame[ly1:ly2, lx1:lx2] = (161, 157, 105)
    dialogue_frame[ry1:ry2, rx1:rx2] = (161, 157, 105)
    assert is_full_battle_dialogue_box(dialogue_frame) is True

    command_menu_frame = dialogue_frame.copy()
    command_menu_frame[ry1:ry2, rx1:rx2] = (248, 248, 248)  # FIGHT/BAG/POKEMON/RUN panel
    assert is_full_battle_dialogue_box(command_menu_frame) is False

