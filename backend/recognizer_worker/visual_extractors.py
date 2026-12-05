from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import cv2
import numpy as np
from pydantic import BaseModel, Field

from backend.shared.ui_layout import load_ui_layout

_UI_LAYOUT = load_ui_layout()
ENEMY_HUD_CARD_ROI = _UI_LAYOUT.enemy_hud_card
PLAYER_HUD_CARD_ROI = _UI_LAYOUT.player_hud_card
BATTLE_BOTTOM_LEFT_ROI = _UI_LAYOUT.battle_bottom_left
BATTLE_BOTTOM_RIGHT_ROI = _UI_LAYOUT.battle_bottom_right
ENEMY_HP_BAR_ROI = _UI_LAYOUT.enemy_hp_bar
PLAYER_HP_BAR_ROI = _UI_LAYOUT.player_hp_bar
ENEMY_NAMEPLATE_ROI = _UI_LAYOUT.enemy_nameplate
PLAYER_NAMEPLATE_ROI = _UI_LAYOUT.player_nameplate
BATTLE_DIALOGUE_ROI = _UI_LAYOUT.battle_dialogue
PARTY_SLOT_ROIS = _UI_LAYOUT.party_slot_rois

HP_SHAKE_SEARCH_MARGIN_PX = 8
HP_BAR_BAND_HEIGHT_PX = 4


class HpBarColor(StrEnum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"
    EMPTY = "empty"
    HIDDEN = "hidden"


class HpBarReading(BaseModel):
    is_visible: bool
    hp_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    color: HpBarColor


def crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = roi
    return frame[y1:y2, x1:x2]


def _is_hud_card_visible(
    frame: np.ndarray,
    card_roi: tuple[int, int, int, int],
    bar_roi: tuple[int, int, int, int],
) -> bool:
    card = crop_roi(frame, card_roi)
    b, g, r = cv2.split(card)
    cream_mask = (r >= 200) & (g >= 200) & (b >= 170) & (np.abs(r.astype(int) - g.astype(int)) <= 28)
    if float(cream_mask.mean()) < 0.30:
        return False

    # Bright indoor battle backgrounds (like Gym arenas) are also cream-colored. Requiring dark
    # HP-trough/border pixels (or colored HP pixels) around the bar strip prevents empty sky
    # during attack animations or send-outs from being misread as 0% HP.
    x1, y1, x2, y2 = bar_roi
    band = frame[max(0, y1 - 4) : min(frame.shape[0], y2 + 6), x1:x2]
    gray_band = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
    has_dark_trough_or_border = float((gray_band < 115).mean()) >= 0.12
    bb, bg, br = cv2.split(band)
    has_colored_hp = float(
        (
            ((bg.astype(int) >= 145) & (bg.astype(int) - br.astype(int) >= 35))
            | ((br.astype(int) >= 185) & (bg.astype(int) >= 160) & (bb.astype(int) <= 115))
            | ((br.astype(int) >= 175) & (bg.astype(int) <= 110) & (bb.astype(int) <= 110))
        ).mean()
    ) >= 0.05
    return has_dark_trough_or_border or has_colored_hp


def _fraction_battle_teal(roi_bgr: np.ndarray) -> float:
    b, g, r = cv2.split(roi_bgr)
    b_i, g_i, r_i = b.astype(int), g.astype(int), r.astype(int)
    teal = (
        (b_i >= 60)
        & (b_i <= 205)
        & (g_i >= 50)
        & (g_i <= 195)
        & (r_i >= 20)
        & (r_i <= 135)
        & (b_i >= r_i + 15)
        & (g_i >= r_i + 10)
    )
    return float(teal.mean())


def is_full_battle_dialogue_box(frame: np.ndarray) -> bool:
    """Return True only for full-width teal dialogue panels, skipping FIGHT/BAG and move menus."""
    left_teal = _fraction_battle_teal(crop_roi(frame, BATTLE_BOTTOM_LEFT_ROI))
    right_teal = _fraction_battle_teal(crop_roi(frame, BATTLE_BOTTOM_RIGHT_ROI))
    return left_teal >= 0.40 and right_teal >= 0.40


def read_hp_bar(frame: np.ndarray, *, side: str) -> HpBarReading:
    """Read player or opponent HP fill % and color state directly from GBA HUD pixels."""
    if side == "player":
        card_roi, bar_roi = PLAYER_HUD_CARD_ROI, PLAYER_HP_BAR_ROI
    elif side == "enemy":
        card_roi, bar_roi = ENEMY_HUD_CARD_ROI, ENEMY_HP_BAR_ROI
    else:
        raise ValueError("side must be 'player' or 'enemy'")

    # If an attack animation or Pokeball throw hides the HUD card, avoid reporting false 0% HP.
    if not _is_hud_card_visible(frame, card_roi, bar_roi):
        return HpBarReading(is_visible=False, hp_percent=None, color=HpBarColor.HIDDEN)

    # Expand vertically by +/-8px and locate the strongest 4px HP strip so hit-shake animations
    # that shift the HUD up/down by a few pixels do not cause false 0% HP spikes.
    x1, y1, x2, y2 = bar_roi
    search_y1 = max(0, y1 - HP_SHAKE_SEARCH_MARGIN_PX)
    search_y2 = min(frame.shape[0], y2 + HP_SHAKE_SEARCH_MARGIN_PX)
    search_band = frame[search_y1:search_y2, x1:x2]

    b, g, r = cv2.split(search_band)
    b_i, g_i, r_i = b.astype(int), g.astype(int), r.astype(int)

    green_mask = (g_i >= 145) & (g_i - r_i >= 35) & (g_i - b_i >= 20)
    yellow_mask = (r_i >= 185) & (g_i >= 160) & (b_i <= 115) & (~green_mask)
    red_mask = (r_i >= 175) & (g_i <= 110) & (b_i <= 110)
    filled_mask = green_mask | yellow_mask | red_mask

    band_h = min(HP_BAR_BAND_HEIGHT_PX, filled_mask.shape[0])
    nominal_row = min(y1 - search_y1, max(0, filled_mask.shape[0] - band_h))
    best_row = nominal_row
    best_pixels = 0
    for row_start in range(0, filled_mask.shape[0] - band_h + 1):
        count = int(filled_mask[row_start : row_start + band_h, :].sum())
        if count > best_pixels:
            best_pixels = count
            best_row = row_start

    bar_filled = filled_mask[best_row : best_row + band_h, :]
    bar_green = green_mask[best_row : best_row + band_h, :]
    bar_yellow = yellow_mask[best_row : best_row + band_h, :]
    bar_red = red_mask[best_row : best_row + band_h, :]

    # Measure column-wise fill so dark bar borders above/below do not skew the percentage.
    filled_columns = bar_filled.mean(axis=0) >= 0.40
    total_columns = filled_columns.size
    filled_count = int(filled_columns.sum())

    # Detect pure-white popup boxes (e.g. "Switch Pokemon? YES / NO") occluding the HP bar.
    # Pure white (R,G,B >= 230 with low channel spread) distinguishes menus from warm cream cards.
    bar_patch = search_band[best_row : best_row + band_h, :]
    pb, pg, pr = cv2.split(bar_patch)
    max_c = np.maximum(np.maximum(pr, pg), pb)
    min_c = np.minimum(np.minimum(pr, pg), pb)
    white_occlusion_fraction = float(
        ((pr >= 230) & (pg >= 230) & (pb >= 230) & ((max_c - min_c) <= 12)).mean()
    )
    if white_occlusion_fraction >= 0.15:
        return HpBarReading(is_visible=False, hp_percent=None, color=HpBarColor.HIDDEN)

    # A settled Gen 3 HP bar always fills starting at the left edge (column 0). Filled pixels
    # appearing only further right indicate a HUD card sliding in from the right edge of screen.
    if filled_count > 0 and not bool(filled_columns[: min(6, total_columns)].any()):
        return HpBarReading(is_visible=False, hp_percent=None, color=HpBarColor.HIDDEN)

    hp_percent = round((filled_count / total_columns) * 100.0, 1) if total_columns > 0 else 0.0

    if filled_count == 0:
        return HpBarReading(is_visible=True, hp_percent=0.0, color=HpBarColor.EMPTY)

    color_counts = {
        HpBarColor.GREEN: int(bar_green.sum()),
        HpBarColor.YELLOW: int(bar_yellow.sum()),
        HpBarColor.RED: int(bar_red.sum()),
    }
    dominant_color = max(color_counts, key=color_counts.get)
    return HpBarReading(is_visible=True, hp_percent=hp_percent, color=dominant_color)


def _pad_and_upscale_binary(
    black_on_white: np.ndarray,
    *,
    scale_factor: int = 3,
    padding_px: int = 12,
) -> np.ndarray:
    upscaled = cv2.resize(
        black_on_white,
        (black_on_white.shape[1] * scale_factor, black_on_white.shape[0] * scale_factor),
        interpolation=cv2.INTER_NEAREST,
    )
    return cv2.copyMakeBorder(
        upscaled,
        padding_px,
        padding_px,
        padding_px,
        padding_px,
        borderType=cv2.BORDER_CONSTANT,
        value=255,
    )


def preprocess_battle_dialogue_roi(
    frame: np.ndarray,
    *,
    roi: tuple[int, int, int, int] = BATTLE_DIALOGUE_ROI,
    scale_factor: int = 3,
) -> np.ndarray:
    """Isolate bright white GBA battle text, strip its drop shadow, and render black-on-white."""
    patch = crop_roi(frame, roi)
    b, g, r = cv2.split(patch)
    max_channel = np.maximum(np.maximum(r, g), b)
    min_channel = np.minimum(np.minimum(r, g), b)
    # Battle dialogue text is bright near-white; the teal panel and gray drop shadow are dimmer.
    white_text_mask = (r >= 190) & (g >= 190) & (b >= 190) & ((max_channel - min_channel) <= 45)
    black_on_white = np.where(white_text_mask, 0, 255).astype(np.uint8)
    return _pad_and_upscale_binary(black_on_white, scale_factor=scale_factor)


def preprocess_nameplate_roi(
    frame: np.ndarray,
    *,
    roi: tuple[int, int, int, int],
    scale_factor: int = 3,
) -> np.ndarray:
    """Isolate dark charcoal nameplate ink from the cream card and light-gray drop shadow."""
    patch = crop_roi(frame, roi)
    grayscale = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    # True Gen 3 nameplate ink is dark (<120), whereas the drop shadow (~180) and card (~240) are light.
    dark_ink_mask = grayscale < 120
    black_on_white = np.where(dark_ink_mask, 0, 255).astype(np.uint8)
    return _pad_and_upscale_binary(black_on_white, scale_factor=scale_factor)


def preprocess_raw_baseline(
    frame: np.ndarray,
    *,
    roi: tuple[int, int, int, int],
) -> np.ndarray:
    """Minimal grayscale crop used as an unoptimized baseline for OCR benchmarking."""
    patch = crop_roi(frame, roi)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch


def mean_absolute_difference(image_a: np.ndarray, image_b: np.ndarray) -> float:
    return float(np.abs(image_a.astype(np.int16) - image_b.astype(np.int16)).mean())


def ink_fraction(black_on_white: np.ndarray) -> float:
    return float((black_on_white < 128).mean())


def select_stable_text_frames(
    preprocessed_boxes: Sequence[np.ndarray],
    *,
    stability_mad_threshold: float = 2.0,
    change_mad_threshold: float = 5.0,
    min_ink_fraction: float = 0.005,
) -> list[int]:
    """Return frame indices where battle dialogue has finished printing and changed since last read."""
    if not preprocessed_boxes:
        return []
    if len(preprocessed_boxes) == 1:
        return [0] if ink_fraction(preprocessed_boxes[0]) >= min_ink_fraction else []

    selected_indices: list[int] = []
    last_emitted: np.ndarray | None = None

    for idx in range(1, len(preprocessed_boxes)):
        previous_box = preprocessed_boxes[idx - 1]
        current_box = preprocessed_boxes[idx]

        # Skip frames while typewriter text is still actively changing from the previous sample.
        if mean_absolute_difference(previous_box, current_box) > stability_mad_threshold:
            continue
        if ink_fraction(current_box) < min_ink_fraction:
            continue

        if last_emitted is None or mean_absolute_difference(last_emitted, current_box) >= change_mad_threshold:
            selected_indices.append(idx)
            last_emitted = current_box

    return selected_indices
