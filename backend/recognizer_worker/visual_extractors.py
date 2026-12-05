from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import cv2
import numpy as np
from pydantic import BaseModel, Field

from backend.media_worker.segmentation import (
    ENEMY_HP_BAR_ROI,
    ENEMY_HUD_CARD_ROI,
    PLAYER_HP_BAR_ROI,
    PLAYER_HUD_CARD_ROI,
)

# Canonical 480x320 (2x native 240x160 GBA) text regions for Ruby/Sapphire/Emerald.
ENEMY_NAMEPLATE_ROI = (30, 38, 212, 64)
PLAYER_NAMEPLATE_ROI = (274, 152, 456, 178)
BATTLE_DIALOGUE_ROI = (24, 236, 456, 308)

PARTY_SLOT_ROIS: tuple[tuple[int, int, int, int], ...] = (
    (16, 108, 168, 148),
    (184, 26, 456, 66),
    (184, 70, 456, 110),
    (184, 114, 456, 154),
    (184, 158, 456, 198),
    (184, 202, 456, 242),
)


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


def _is_hud_card_visible(frame: np.ndarray, card_roi: tuple[int, int, int, int]) -> bool:
    card = crop_roi(frame, card_roi)
    b, g, r = cv2.split(card)
    cream_mask = (r >= 200) & (g >= 200) & (b >= 170) & (np.abs(r.astype(int) - g.astype(int)) <= 28)
    return float(cream_mask.mean()) >= 0.30


def read_hp_bar(frame: np.ndarray, *, side: str) -> HpBarReading:
    """Read player or opponent HP fill % and color state directly from GBA HUD pixels."""
    if side == "player":
        card_roi, bar_roi = PLAYER_HUD_CARD_ROI, PLAYER_HP_BAR_ROI
    elif side == "enemy":
        card_roi, bar_roi = ENEMY_HUD_CARD_ROI, ENEMY_HP_BAR_ROI
    else:
        raise ValueError("side must be 'player' or 'enemy'")

    # If an attack animation or Pokeball throw hides the HUD card, avoid reporting false 0% HP.
    if not _is_hud_card_visible(frame, card_roi):
        return HpBarReading(is_visible=False, hp_percent=None, color=HpBarColor.HIDDEN)

    bar = crop_roi(frame, bar_roi)
    b, g, r = cv2.split(bar)
    b_i, g_i, r_i = b.astype(int), g.astype(int), r.astype(int)

    green_mask = (g_i >= 145) & (g_i - r_i >= 35) & (g_i - b_i >= 20)
    yellow_mask = (r_i >= 185) & (g_i >= 160) & (b_i <= 115) & (~green_mask)
    red_mask = (r_i >= 175) & (g_i <= 110) & (b_i <= 110)
    filled_mask = green_mask | yellow_mask | red_mask

    # Measure column-wise fill so dark bar borders above/below do not skew the percentage.
    filled_columns = filled_mask.mean(axis=0) >= 0.40
    total_columns = filled_columns.size
    filled_count = int(filled_columns.sum())
    hp_percent = round((filled_count / total_columns) * 100.0, 1) if total_columns > 0 else 0.0

    if filled_count == 0:
        return HpBarReading(is_visible=True, hp_percent=0.0, color=HpBarColor.EMPTY)

    color_counts = {
        HpBarColor.GREEN: int(green_mask.sum()),
        HpBarColor.YELLOW: int(yellow_mask.sum()),
        HpBarColor.RED: int(red_mask.sum()),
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
