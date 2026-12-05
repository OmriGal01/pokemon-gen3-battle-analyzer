from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from backend.shared.ui_layout import load_ui_layout

_UI_LAYOUT = load_ui_layout()
CANONICAL_GBA_WIDTH = _UI_LAYOUT.canonical_width
CANONICAL_GBA_HEIGHT = _UI_LAYOUT.canonical_height
GBA_ASPECT_RATIO = _UI_LAYOUT.gba_aspect_ratio
ASPECT_RATIO_TOLERANCE = _UI_LAYOUT.aspect_ratio_tolerance


class ViewportDetectionError(RuntimeError):
    """Raised when frames cannot be read or validated for GBA viewport detection."""


class ViewportBox(BaseModel):
    """Detected GBA game screen region inside the original video frame."""

    x: int
    y: int
    width: int
    height: int
    source_width: int
    source_height: int
    aspect_ratio: float
    matches_gba_aspect: bool


def _select_evenly_spaced_indices(total_items: int, max_items: int) -> list[int]:
    if total_items <= max_items:
        return list(range(total_items))
    return sorted({int(round(i * (total_items - 1) / (max_items - 1))) for i in range(max_items)})


def _bounding_box_from_mask(
    active_mask: np.ndarray,
    *,
    min_active_fraction: float,
    fallback_width: int,
    fallback_height: int,
) -> tuple[int, int, int, int]:
    active_rows = np.where(active_mask.mean(axis=1) >= min_active_fraction)[0]
    active_cols = np.where(active_mask.mean(axis=0) >= min_active_fraction)[0]
    if active_rows.size == 0 or active_cols.size == 0:
        return 0, 0, fallback_width, fallback_height
    y = int(active_rows[0])
    y_end = int(active_rows[-1]) + 1
    x = int(active_cols[0])
    x_end = int(active_cols[-1]) + 1
    return x, y, x_end - x, y_end - y


def detect_gba_viewport(
    frames: Sequence[np.ndarray],
    *,
    black_threshold: int = 16,
    temporal_change_threshold: int = 20,
    min_active_fraction: float = 0.05,
    max_calibration_frames: int = 16,
) -> ViewportBox:
    """Detect the active GBA game area, stripping black bars and static non-black side bezels."""
    if not frames:
        raise ViewportDetectionError("Cannot detect viewport from an empty frame list")

    first_height, first_width = frames[0].shape[:2]
    sample_indices = _select_evenly_spaced_indices(len(frames), max_calibration_frames)

    # Track pixel-wise max and min brightness across sampled frames:
    # - `max_luminance` strips pure black pillarboxes while surviving fade-to-black transitions.
    # - `max_luminance - min_luminance` isolates the changing GBA screen from static white/art bezels.
    max_luminance = np.zeros((first_height, first_width), dtype=np.uint8)
    min_luminance = np.full((first_height, first_width), 255, dtype=np.uint8)
    for index in sample_indices:
        frame = frames[index]
        if frame.shape[:2] != (first_height, first_width):
            raise ViewportDetectionError("All calibration frames must share the same dimensions")
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        np.maximum(max_luminance, grayscale, out=max_luminance)
        np.minimum(min_luminance, grayscale, out=min_luminance)

    x, y, width, height = _bounding_box_from_mask(
        max_luminance > black_threshold,
        min_active_fraction=min_active_fraction,
        fallback_width=first_width,
        fallback_height=first_height,
    )
    aspect_ratio = round(width / height, 4)
    matches_gba_aspect = abs(aspect_ratio - GBA_ASPECT_RATIO) <= ASPECT_RATIO_TOLERANCE

    # If black-bar removal did not produce a 3:2 box (e.g., white Pokeball borders or a static
    # streamer overlay), use temporal pixel variance across frames to find the moving GBA screen.
    if not matches_gba_aspect and len(sample_indices) >= 2:
        temporal_range = max_luminance.astype(np.int16) - min_luminance.astype(np.int16)
        tx, ty, tw, th = _bounding_box_from_mask(
            temporal_range > temporal_change_threshold,
            min_active_fraction=min_active_fraction,
            fallback_width=first_width,
            fallback_height=first_height,
        )
        temporal_aspect = round(tw / th, 4)
        if (
            tw >= int(first_width * 0.40)
            and th >= int(first_height * 0.40)
            and abs(temporal_aspect - GBA_ASPECT_RATIO) <= ASPECT_RATIO_TOLERANCE
        ):
            x, y, width, height = tx, ty, tw, th
            aspect_ratio = temporal_aspect
            matches_gba_aspect = True

    return ViewportBox(
        x=x,
        y=y,
        width=width,
        height=height,
        source_width=first_width,
        source_height=first_height,
        aspect_ratio=aspect_ratio,
        matches_gba_aspect=matches_gba_aspect,
    )


def crop_and_normalize_frame(
    frame: np.ndarray,
    viewport: ViewportBox,
    *,
    target_width: int = CANONICAL_GBA_WIDTH,
    target_height: int = CANONICAL_GBA_HEIGHT,
) -> np.ndarray:
    """Crop the detected viewport and rescale it to canonical 480x320 GBA coordinates."""
    cropped = frame[
        viewport.y : viewport.y + viewport.height,
        viewport.x : viewport.x + viewport.width,
    ]
    if cropped.size == 0:
        raise ViewportDetectionError("Viewport crop produced an empty image")

    is_upscaling = viewport.width <= target_width and viewport.height <= target_height
    # Nearest-neighbor upscaling keeps pixel-art font edges sharp; area downscaling avoids moire.
    interpolation = cv2.INTER_NEAREST if is_upscaling else cv2.INTER_AREA
    return cv2.resize(cropped, (target_width, target_height), interpolation=interpolation)


def detect_viewport_from_paths(
    frame_paths: Sequence[Path],
    *,
    max_calibration_frames: int = 16,
) -> ViewportBox:
    """Load evenly spaced frame PNGs from disk and detect the shared GBA viewport."""
    if not frame_paths:
        raise ViewportDetectionError("No frame paths supplied for viewport detection")

    indices = _select_evenly_spaced_indices(len(frame_paths), max_calibration_frames)
    loaded_frames: list[np.ndarray] = []
    for index in indices:
        image = cv2.imread(str(frame_paths[index]))
        if image is None:
            raise ViewportDetectionError(f"Failed to read frame image '{frame_paths[index]}'")
        loaded_frames.append(image)

    return detect_gba_viewport(loaded_frames, max_calibration_frames=len(loaded_frames))
