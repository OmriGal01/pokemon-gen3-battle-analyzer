from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.media_worker.viewport import (
    CANONICAL_GBA_HEIGHT,
    CANONICAL_GBA_WIDTH,
    ViewportDetectionError,
    crop_and_normalize_frame,
    detect_gba_viewport,
    detect_viewport_from_paths,
)


def _make_canvas(
    width: int,
    height: int,
    *,
    inner_box: tuple[int, int, int, int] | None = None,
    fill_bgr: tuple[int, int, int] = (180, 210, 140),
) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if inner_box is not None:
        x, y, box_w, box_h = inner_box
        canvas[y : y + box_h, x : x + box_w] = fill_bgr
    return canvas


def test_detect_gba_viewport_strips_16_by_9_pillarboxes() -> None:
    # 1620x1080 is exact 3:2 centered inside 1920x1080 with 150px black bars on left and right.
    frame = _make_canvas(1920, 1080, inner_box=(150, 0, 1620, 1080))

    viewport = detect_gba_viewport([frame])

    assert (viewport.x, viewport.y, viewport.width, viewport.height) == (150, 0, 1620, 1080)
    assert viewport.aspect_ratio == pytest.approx(1.5, abs=0.001)
    assert viewport.matches_gba_aspect is True


def test_detect_gba_viewport_strips_letterboxes() -> None:
    frame = _make_canvas(600, 500, inner_box=(0, 50, 600, 400))

    viewport = detect_gba_viewport([frame])

    assert (viewport.x, viewport.y, viewport.width, viewport.height) == (0, 50, 600, 400)
    assert viewport.matches_gba_aspect is True


def test_detect_gba_viewport_survives_fade_to_black_frames() -> None:
    black_transition = _make_canvas(1280, 720, inner_box=None)
    active_gameplay = _make_canvas(1280, 720, inner_box=(100, 0, 1080, 720))

    viewport = detect_gba_viewport([black_transition, active_gameplay, black_transition])

    assert (viewport.x, viewport.y, viewport.width, viewport.height) == (100, 0, 1080, 720)
    assert viewport.matches_gba_aspect is True


def test_detect_gba_viewport_flags_full_16_by_9_overlay_as_non_gba_aspect() -> None:
    # A full-frame decorative streamer bezel leaves no black bars, so aspect stays ~1.78.
    overlay_frame = _make_canvas(1280, 720, inner_box=(0, 0, 1280, 720), fill_bgr=(90, 90, 200))

    viewport = detect_gba_viewport([overlay_frame])

    assert (viewport.width, viewport.height) == (1280, 720)
    assert viewport.aspect_ratio == pytest.approx(16 / 9, abs=0.01)
    assert viewport.matches_gba_aspect is False


def test_crop_and_normalize_upscales_native_gba_cleanly() -> None:
    native_gba = _make_canvas(240, 160, inner_box=(0, 0, 240, 160), fill_bgr=(248, 248, 248))
    # Draw a crisp 2x2 red marker pixel to verify nearest-neighbor preserves exact color.
    native_gba[10:12, 20:22] = (0, 0, 255)

    viewport = detect_gba_viewport([native_gba])
    normalized = crop_and_normalize_frame(native_gba, viewport)

    assert normalized.shape == (CANONICAL_GBA_HEIGHT, CANONICAL_GBA_WIDTH, 3)
    assert tuple(int(c) for c in normalized[20, 40]) == (0, 0, 255)


def test_detect_viewport_from_paths_loads_pngs_from_disk(tmp_path: Path) -> None:
    frame_a = _make_canvas(640, 360, inner_box=(50, 0, 540, 360))
    frame_b = _make_canvas(640, 360, inner_box=None)
    path_a = tmp_path / "frame_000001.png"
    path_b = tmp_path / "frame_000002.png"
    cv2.imwrite(str(path_a), frame_a)
    cv2.imwrite(str(path_b), frame_b)

    viewport = detect_viewport_from_paths([path_b, path_a])

    assert (viewport.x, viewport.y, viewport.width, viewport.height) == (50, 0, 540, 360)
    assert viewport.matches_gba_aspect is True


def test_detect_gba_viewport_strips_static_white_bezel_via_temporal_range() -> None:
    # Simulate YouTube white Pokeball sidebars that stay constant while the 3:2 GBA screen changes.
    frame_a = np.full((360, 640, 3), (240, 240, 240), dtype=np.uint8)
    frame_b = np.full((360, 640, 3), (240, 240, 240), dtype=np.uint8)
    frame_a[:, 50:590] = (90, 140, 110)
    frame_b[:, 50:590] = (170, 210, 195)

    viewport = detect_gba_viewport([frame_a, frame_b])

    assert (viewport.x, viewport.y, viewport.width, viewport.height) == (50, 0, 540, 360)
    assert viewport.aspect_ratio == pytest.approx(1.5, abs=0.001)
    assert viewport.matches_gba_aspect is True


def test_detect_gba_viewport_rejects_empty_input() -> None:
    with pytest.raises(ViewportDetectionError):
        detect_gba_viewport([])
