from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

RoiBox = tuple[int, int, int, int]

DEFAULT_UI_LAYOUT_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gen3" / "ui_layout.json"
)


@dataclass(frozen=True)
class Gen3UiLayout:
    """Canonical GBA geometry and HUD regions loaded from `data/gen3/ui_layout.json`."""

    canonical_width: int
    canonical_height: int
    gba_aspect_ratio: float
    aspect_ratio_tolerance: float
    enemy_hud_card: RoiBox
    player_hud_card: RoiBox
    battle_bottom_left: RoiBox
    battle_bottom_right: RoiBox
    enemy_hp_bar: RoiBox
    player_hp_bar: RoiBox
    enemy_nameplate: RoiBox
    player_nameplate: RoiBox
    battle_dialogue: RoiBox
    party_main_area: RoiBox
    party_prompt_bar: RoiBox
    bag_list_panel: RoiBox
    bag_description_box: RoiBox
    party_slot_rois: tuple[RoiBox, ...]


def _to_roi(values: list[int]) -> RoiBox:
    if len(values) != 4:
        raise ValueError(f"Expected 4 ROI coordinates [x1, y1, x2, y2], got {values}")
    return (int(values[0]), int(values[1]), int(values[2]), int(values[3]))


@lru_cache(maxsize=4)
def load_ui_layout(layout_path: Path = DEFAULT_UI_LAYOUT_PATH) -> Gen3UiLayout:
    raw = json.loads(layout_path.read_text(encoding="utf-8"))
    rois = raw["rois"]
    return Gen3UiLayout(
        canonical_width=int(raw["canonical_width"]),
        canonical_height=int(raw["canonical_height"]),
        gba_aspect_ratio=float(raw["gba_aspect_ratio"]),
        aspect_ratio_tolerance=float(raw["aspect_ratio_tolerance"]),
        enemy_hud_card=_to_roi(rois["enemy_hud_card"]),
        player_hud_card=_to_roi(rois["player_hud_card"]),
        battle_bottom_left=_to_roi(rois["battle_bottom_left"]),
        battle_bottom_right=_to_roi(rois["battle_bottom_right"]),
        enemy_hp_bar=_to_roi(rois["enemy_hp_bar"]),
        player_hp_bar=_to_roi(rois["player_hp_bar"]),
        enemy_nameplate=_to_roi(rois["enemy_nameplate"]),
        player_nameplate=_to_roi(rois["player_nameplate"]),
        battle_dialogue=_to_roi(rois["battle_dialogue"]),
        party_main_area=_to_roi(rois["party_main_area"]),
        party_prompt_bar=_to_roi(rois["party_prompt_bar"]),
        bag_list_panel=_to_roi(rois["bag_list_panel"]),
        bag_description_box=_to_roi(rois["bag_description_box"]),
        party_slot_rois=tuple(_to_roi(slot) for slot in raw["party_slot_rois"]),
    )
