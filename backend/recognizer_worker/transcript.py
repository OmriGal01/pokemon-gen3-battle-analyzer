from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from backend.media_worker.segmentation import MediaManifest
from backend.recognizer_worker.ocr import (
    TextRecognizer,
    correct_vocabulary_term,
    parse_nameplate_text,
)
from backend.recognizer_worker.visual_extractors import (
    ENEMY_NAMEPLATE_ROI,
    PARTY_SLOT_ROIS,
    PLAYER_NAMEPLATE_ROI,
    HpBarColor,
    is_full_battle_dialogue_box,
    preprocess_battle_dialogue_roi,
    preprocess_nameplate_roi,
    read_hp_bar,
    select_stable_text_frames,
)

DEFAULT_DIALOGUE_RULES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gen3" / "dialogue_rules.json"
)

_USED_PATTERN = re.compile(r"^(?P<actor>.+?)\s+used\s+(?P<action>.+?)[!.]?$", re.IGNORECASE)
_FAINTED_PATTERN = re.compile(r"^(?P<actor>.+?)\s+fainted[!.]?$", re.IGNORECASE)


class BattleEventType(StrEnum):
    MOVE_USED = "move_used"
    SUPER_EFFECTIVE = "super_effective"
    NOT_VERY_EFFECTIVE = "not_very_effective"
    NO_EFFECT = "no_effect"
    CRITICAL_HIT = "critical_hit"
    ATTACK_MISSED = "attack_missed"
    HEAL_ITEM = "heal_item"
    SWITCH_IN = "switch_in"
    FAINTED = "fainted"
    STATUS_INFLICTED = "status_inflicted"
    OTHER = "other"


class ActorSide(StrEnum):
    PLAYER = "player"
    OPPONENT = "opponent"
    UNKNOWN = "unknown"


_SWITCH_PATTERNS: tuple[tuple[re.Pattern[str], ActorSide], ...] = (
    (re.compile(r"^go[!,\s]+(?P<species>[A-Za-z0-9'\-\s]+?)[!.]?$", re.IGNORECASE), ActorSide.PLAYER),
    (re.compile(r"sent\s+out\s+(?P<species>[A-Za-z0-9'\-\s]+?)[!.]?$", re.IGNORECASE), ActorSide.OPPONENT),
)


class HpSnapshot(BaseModel):
    timestamp_seconds: float
    player_species: str | None = None
    player_level: int | None = None
    player_hp_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    player_hp_color: HpBarColor = HpBarColor.HIDDEN
    opponent_species: str | None = None
    opponent_level: int | None = None
    opponent_hp_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    opponent_hp_color: HpBarColor = HpBarColor.HIDDEN


class BattleEvent(BaseModel):
    timestamp_seconds: float
    event_type: BattleEventType
    actor_side: ActorSide = ActorSide.UNKNOWN
    actor_species: str | None = None
    target_species: str | None = None
    move_name: str | None = None
    item_name: str | None = None
    status_name: str | None = None
    player_hp_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    opponent_hp_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    raw_ocr_text: str
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    evidence_frame_path: str | None = None


class ObservedPartyMember(BaseModel):
    species: str
    level: int | None = Field(default=None, ge=1, le=100)
    first_seen_seconds: float
    observed_from: Literal["battle", "party_menu"]


class BattleRecord(BaseModel):
    battle_index: int
    start_seconds: float
    end_seconds: float
    player_pokemon_seen: list[str] = Field(default_factory=list)
    opponent_pokemon_seen: list[str] = Field(default_factory=list)
    events: list[BattleEvent] = Field(default_factory=list)
    hp_timeline: list[HpSnapshot] = Field(default_factory=list)


class BattleTranscript(BaseModel):
    """Structured battle log extracted purely from gameplay video frames."""

    job_id: str
    ocr_engine: str
    observed_party: list[ObservedPartyMember] = Field(default_factory=list)
    battles: list[BattleRecord] = Field(default_factory=list)
    scene_summary_seconds: dict[str, float] = Field(default_factory=dict)
    transcript_hash: str


@dataclass(frozen=True)
class DialogueRules:
    """Data-driven Gen 3 dialogue patterns loaded from `data/gen3/dialogue_rules.json`."""

    opponent_prefixes: tuple[str, ...]
    opponent_trainer_titles: tuple[str, ...]
    healing_items: tuple[str, ...]
    outcome_rules: tuple[tuple[BattleEventType, tuple[str, ...]], ...]
    status_rules: tuple[tuple[str, re.Pattern[str]], ...]


@lru_cache(maxsize=4)
def load_dialogue_rules(rules_path: Path = DEFAULT_DIALOGUE_RULES_PATH) -> DialogueRules:
    raw = json.loads(rules_path.read_text(encoding="utf-8"))
    outcome_rules = tuple(
        (BattleEventType(entry["event_type"]), tuple(p.lower() for p in entry["patterns"]))
        for entry in raw["outcome_rules"]
    )
    status_rules = tuple(
        (str(entry["status_name"]), re.compile(entry["pattern"], re.IGNORECASE))
        for entry in raw["status_rules"]
    )
    return DialogueRules(
        opponent_prefixes=tuple(p.lower() for p in raw["opponent_prefixes"]),
        opponent_trainer_titles=tuple(t.lower() for t in raw["opponent_trainer_titles"]),
        healing_items=tuple(raw["healing_items"]),
        outcome_rules=outcome_rules,
        status_rules=status_rules,
    )


@dataclass(frozen=True)
class _DialogueContext:
    cleaned_text: str
    lower_text: str
    timestamp_seconds: float
    ocr_confidence: float
    species_vocabulary: Sequence[str]
    move_vocabulary: Sequence[str]
    active_player_species: str | None
    active_opponent_species: str | None
    last_move_actor_side: ActorSide
    player_hp_percent: float | None
    opponent_hp_percent: float | None
    evidence_frame_path: str | None
    rules: DialogueRules

    def species_for_side(self, side: ActorSide) -> str | None:
        return {
            ActorSide.PLAYER: self.active_player_species,
            ActorSide.OPPONENT: self.active_opponent_species,
        }.get(side)

    def target_for_side(self, side: ActorSide) -> str | None:
        return {
            ActorSide.PLAYER: self.active_opponent_species,
            ActorSide.OPPONENT: self.active_player_species,
        }.get(side)

    def build_event(
        self,
        *,
        event_type: BattleEventType,
        actor_side: ActorSide = ActorSide.UNKNOWN,
        actor_species: str | None = None,
        target_species: str | None = None,
        move_name: str | None = None,
        item_name: str | None = None,
        status_name: str | None = None,
    ) -> BattleEvent:
        return BattleEvent(
            timestamp_seconds=self.timestamp_seconds,
            event_type=event_type,
            actor_side=actor_side,
            actor_species=actor_species,
            target_species=target_species,
            move_name=move_name,
            item_name=item_name,
            status_name=status_name,
            player_hp_percent=self.player_hp_percent,
            opponent_hp_percent=self.opponent_hp_percent,
            raw_ocr_text=self.cleaned_text,
            ocr_confidence=self.ocr_confidence,
            evidence_frame_path=self.evidence_frame_path,
        )


DialogueParser = Callable[[_DialogueContext], BattleEvent | None]


def _detect_actor_side(actor_phrase: str, rules: DialogueRules) -> tuple[ActorSide, str]:
    cleaned = actor_phrase.strip()
    lower = cleaned.lower()
    for prefix in rules.opponent_prefixes:
        token = prefix.strip()
        pattern = re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)
        if pattern.search(lower):
            remainder = pattern.sub(" ", cleaned).strip()
            return ActorSide.OPPONENT, " ".join(remainder.split())
    return ActorSide.PLAYER, cleaned


def _parse_outcome_rule(ctx: _DialogueContext) -> BattleEvent | None:
    for event_type, phrases in ctx.rules.outcome_rules:
        if any(phrase in ctx.lower_text for phrase in phrases):
            explicit_side, _ = _detect_actor_side(ctx.cleaned_text, ctx.rules)
            side = ActorSide.OPPONENT if explicit_side == ActorSide.OPPONENT else ctx.last_move_actor_side
            return ctx.build_event(
                event_type=event_type,
                actor_side=side,
                actor_species=ctx.species_for_side(side),
                target_species=ctx.target_for_side(side),
            )
    return None


def _parse_fainted(ctx: _DialogueContext) -> BattleEvent | None:
    match = _FAINTED_PATTERN.match(ctx.cleaned_text)
    if match is None:
        return None
    side, raw_name = _detect_actor_side(match.group("actor"), ctx.rules)
    species, _ = correct_vocabulary_term(raw_name, ctx.species_vocabulary)
    return ctx.build_event(
        event_type=BattleEventType.FAINTED,
        actor_side=side,
        actor_species=species or ctx.species_for_side(side),
    )


def _parse_switch_in(ctx: _DialogueContext) -> BattleEvent | None:
    for pattern, side in _SWITCH_PATTERNS:
        match = pattern.search(ctx.cleaned_text)
        if match is not None:
            species, _ = correct_vocabulary_term(match.group("species"), ctx.species_vocabulary)
            return ctx.build_event(
                event_type=BattleEventType.SWITCH_IN,
                actor_side=side,
                actor_species=species,
            )
    return None


def _parse_used_action(ctx: _DialogueContext) -> BattleEvent | None:
    match = _USED_PATTERN.match(ctx.cleaned_text)
    if match is None:
        return None

    raw_actor = match.group("actor")
    raw_action = match.group("action")
    item_name, item_score = correct_vocabulary_term(
        raw_action,
        ctx.rules.healing_items,
        min_score=84.0,
    )
    if item_name is not None and item_score >= 84.0:
        is_opponent = any(title in raw_actor.lower() for title in ctx.rules.opponent_trainer_titles)
        side = ActorSide.OPPONENT if is_opponent else ActorSide.PLAYER
        return ctx.build_event(
            event_type=BattleEventType.HEAL_ITEM,
            actor_side=side,
            actor_species=ctx.species_for_side(side),
            item_name=item_name,
        )

    side, raw_name = _detect_actor_side(raw_actor, ctx.rules)
    species, _ = correct_vocabulary_term(raw_name, ctx.species_vocabulary)
    move_name, _ = correct_vocabulary_term(raw_action, ctx.move_vocabulary)
    return ctx.build_event(
        event_type=BattleEventType.MOVE_USED,
        actor_side=side,
        actor_species=species or ctx.species_for_side(side),
        target_species=ctx.target_for_side(side),
        move_name=move_name or raw_action.strip().title(),
    )


def _parse_status_rule(ctx: _DialogueContext) -> BattleEvent | None:
    for status_name, pattern in ctx.rules.status_rules:
        if pattern.search(ctx.cleaned_text):
            side, _ = _detect_actor_side(ctx.cleaned_text, ctx.rules)
            return ctx.build_event(
                event_type=BattleEventType.STATUS_INFLICTED,
                actor_side=side,
                actor_species=ctx.species_for_side(side),
                status_name=status_name,
            )
    return None


# Ordered from most specific outcome phrases to general move/status patterns.
_DIALOGUE_PARSERS: tuple[DialogueParser, ...] = (
    _parse_outcome_rule,
    _parse_fainted,
    _parse_switch_in,
    _parse_used_action,
    _parse_status_rule,
)


def parse_battle_dialogue_event(
    *,
    raw_text: str,
    timestamp_seconds: float,
    ocr_confidence: float,
    species_vocabulary: Sequence[str],
    move_vocabulary: Sequence[str],
    active_player_species: str | None = None,
    active_opponent_species: str | None = None,
    last_move_actor_side: ActorSide = ActorSide.UNKNOWN,
    player_hp_percent: float | None = None,
    opponent_hp_percent: float | None = None,
    evidence_frame_path: str | None = None,
    rules: DialogueRules | None = None,
) -> BattleEvent | None:
    """Convert one stabilized GBA dialogue string into a typed `BattleEvent`."""
    cleaned = " ".join(raw_text.split()).strip()
    if not cleaned:
        return None

    context = _DialogueContext(
        cleaned_text=cleaned,
        lower_text=cleaned.lower(),
        timestamp_seconds=timestamp_seconds,
        ocr_confidence=ocr_confidence,
        species_vocabulary=species_vocabulary,
        move_vocabulary=move_vocabulary,
        active_player_species=active_player_species,
        active_opponent_species=active_opponent_species,
        last_move_actor_side=last_move_actor_side,
        player_hp_percent=player_hp_percent,
        opponent_hp_percent=opponent_hp_percent,
        evidence_frame_path=evidence_frame_path,
        rules=rules or load_dialogue_rules(),
    )

    for parser in _DIALOGUE_PARSERS:
        parsed = parser(context)
        if parsed is not None:
            return parsed

    return context.build_event(event_type=BattleEventType.OTHER)


def compute_transcript_hash(
    *,
    observed_party: Sequence[ObservedPartyMember],
    battles: Sequence[BattleRecord],
) -> str:
    """Compute a stable SHA-256 fingerprint independent of job_id or local disk paths."""
    canonical_payload = {
        "observed_party": [
            {"species": member.species, "level": member.level}
            for member in observed_party
        ],
        "battles": [
            {
                "battle_index": battle.battle_index,
                "player_pokemon_seen": battle.player_pokemon_seen,
                "opponent_pokemon_seen": battle.opponent_pokemon_seen,
                "events": [
                    {
                        "timestamp_seconds": event.timestamp_seconds,
                        "event_type": event.event_type.value,
                        "actor_side": event.actor_side.value,
                        "actor_species": event.actor_species,
                        "target_species": event.target_species,
                        "move_name": event.move_name,
                        "item_name": event.item_name,
                        "status_name": event.status_name,
                    }
                    for event in battle.events
                    if event.event_type != BattleEventType.OTHER
                ],
            }
            for battle in battles
        ],
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _record_observed_party_member(
    observed_by_species: dict[str, ObservedPartyMember],
    *,
    species: str | None,
    level: int | None,
    timestamp_seconds: float,
    observed_from: Literal["battle", "party_menu"],
) -> None:
    if not species:
        return
    existing = observed_by_species.get(species)
    if existing is None:
        observed_by_species[species] = ObservedPartyMember(
            species=species,
            level=level,
            first_seen_seconds=timestamp_seconds,
            observed_from=observed_from,
        )
    elif existing.level is None and level is not None:
        observed_by_species[species] = existing.model_copy(update={"level": level})


@dataclass
class _BattleStateTracker:
    """Tracks active player/opponent species and observed party state within one battle."""

    observed_by_species: dict[str, ObservedPartyMember]
    active_species: dict[ActorSide, str | None] = field(
        default_factory=lambda: {ActorSide.PLAYER: None, ActorSide.OPPONENT: None}
    )
    active_level: dict[ActorSide, int | None] = field(
        default_factory=lambda: {ActorSide.PLAYER: None, ActorSide.OPPONENT: None}
    )
    seen_by_side: dict[ActorSide, list[str]] = field(
        default_factory=lambda: {ActorSide.PLAYER: [], ActorSide.OPPONENT: []}
    )
    last_move_actor_side: ActorSide = ActorSide.UNKNOWN

    def register_active(
        self,
        *,
        side: ActorSide,
        species: str | None,
        level: int | None,
        timestamp_seconds: float,
    ) -> None:
        if side not in self.active_species or not species:
            return
        self.active_species[side] = species
        if level is not None:
            self.active_level[side] = level
        if species not in self.seen_by_side[side]:
            self.seen_by_side[side].append(species)
        if side == ActorSide.PLAYER:
            _record_observed_party_member(
                self.observed_by_species,
                species=species,
                level=level if level is not None else self.active_level[side],
                timestamp_seconds=timestamp_seconds,
                observed_from="battle",
            )


def _extract_party_menu_members(
    manifest: MediaManifest,
    recognizer: TextRecognizer,
    species_vocabulary: Sequence[str],
    observed_by_species: dict[str, ObservedPartyMember],
) -> None:
    frames_by_index = {frame.index: frame for frame in manifest.frames}
    for interval in manifest.party_menu_intervals:
        if not interval.frame_indices:
            continue
        mid_index = interval.frame_indices[len(interval.frame_indices) // 2]
        classified = frames_by_index.get(mid_index)
        if classified is None:
            continue
        image = cv2.imread(classified.normalized_image_path)
        if image is None:
            continue
        for slot_roi in PARTY_SLOT_ROIS:
            patch = preprocess_nameplate_roi(image, roi=slot_roi)
            ocr_result = recognizer.recognize(patch)
            species, level = parse_nameplate_text(ocr_result.text, species_vocabulary)
            _record_observed_party_member(
                observed_by_species,
                species=species,
                level=level,
                timestamp_seconds=classified.timestamp_seconds,
                observed_from="party_menu",
            )


def _hp_color_for_percent(hp_percent: float) -> HpBarColor:
    if hp_percent <= 0.0:
        return HpBarColor.EMPTY
    if hp_percent <= 20.0:
        return HpBarColor.RED
    if hp_percent <= 50.0:
        return HpBarColor.YELLOW
    return HpBarColor.GREEN


def smooth_hp_timeline(
    timeline: Sequence[HpSnapshot],
    *,
    max_dropout_run: int = 4,
    min_dip_drop_percent: float = 15.0,
    leading_slide_jump_percent: float = 25.0,
) -> list[HpSnapshot]:
    """Repair HUD slide-in ramps and transient occlusion/hit-shake dips without masking real damage."""
    smoothed = [snap.model_copy() for snap in timeline]
    total = len(smoothed)
    if total < 3:
        return smoothed

    side_fields = (
        ("player_species", "player_hp_percent", "player_hp_color"),
        ("opponent_species", "opponent_hp_percent", "opponent_hp_color"),
    )

    for species_attr, hp_attr, color_attr in side_fields:
        # Pass 1: Clear 1-2 frame HUD slide-in artifacts where a Pokémon appears at very low HP
        # (e.g., 3.1%) and immediately jumps up >=25% to its real HP on the next frame(s).
        for idx in range(total - 1):
            curr_hp = getattr(smoothed[idx], hp_attr)
            prev_hp = getattr(smoothed[idx - 1], hp_attr) if idx > 0 else None
            if curr_hp is None or (prev_hp is not None and prev_hp > 0.0):
                continue
            lookahead_end = min(total, idx + 3)
            future_vals = [
                getattr(smoothed[j], hp_attr)
                for j in range(idx + 1, lookahead_end)
                if getattr(smoothed[j], hp_attr) is not None
            ]
            if future_vals and max(future_vals) - curr_hp >= leading_slide_jump_percent:
                setattr(smoothed[idx], hp_attr, None)
                setattr(smoothed[idx], color_attr, HpBarColor.HIDDEN)

        # Pass 2: Interpolate short 1-4 frame downward spikes (0%, hidden, or partial menu occlusion
        # like 100% -> 48% -> 100%) when the same species sits higher both before and after.
        idx = 1
        while idx < total - 1:
            prev_hp = getattr(smoothed[idx - 1], hp_attr)
            curr_hp = getattr(smoothed[idx], hp_attr)
            if prev_hp is None or prev_hp <= 0.0:
                idx += 1
                continue

            is_glitch_start = curr_hp is None or (prev_hp - curr_hp) >= min_dip_drop_percent
            if not is_glitch_start:
                idx += 1
                continue

            # Look ahead up to `max_dropout_run` frames for a recovery back up near `prev_hp`.
            recovery_idx: int | None = None
            max_probe = min(total - 1, idx + max_dropout_run)
            for probe in range(idx + 1, max_probe + 1):
                probe_hp = getattr(smoothed[probe], hp_attr)
                if probe_hp is None:
                    continue
                same_species = (
                    getattr(smoothed[idx - 1], species_attr) == getattr(smoothed[probe], species_attr)
                    or getattr(smoothed[idx - 1], species_attr) is None
                    or getattr(smoothed[probe], species_attr) is None
                )
                if not same_species:
                    break
                segment_vals = [
                    getattr(smoothed[k], hp_attr)
                    for k in range(idx, probe)
                    if getattr(smoothed[k], hp_attr) is not None
                ]
                lowest_in_dip = min(segment_vals) if segment_vals else 0.0
                surrounding_floor = min(prev_hp, probe_hp)
                is_zero_or_hidden_dropout = lowest_in_dip == 0.0
                # Partial non-zero dips (like YES/NO menu occlusion) rebound back to ~prev_hp,
                # whereas a genuine red-HP close call followed by switching/healing lands elsewhere.
                is_partial_occlusion_rebound = (
                    abs(probe_hp - prev_hp) <= 6.0
                    and (surrounding_floor - lowest_in_dip) >= min_dip_drop_percent
                )
                if surrounding_floor >= 10.0 and (
                    (is_zero_or_hidden_dropout and (surrounding_floor - lowest_in_dip) >= min_dip_drop_percent)
                    or is_partial_occlusion_rebound
                ):
                    recovery_idx = probe
                    break

            if recovery_idx is not None:
                next_hp = getattr(smoothed[recovery_idx], hp_attr)
                assert next_hp is not None
                run_length = recovery_idx - idx
                for offset in range(run_length):
                    fraction = (offset + 1) / (run_length + 1)
                    interpolated = round(prev_hp + (next_hp - prev_hp) * fraction, 1)
                    setattr(smoothed[idx + offset], hp_attr, interpolated)
                    setattr(smoothed[idx + offset], color_attr, _hp_color_for_percent(interpolated))
                idx = recovery_idx
            else:
                idx += 1

    return smoothed


def build_battle_transcript(
    *,
    manifest: MediaManifest,
    recognizer: TextRecognizer,
    species_vocabulary: Sequence[str],
    move_vocabulary: Sequence[str],
    rules: DialogueRules | None = None,
) -> BattleTranscript:
    """Run visual extraction and OCR over battle and party intervals to build a transcript."""
    active_rules = rules or load_dialogue_rules()
    frames_by_index = {frame.index: frame for frame in manifest.frames}
    observed_by_species: dict[str, ObservedPartyMember] = {}

    _extract_party_menu_members(manifest, recognizer, species_vocabulary, observed_by_species)

    nameplate_rois = (
        (ActorSide.PLAYER, "player", PLAYER_NAMEPLATE_ROI),
        (ActorSide.OPPONENT, "enemy", ENEMY_NAMEPLATE_ROI),
    )

    battles: list[BattleRecord] = []
    for battle_idx, interval in enumerate(manifest.battle_intervals, start=1):
        loaded_images: list[tuple[int, float, str, np.ndarray]] = []
        for idx in interval.frame_indices:
            classified = frames_by_index.get(idx)
            if classified is None:
                continue
            image = cv2.imread(classified.normalized_image_path)
            if image is not None:
                loaded_images.append(
                    (classified.index, classified.timestamp_seconds, classified.normalized_image_path, image)
                )

        if not loaded_images:
            continue

        # Blank out non-dialogue frames (e.g., FIGHT/BAG command menus and move selection screens)
        # so stability debouncing and OCR only inspect full-width teal action dialogue boxes.
        preprocessed_dialogues: list[np.ndarray] = []
        for _idx, _ts, _path, image in loaded_images:
            cleaned_box = preprocess_battle_dialogue_roi(image)
            if is_full_battle_dialogue_box(image):
                preprocessed_dialogues.append(cleaned_box)
            else:
                preprocessed_dialogues.append(np.full_like(cleaned_box, 255))
        stable_positions = set(select_stable_text_frames(preprocessed_dialogues))

        tracker = _BattleStateTracker(observed_by_species=observed_by_species)
        hp_timeline: list[HpSnapshot] = []
        events: list[BattleEvent] = []

        for pos, (_frame_idx, timestamp, image_path, image) in enumerate(loaded_images):
            hp_by_side = {
                ActorSide.PLAYER: read_hp_bar(image, side="player"),
                ActorSide.OPPONENT: read_hp_bar(image, side="enemy"),
            }

            for side, _hp_key, roi in nameplate_rois:
                if hp_by_side[side].is_visible and (
                    tracker.active_species[side] is None or pos in stable_positions
                ):
                    plate_ocr = recognizer.recognize(preprocess_nameplate_roi(image, roi=roi))
                    species, level = parse_nameplate_text(plate_ocr.text, species_vocabulary)
                    tracker.register_active(
                        side=side,
                        species=species,
                        level=level,
                        timestamp_seconds=timestamp,
                    )

            hp_timeline.append(
                HpSnapshot(
                    timestamp_seconds=timestamp,
                    player_species=tracker.active_species[ActorSide.PLAYER],
                    player_level=tracker.active_level[ActorSide.PLAYER],
                    player_hp_percent=hp_by_side[ActorSide.PLAYER].hp_percent,
                    player_hp_color=hp_by_side[ActorSide.PLAYER].color,
                    opponent_species=tracker.active_species[ActorSide.OPPONENT],
                    opponent_level=tracker.active_level[ActorSide.OPPONENT],
                    opponent_hp_percent=hp_by_side[ActorSide.OPPONENT].hp_percent,
                    opponent_hp_color=hp_by_side[ActorSide.OPPONENT].color,
                )
            )

            if pos not in stable_positions:
                continue

            dialogue_ocr = recognizer.recognize(preprocessed_dialogues[pos])
            event = parse_battle_dialogue_event(
                raw_text=dialogue_ocr.text,
                timestamp_seconds=timestamp,
                ocr_confidence=dialogue_ocr.confidence,
                species_vocabulary=species_vocabulary,
                move_vocabulary=move_vocabulary,
                active_player_species=tracker.active_species[ActorSide.PLAYER],
                active_opponent_species=tracker.active_species[ActorSide.OPPONENT],
                last_move_actor_side=tracker.last_move_actor_side,
                player_hp_percent=hp_by_side[ActorSide.PLAYER].hp_percent,
                opponent_hp_percent=hp_by_side[ActorSide.OPPONENT].hp_percent,
                evidence_frame_path=image_path,
                rules=active_rules,
            )
            if event is None:
                continue

            if event.event_type == BattleEventType.MOVE_USED:
                tracker.last_move_actor_side = event.actor_side
            if event.event_type in {BattleEventType.MOVE_USED, BattleEventType.SWITCH_IN}:
                tracker.register_active(
                    side=event.actor_side,
                    species=event.actor_species,
                    level=None,
                    timestamp_seconds=timestamp,
                )

            events.append(event)

        battles.append(
            BattleRecord(
                battle_index=battle_idx,
                start_seconds=interval.start_seconds,
                end_seconds=interval.end_seconds,
                player_pokemon_seen=tracker.seen_by_side[ActorSide.PLAYER],
                opponent_pokemon_seen=tracker.seen_by_side[ActorSide.OPPONENT],
                events=events,
                hp_timeline=smooth_hp_timeline(hp_timeline),
            )
        )

    observed_party = sorted(
        observed_by_species.values(),
        key=lambda member: (member.first_seen_seconds, member.species),
    )
    transcript_hash = compute_transcript_hash(observed_party=observed_party, battles=battles)

    return BattleTranscript(
        job_id=manifest.job_id,
        ocr_engine=recognizer.engine_name,
        observed_party=observed_party,
        battles=battles,
        scene_summary_seconds=manifest.scene_summary_seconds,
        transcript_hash=transcript_hash,
    )
