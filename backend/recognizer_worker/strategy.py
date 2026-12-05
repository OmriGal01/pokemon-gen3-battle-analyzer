from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from backend.recognizer_worker.gen3_data import (
    Gen3KnowledgeBase,
    MoveCategory,
    load_gen3_knowledge_base,
)
from backend.recognizer_worker.transcript import (
    ActorSide,
    BattleEvent,
    BattleEventType,
    BattleRecord,
    BattleTranscript,
)
from backend.recognizer_worker.visual_extractors import HpBarColor
from backend.shared.models import ReferencePokemon

PartySource = Literal["observed_from_video", "optional_reference_team"]
RiskRating = Literal["low", "medium", "high"]

DEFAULT_STRATEGY_RULES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gen3" / "strategy_rules.json"
)

_RNG_FIELD_BY_EVENT: dict[tuple[BattleEventType, ActorSide], str] = {
    (BattleEventType.CRITICAL_HIT, ActorSide.PLAYER): "player_critical_hits",
    (BattleEventType.CRITICAL_HIT, ActorSide.OPPONENT): "opponent_critical_hits",
    (BattleEventType.ATTACK_MISSED, ActorSide.PLAYER): "player_misses",
    (BattleEventType.ATTACK_MISSED, ActorSide.OPPONENT): "opponent_misses",
    (BattleEventType.STATUS_INFLICTED, ActorSide.PLAYER): "statuses_inflicted_on_player",
    (BattleEventType.STATUS_INFLICTED, ActorSide.OPPONENT): "statuses_inflicted_on_opponent",
}


class StrategyRules(BaseModel):
    """Tunable coaching thresholds and scoring weights loaded from `data/gen3/strategy_rules.json`."""

    stat_mismatch_gap: int
    switch_improvement_threshold: float
    close_call_hp_threshold: float
    low_hp_stay_in_threshold: float
    risky_incoming_stab_multiplier: float
    risky_matchup_score_threshold: float
    risk_rating: dict[str, int]
    mvp_weights: dict[str, int]


@lru_cache(maxsize=4)
def load_strategy_rules(rules_path: Path = DEFAULT_STRATEGY_RULES_PATH) -> StrategyRules:
    raw = json.loads(rules_path.read_text(encoding="utf-8"))
    return StrategyRules.model_validate(raw)


class FindingSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    HIGH_RISK = "high_risk"


class FindingCategory(StrEnum):
    SUBOPTIMAL_MATCHUP = "suboptimal_matchup"
    SUBOPTIMAL_MOVE = "suboptimal_move"
    GEN3_PHYSICAL_SPECIAL_MISMATCH = "gen3_physical_special_mismatch"
    RISKY_LOW_HP_STAY_IN = "risky_low_hp_stay_in"
    CLOSE_CALL = "close_call"
    FAINT_SUFFERED = "faint_suffered"


class SwitchRecommendation(BaseModel):
    recommended_species: str
    source: PartySource
    current_matchup_score: float
    recommended_matchup_score: float
    reason: str


class StrategyFinding(BaseModel):
    battle_index: int
    timestamp_seconds: float
    severity: FindingSeverity
    category: FindingCategory
    title: str
    detail: str
    player_species: str | None = None
    opponent_species: str | None = None
    move_name: str | None = None
    switch_recommendation: SwitchRecommendation | None = None
    evidence_frame_path: str | None = None


class RngAudit(BaseModel):
    player_critical_hits: int = 0
    opponent_critical_hits: int = 0
    player_misses: int = 0
    opponent_misses: int = 0
    statuses_inflicted_on_player: int = 0
    statuses_inflicted_on_opponent: int = 0


class PokemonBoxScore(BaseModel):
    species: str
    moves_used: int = 0
    super_effective_moves: int = 0
    resisted_or_immune_moves: int = 0
    lowest_hp_percent: float | None = None
    close_calls: int = 0
    faints: int = 0


class BattleStrategySummary(BaseModel):
    battle_index: int
    start_seconds: float
    end_seconds: float
    risk_rating: RiskRating
    player_attacks: int = 0
    super_effective_attacks: int = 0
    resisted_or_immune_attacks: int = 0
    heals_used_by_player: int = 0
    faints_suffered: int = 0
    close_calls: int = 0
    findings: list[StrategyFinding] = Field(default_factory=list)


class StrategyReport(BaseModel):
    """Complete deterministic coaching report produced with zero LLM calls."""

    job_id: str
    transcript_hash: str
    overall_risk_rating: RiskRating
    party_sources_used: dict[PartySource, list[str]]
    battles: list[BattleStrategySummary] = Field(default_factory=list)
    rng_audit: RngAudit = Field(default_factory=RngAudit)
    party_box_score: list[PokemonBoxScore] = Field(default_factory=list)
    mvp_species: str | None = None
    scene_summary_seconds: dict[str, float] = Field(default_factory=dict)


@dataclass(frozen=True)
class _CandidateMember:
    species: str
    source: PartySource


def _build_candidate_party(
    transcript: BattleTranscript,
    optional_reference_team: Sequence[ReferencePokemon],
    kb: Gen3KnowledgeBase,
) -> tuple[list[_CandidateMember], dict[PartySource, list[str]]]:
    candidates: list[_CandidateMember] = []
    seen_lower: set[str] = set()
    sources_map: dict[PartySource, list[str]] = {
        "observed_from_video": [],
        "optional_reference_team": [],
    }

    source_streams: tuple[tuple[PartySource, Sequence[str]], ...] = (
        ("observed_from_video", [m.species for m in transcript.observed_party]),
        ("optional_reference_team", [m.species for m in optional_reference_team]),
    )
    for source_label, raw_species_list in source_streams:
        for raw_species in raw_species_list:
            pokemon = kb.get_pokemon(raw_species)
            canonical = pokemon.name if pokemon else raw_species
            if canonical.lower() not in seen_lower:
                seen_lower.add(canonical.lower())
                candidates.append(_CandidateMember(species=canonical, source=source_label))
                sources_map[source_label].append(canonical)

    return candidates, sources_map


def _find_better_switch(
    *,
    active_player: str,
    opponent: str,
    candidates: Sequence[_CandidateMember],
    fainted_species: set[str],
    kb: Gen3KnowledgeBase,
    rules: StrategyRules,
) -> SwitchRecommendation | None:
    current_eval = kb.evaluate_matchup(active_player, opponent)
    if current_eval is None:
        return None

    best_candidate: _CandidateMember | None = None
    best_eval = current_eval

    for candidate in candidates:
        if candidate.species.lower() == active_player.lower():
            continue
        if candidate.species.lower() in fainted_species:
            continue
        candidate_eval = kb.evaluate_matchup(candidate.species, opponent)
        if candidate_eval is not None and candidate_eval.score > best_eval.score:
            best_eval = candidate_eval
            best_candidate = candidate

    if best_candidate is None or (best_eval.score - current_eval.score) < rules.switch_improvement_threshold:
        return None

    source_note = {
        "observed_from_video": "seen in video",
        "optional_reference_team": "from optional reference team",
    }[best_candidate.source]
    reason = (
        f"{best_candidate.species} ({source_note}) hits {opponent} up to "
        f"{best_eval.best_offensive_stab_multiplier:g}x STAB and takes at most "
        f"{best_eval.worst_incoming_stab_multiplier:g}x STAB back "
        f"(vs. {active_player}'s {current_eval.best_offensive_stab_multiplier:g}x outgoing / "
        f"{current_eval.worst_incoming_stab_multiplier:g}x incoming)."
    )
    return SwitchRecommendation(
        recommended_species=best_candidate.species,
        source=best_candidate.source,
        current_matchup_score=current_eval.score,
        recommended_matchup_score=best_eval.score,
        reason=reason,
    )


def _check_gen3_physical_special_mismatch(
    *,
    battle_index: int,
    event: BattleEvent,
    kb: Gen3KnowledgeBase,
    rules: StrategyRules,
) -> StrategyFinding | None:
    if not event.actor_species or not event.move_name:
        return None
    pokemon = kb.get_pokemon(event.actor_species)
    move = kb.get_move(event.move_name)
    if pokemon is None or move is None or move.is_status or move.dynamic_type:
        return None

    category = kb.move_category(move)
    atk = pokemon.base_stats.attack
    spa = pokemon.base_stats.sp_attack

    mismatch_specs = {
        MoveCategory.SPECIAL: (
            atk - spa >= rules.stat_mismatch_gap,
            f"Gen 3 Special-type move on physical attacker ({pokemon.name})",
            f"{pokemon.name} used {move.name} ({move.move_type} is Special in Gen 3), "
            f"relying on base {spa} Sp.Atk instead of base {atk} Attack.",
        ),
        MoveCategory.PHYSICAL: (
            spa - atk >= rules.stat_mismatch_gap,
            f"Gen 3 Physical-type move on special attacker ({pokemon.name})",
            f"{pokemon.name} used {move.name} ({move.move_type} is Physical in Gen 3), "
            f"relying on base {atk} Attack instead of base {spa} Sp.Atk.",
        ),
    }
    spec = mismatch_specs.get(category) if category is not None else None
    if spec is None or not spec[0]:
        return None

    return StrategyFinding(
        battle_index=battle_index,
        timestamp_seconds=event.timestamp_seconds,
        severity=FindingSeverity.WARNING,
        category=FindingCategory.GEN3_PHYSICAL_SPECIAL_MISMATCH,
        title=spec[1],
        detail=spec[2],
        player_species=pokemon.name,
        opponent_species=event.target_species,
        move_name=move.name,
        evidence_frame_path=event.evidence_frame_path,
    )


def _detect_close_calls(battle: BattleRecord, rules: StrategyRules) -> list[StrategyFinding]:
    """Collapse consecutive Red-HP timeline frames into one close-call finding per danger window."""
    findings: list[StrategyFinding] = []
    in_danger = False
    min_hp = 100.0
    min_ts = 0.0
    danger_species: str | None = None
    danger_opponent: str | None = None

    def _flush_if_survived() -> None:
        nonlocal in_danger, min_hp
        if in_danger and min_hp > 0.0:
            species_label = danger_species or "Active Pokémon"
            opp_clause = f" against {danger_opponent}" if danger_opponent else ""
            findings.append(
                StrategyFinding(
                    battle_index=battle.battle_index,
                    timestamp_seconds=min_ts,
                    severity=FindingSeverity.HIGH_RISK,
                    category=FindingCategory.CLOSE_CALL,
                    title=f"Close call: {species_label} survived at {min_hp:.1f}% HP",
                    detail=f"{species_label} dropped into red HP ({min_hp:.1f}%){opp_clause}.",
                    player_species=danger_species,
                    opponent_species=danger_opponent,
                )
            )
        in_danger = False
        min_hp = 100.0

    for snapshot in battle.hp_timeline:
        hp = snapshot.player_hp_percent
        if hp is None:
            continue

        if hp == 0.0:
            # Faints are reported separately; don't double-count a faint as a survived close call.
            in_danger = False
            min_hp = 100.0
            continue

        is_red_zone = hp <= rules.close_call_hp_threshold or snapshot.player_hp_color == HpBarColor.RED
        if is_red_zone:
            if not in_danger or hp < min_hp:
                in_danger = True
                min_hp = hp
                min_ts = snapshot.timestamp_seconds
                danger_species = snapshot.player_species
                danger_opponent = snapshot.opponent_species
        elif in_danger:
            _flush_if_survived()

    _flush_if_survived()
    return findings


def _compute_risk_rating(
    *,
    faints: int,
    close_calls: int,
    findings: Sequence[StrategyFinding],
    rules: StrategyRules,
) -> RiskRating:
    cutoffs = rules.risk_rating
    high_risk_count = sum(1 for f in findings if f.severity == FindingSeverity.HIGH_RISK)
    warning_count = sum(1 for f in findings if f.severity == FindingSeverity.WARNING)
    if (
        faints >= cutoffs["high_min_faints"]
        or close_calls >= cutoffs["high_min_close_calls"]
        or high_risk_count >= cutoffs["high_min_high_risk_findings"]
    ):
        return "high"
    if (
        close_calls >= cutoffs["medium_min_close_calls"]
        or high_risk_count >= cutoffs["medium_min_high_risk_findings"]
        or warning_count >= cutoffs["medium_min_warnings"]
    ):
        return "medium"
    return "low"


def _select_mvp(box_scores: Sequence[PokemonBoxScore], rules: StrategyRules) -> str | None:
    if not box_scores:
        return None
    weights = rules.mvp_weights
    ranked = sorted(
        box_scores,
        key=lambda score: (
            score.super_effective_moves * weights["super_effective"]
            + score.moves_used * weights["move_used"]
            - score.resisted_or_immune_moves * weights["resisted_penalty"]
            - score.faints * weights["faint_penalty"],
            -score.close_calls,
            score.species,
        ),
        reverse=True,
    )
    return ranked[0].species


def analyze_battle_strategy(
    transcript: BattleTranscript,
    *,
    optional_reference_team: Sequence[ReferencePokemon] = (),
    kb: Gen3KnowledgeBase | None = None,
    rules: StrategyRules | None = None,
) -> StrategyReport:
    """Evaluate matchups, move choices, close calls, and RNG deterministically."""
    knowledge = kb or load_gen3_knowledge_base()
    active_rules = rules or load_strategy_rules()
    candidates, party_sources_used = _build_candidate_party(
        transcript,
        optional_reference_team,
        knowledge,
    )

    rng_audit = RngAudit()
    box_scores_by_species: dict[str, PokemonBoxScore] = {}
    battle_summaries: list[BattleStrategySummary] = []

    def _get_box(species: str) -> PokemonBoxScore:
        if species not in box_scores_by_species:
            box_scores_by_species[species] = PokemonBoxScore(species=species)
        return box_scores_by_species[species]

    for battle in transcript.battles:
        findings: list[StrategyFinding] = []
        fainted_player_species: set[str] = set()
        flagged_matchup_pairs: set[tuple[str, str]] = set()
        player_attacks = 0
        super_effective_attacks = 0
        resisted_or_immune_attacks = 0
        heals_used_by_player = 0
        faints_suffered = 0

        for snapshot in battle.hp_timeline:
            if snapshot.player_species and snapshot.player_hp_percent is not None:
                box = _get_box(snapshot.player_species)
                if box.lowest_hp_percent is None or snapshot.player_hp_percent < box.lowest_hp_percent:
                    box.lowest_hp_percent = snapshot.player_hp_percent

        for event in battle.events:
            rng_field = _RNG_FIELD_BY_EVENT.get((event.event_type, event.actor_side))
            if rng_field is not None:
                setattr(rng_audit, rng_field, getattr(rng_audit, rng_field) + 1)
                continue

            if event.event_type == BattleEventType.HEAL_ITEM and event.actor_side == ActorSide.PLAYER:
                heals_used_by_player += 1
                continue

            if event.event_type == BattleEventType.FAINTED and event.actor_side == ActorSide.PLAYER:
                faints_suffered += 1
                if event.actor_species:
                    fainted_player_species.add(event.actor_species.lower())
                    _get_box(event.actor_species).faints += 1
                findings.append(
                    StrategyFinding(
                        battle_index=battle.battle_index,
                        timestamp_seconds=event.timestamp_seconds,
                        severity=FindingSeverity.HIGH_RISK,
                        category=FindingCategory.FAINT_SUFFERED,
                        title=f"{event.actor_species or 'Player Pokémon'} fainted",
                        detail=f"Observed faint event: '{event.raw_ocr_text}'.",
                        player_species=event.actor_species,
                        evidence_frame_path=event.evidence_frame_path,
                    )
                )
                continue

            if event.event_type != BattleEventType.MOVE_USED or event.actor_side != ActorSide.PLAYER:
                continue

            player_attacks += 1
            if event.actor_species:
                _get_box(event.actor_species).moves_used += 1

            # 1. Check move type effectiveness against the active opponent.
            move_data = knowledge.get_move(event.move_name) if event.move_name else None
            opponent_data = knowledge.get_pokemon(event.target_species) if event.target_species else None
            if (
                move_data is not None
                and not move_data.is_status
                and not move_data.dynamic_type
                and opponent_data is not None
            ):
                multiplier = knowledge.type_multiplier(move_data.move_type, opponent_data.types)
                if multiplier >= 2.0:
                    super_effective_attacks += 1
                    if event.actor_species:
                        _get_box(event.actor_species).super_effective_moves += 1
                elif multiplier <= 0.5:
                    resisted_or_immune_attacks += 1
                    if event.actor_species:
                        _get_box(event.actor_species).resisted_or_immune_moves += 1
                    switch_rec = (
                        _find_better_switch(
                            active_player=event.actor_species,
                            opponent=opponent_data.name,
                            candidates=candidates,
                            fainted_species=fainted_player_species,
                            kb=knowledge,
                            rules=active_rules,
                        )
                        if event.actor_species
                        else None
                    )
                    label = "had no effect (0x)" if multiplier == 0.0 else f"was resisted ({multiplier:g}x)"
                    findings.append(
                        StrategyFinding(
                            battle_index=battle.battle_index,
                            timestamp_seconds=event.timestamp_seconds,
                            severity=FindingSeverity.HIGH_RISK if multiplier == 0.0 else FindingSeverity.WARNING,
                            category=FindingCategory.SUBOPTIMAL_MOVE,
                            title=f"Suboptimal move: {move_data.name} {label}",
                            detail=(
                                f"{event.actor_species or 'Player'} used {move_data.name} ({move_data.move_type}) "
                                f"into {opponent_data.name} ({'/'.join(opponent_data.types)})."
                            ),
                            player_species=event.actor_species,
                            opponent_species=opponent_data.name,
                            move_name=move_data.name,
                            switch_recommendation=switch_rec,
                            evidence_frame_path=event.evidence_frame_path,
                        )
                    )

            # 2. Check Gen 3 Physical vs. Special stat mismatch.
            split_finding = _check_gen3_physical_special_mismatch(
                battle_index=battle.battle_index,
                event=event,
                kb=knowledge,
                rules=active_rules,
            )
            if split_finding is not None:
                findings.append(split_finding)

            # 3. Check dangerous matchup and whether a safer healthy switch was available.
            if event.actor_species and event.target_species:
                matchup_eval = knowledge.evaluate_matchup(event.actor_species, event.target_species)
                pair_key = (event.actor_species.lower(), event.target_species.lower())
                if (
                    matchup_eval is not None
                    and pair_key not in flagged_matchup_pairs
                    and (
                        matchup_eval.worst_incoming_stab_multiplier >= active_rules.risky_incoming_stab_multiplier
                        or matchup_eval.score <= active_rules.risky_matchup_score_threshold
                    )
                ):
                    flagged_matchup_pairs.add(pair_key)
                    switch_rec = _find_better_switch(
                        active_player=event.actor_species,
                        opponent=event.target_species,
                        candidates=candidates,
                        fainted_species=fainted_player_species,
                        kb=knowledge,
                        rules=active_rules,
                    )
                    out_mult = matchup_eval.best_offensive_stab_multiplier
                    in_mult = matchup_eval.worst_incoming_stab_multiplier
                    if in_mult >= active_rules.risky_incoming_stab_multiplier:
                        detail = (
                            f"{event.actor_species} faces {in_mult:g}x incoming STAB risk "
                            f"from {event.target_species} (while hitting {out_mult:g}x STAB back)."
                        )
                    else:
                        offense_note = (
                            "blocked (0x)" if out_mult == 0.0 else f"resisted ({out_mult:g}x)"
                        )
                        detail = (
                            f"{event.actor_species}'s STAB is {offense_note} against "
                            f"{event.target_species}, while taking {in_mult:g}x STAB back."
                        )
                    findings.append(
                        StrategyFinding(
                            battle_index=battle.battle_index,
                            timestamp_seconds=event.timestamp_seconds,
                            severity=FindingSeverity.HIGH_RISK
                            if matchup_eval.worst_incoming_stab_multiplier >= active_rules.risky_incoming_stab_multiplier
                            else FindingSeverity.WARNING,
                            category=FindingCategory.SUBOPTIMAL_MATCHUP,
                            title=f"Risky matchup: {event.actor_species} vs. {event.target_species}",
                            detail=detail,
                            player_species=event.actor_species,
                            opponent_species=event.target_species,
                            switch_recommendation=switch_rec,
                            evidence_frame_path=event.evidence_frame_path,
                        )
                    )

                # 4. Check low-HP stay-in against a faster opponent.
                if (
                    matchup_eval is not None
                    and matchup_eval.speed_advantage == "slower"
                    and event.player_hp_percent is not None
                    and 0.0 < event.player_hp_percent <= active_rules.low_hp_stay_in_threshold
                ):
                    findings.append(
                        StrategyFinding(
                            battle_index=battle.battle_index,
                            timestamp_seconds=event.timestamp_seconds,
                            severity=FindingSeverity.HIGH_RISK,
                            category=FindingCategory.RISKY_LOW_HP_STAY_IN,
                            title=f"Risky low-HP stay-in ({event.actor_species} at {event.player_hp_percent:.1f}% HP)",
                            detail=(
                                f"{event.actor_species} stayed in at {event.player_hp_percent:.1f}% HP "
                                f"against faster {event.target_species} without healing or switching."
                            ),
                            player_species=event.actor_species,
                            opponent_species=event.target_species,
                            move_name=event.move_name,
                            evidence_frame_path=event.evidence_frame_path,
                        )
                    )

        close_call_findings = _detect_close_calls(battle, active_rules)
        for close_call in close_call_findings:
            if close_call.player_species:
                _get_box(close_call.player_species).close_calls += 1
        findings.extend(close_call_findings)
        findings.sort(key=lambda item: item.timestamp_seconds)

        battle_risk = _compute_risk_rating(
            faints=faints_suffered,
            close_calls=len(close_call_findings),
            findings=findings,
            rules=active_rules,
        )
        battle_summaries.append(
            BattleStrategySummary(
                battle_index=battle.battle_index,
                start_seconds=battle.start_seconds,
                end_seconds=battle.end_seconds,
                risk_rating=battle_risk,
                player_attacks=player_attacks,
                super_effective_attacks=super_effective_attacks,
                resisted_or_immune_attacks=resisted_or_immune_attacks,
                heals_used_by_player=heals_used_by_player,
                faints_suffered=faints_suffered,
                close_calls=len(close_call_findings),
                findings=findings,
            )
        )

    all_findings = [finding for summary in battle_summaries for finding in summary.findings]
    overall_risk = _compute_risk_rating(
        faints=sum(b.faints_suffered for b in battle_summaries),
        close_calls=sum(b.close_calls for b in battle_summaries),
        findings=all_findings,
        rules=active_rules,
    )
    box_scores = sorted(box_scores_by_species.values(), key=lambda item: item.species)

    return StrategyReport(
        job_id=transcript.job_id,
        transcript_hash=transcript.transcript_hash,
        overall_risk_rating=overall_risk,
        party_sources_used=party_sources_used,
        battles=battle_summaries,
        rng_audit=rng_audit,
        party_box_score=box_scores,
        mvp_species=_select_mvp(box_scores, active_rules),
        scene_summary_seconds=transcript.scene_summary_seconds,
    )
