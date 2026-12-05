from __future__ import annotations

from backend.recognizer_worker.strategy import (
    FindingCategory,
    analyze_battle_strategy,
)
from backend.recognizer_worker.transcript import (
    ActorSide,
    BattleEvent,
    BattleEventType,
    BattleRecord,
    BattleTranscript,
    HpSnapshot,
    ObservedPartyMember,
)
from backend.recognizer_worker.visual_extractors import HpBarColor
from backend.shared.models import ReferencePokemon


def _make_event(
    *,
    ts: float,
    event_type: BattleEventType,
    side: ActorSide = ActorSide.PLAYER,
    actor: str | None = None,
    target: str | None = None,
    move: str | None = None,
    item: str | None = None,
    player_hp: float | None = 80.0,
    raw: str = "sample",
) -> BattleEvent:
    return BattleEvent(
        timestamp_seconds=ts,
        event_type=event_type,
        actor_side=side,
        actor_species=actor,
        target_species=target,
        move_name=move,
        item_name=item,
        player_hp_percent=player_hp,
        raw_ocr_text=raw,
        ocr_confidence=0.95,
    )


def test_strategy_engine_flags_bad_matchup_recommends_observed_switch_and_counts_close_calls() -> None:
    transcript = BattleTranscript(
        job_id="job-flannery",
        ocr_engine="rapidocr",
        observed_party=[
            ObservedPartyMember(species="Marshtomp", level=28, first_seen_seconds=5.0, observed_from="battle"),
            ObservedPartyMember(species="Breloom", level=26, first_seen_seconds=20.0, observed_from="battle"),
        ],
        battles=[
            BattleRecord(
                battle_index=1,
                start_seconds=5.0,
                end_seconds=90.0,
                player_pokemon_seen=["Marshtomp", "Breloom"],
                opponent_pokemon_seen=["Numel", "Torkoal"],
                events=[
                    _make_event(ts=10.0, event_type=BattleEventType.MOVE_USED, actor="Marshtomp", target="Numel", move="Mud Shot"),
                    # Staying in with Breloom (Grass/Fighting) vs Torkoal (Fire) while Marshtomp is healthy!
                    _make_event(ts=30.0, event_type=BattleEventType.MOVE_USED, actor="Breloom", target="Torkoal", move="Mach Punch"),
                    _make_event(ts=35.0, event_type=BattleEventType.CRITICAL_HIT, side=ActorSide.OPPONENT, actor="Torkoal", target="Breloom"),
                    _make_event(ts=38.0, event_type=BattleEventType.FAINTED, side=ActorSide.PLAYER, actor="Breloom", raw="BRELOOM fainted!"),
                    _make_event(ts=55.0, event_type=BattleEventType.HEAL_ITEM, side=ActorSide.PLAYER, actor="Marshtomp", item="Hyper Potion"),
                ],
                hp_timeline=[
                    HpSnapshot(timestamp_seconds=50.0, player_species="Marshtomp", player_hp_percent=14.0, player_hp_color=HpBarColor.RED, opponent_species="Torkoal"),
                    HpSnapshot(timestamp_seconds=51.0, player_species="Marshtomp", player_hp_percent=9.0, player_hp_color=HpBarColor.RED, opponent_species="Torkoal"),
                    HpSnapshot(timestamp_seconds=56.0, player_species="Marshtomp", player_hp_percent=100.0, player_hp_color=HpBarColor.GREEN, opponent_species="Torkoal"),
                ],
            )
        ],
        scene_summary_seconds={"battle": 85.0, "party_menu": 0.0, "overworld": 5.0},
        transcript_hash="hash-flannery",
    )

    report = analyze_battle_strategy(transcript)

    assert report.overall_risk_rating == "high"
    assert report.party_sources_used["observed_from_video"] == ["Marshtomp", "Breloom"]
    assert report.party_sources_used["optional_reference_team"] == []
    assert report.rng_audit.opponent_critical_hits == 1
    assert report.mvp_species == "Marshtomp"

    battle_summary = report.battles[0]
    assert battle_summary.faints_suffered == 1
    assert battle_summary.heals_used_by_player == 1
    assert battle_summary.close_calls == 1

    matchup_findings = [
        f for f in battle_summary.findings if f.category == FindingCategory.SUBOPTIMAL_MATCHUP
    ]
    assert len(matchup_findings) == 1
    assert matchup_findings[0].switch_recommendation is not None
    assert matchup_findings[0].switch_recommendation.recommended_species == "Marshtomp"
    assert matchup_findings[0].switch_recommendation.source == "observed_from_video"

    close_calls = [f for f in battle_summary.findings if f.category == FindingCategory.CLOSE_CALL]
    assert len(close_calls) == 1
    assert close_calls[0].timestamp_seconds == 51.0  # lowest HP moment inside the red-HP stretch


def test_strategy_engine_catches_gen3_physical_special_mismatch_and_resisted_moves() -> None:
    transcript = BattleTranscript(
        job_id="job-split",
        ocr_engine="rapidocr",
        observed_party=[
            ObservedPartyMember(species="Gyarados", level=35, first_seen_seconds=1.0, observed_from="battle"),
            ObservedPartyMember(species="Gardevoir", level=35, first_seen_seconds=10.0, observed_from="battle"),
        ],
        battles=[
            BattleRecord(
                battle_index=1,
                start_seconds=1.0,
                end_seconds=30.0,
                events=[
                    # Gyarados (125 Atk / 60 SpA) using Water Pulse (Special in Gen 3) into Ludicolo (0.25x!)
                    _make_event(ts=5.0, event_type=BattleEventType.MOVE_USED, actor="Gyarados", target="Ludicolo", move="Water Pulse"),
                    # Gardevoir (65 Atk / 125 SpA) using Shadow Ball (Physical in Gen 3!)
                    _make_event(ts=15.0, event_type=BattleEventType.MOVE_USED, actor="Gardevoir", target="Banette", move="Shadow Ball"),
                ],
                hp_timeline=[],
            )
        ],
        transcript_hash="hash-split",
    )

    report = analyze_battle_strategy(transcript)
    findings = report.battles[0].findings
    categories = [f.category for f in findings]

    assert categories.count(FindingCategory.GEN3_PHYSICAL_SPECIAL_MISMATCH) == 2
    assert FindingCategory.SUBOPTIMAL_MOVE in categories


def test_strategy_engine_never_recommends_fainted_pokemon_and_tags_optional_reference_team() -> None:
    transcript = BattleTranscript(
        job_id="job-ref",
        ocr_engine="rapidocr",
        observed_party=[
            ObservedPartyMember(species="Marshtomp", level=28, first_seen_seconds=1.0, observed_from="battle"),
            ObservedPartyMember(species="Breloom", level=26, first_seen_seconds=15.0, observed_from="battle"),
        ],
        battles=[
            BattleRecord(
                battle_index=1,
                start_seconds=1.0,
                end_seconds=40.0,
                events=[
                    # Marshtomp faints before Breloom faces Torkoal, so Marshtomp cannot be recommended!
                    _make_event(ts=10.0, event_type=BattleEventType.FAINTED, side=ActorSide.PLAYER, actor="Marshtomp"),
                    # Breloom (Spe 70) staying in at 15% HP against faster Swellow (Spe 125)
                    _make_event(
                        ts=25.0,
                        event_type=BattleEventType.MOVE_USED,
                        actor="Breloom",
                        target="Torkoal",
                        move="Mach Punch",
                        player_hp=15.0,
                    ),
                ],
                hp_timeline=[],
            )
        ],
        transcript_hash="hash-ref",
    )

    report = analyze_battle_strategy(
        transcript,
        optional_reference_team=[ReferencePokemon(species="Pelipper", level=27)],
    )

    assert report.party_sources_used["optional_reference_team"] == ["Pelipper"]
    matchup_finding = next(
        f for f in report.battles[0].findings if f.category == FindingCategory.SUBOPTIMAL_MATCHUP
    )
    assert matchup_finding.switch_recommendation is not None
    # Pelipper (optional reference) is recommended instead of fainted Marshtomp!
    assert matchup_finding.switch_recommendation.recommended_species == "Pelipper"
    assert matchup_finding.switch_recommendation.source == "optional_reference_team"


def test_strategy_engine_flags_risky_low_hp_stay_in_against_faster_opponent() -> None:
    transcript = BattleTranscript(
        job_id="job-speed",
        ocr_engine="rapidocr",
        observed_party=[
            ObservedPartyMember(species="Marshtomp", level=28, first_seen_seconds=1.0, observed_from="battle"),
        ],
        battles=[
            BattleRecord(
                battle_index=1,
                start_seconds=1.0,
                end_seconds=20.0,
                events=[
                    _make_event(
                        ts=12.0,
                        event_type=BattleEventType.MOVE_USED,
                        actor="Marshtomp",
                        target="Swellow",
                        move="Water Gun",
                        player_hp=18.0,
                    )
                ],
                hp_timeline=[],
            )
        ],
        transcript_hash="hash-speed",
    )

    report = analyze_battle_strategy(transcript)
    categories = [f.category for f in report.battles[0].findings]
    assert FindingCategory.RISKY_LOW_HP_STAY_IN in categories


def test_strategy_engine_explains_blocked_stab_without_duplication_and_skips_dynamic_type_moves() -> None:
    transcript = BattleTranscript(
        job_id="job-winona",
        ocr_engine="tesseract",
        observed_party=[
            ObservedPartyMember(species="Trapinch", level=30, first_seen_seconds=5.0, observed_from="battle"),
            ObservedPartyMember(species="Sharpedo", level=32, first_seen_seconds=20.0, observed_from="battle"),
            ObservedPartyMember(species="Castform", level=32, first_seen_seconds=40.0, observed_from="battle"),
        ],
        battles=[
            BattleRecord(
                battle_index=1,
                start_seconds=1.0,
                end_seconds=60.0,
                events=[
                    # Ground-type Trapinch cannot hit Flying-type Swablu with Ground STAB (0x outgoing / 1x incoming).
                    _make_event(
                        ts=10.0,
                        event_type=BattleEventType.MOVE_USED,
                        actor="Trapinch",
                        target="Swablu",
                        move="Bite",
                    ),
                    # Castform using Weather Ball (dynamic type under weather) into Altaria must NOT be flagged as resisted.
                    _make_event(
                        ts=45.0,
                        event_type=BattleEventType.MOVE_USED,
                        actor="Castform",
                        target="Altaria",
                        move="Weather Ball",
                    ),
                ],
                hp_timeline=[],
            )
        ],
        transcript_hash="hash-winona",
    )

    report = analyze_battle_strategy(transcript)
    findings = report.battles[0].findings

    matchup = next(f for f in findings if f.category == FindingCategory.SUBOPTIMAL_MATCHUP)
    assert "0x" in matchup.detail
    assert "Safer switch:" not in matchup.detail
    assert matchup.switch_recommendation is not None
    assert "0x outgoing / 1x incoming" in matchup.switch_recommendation.reason

    suboptimal_moves = [f for f in findings if f.category == FindingCategory.SUBOPTIMAL_MOVE]
    assert suboptimal_moves == []
