from __future__ import annotations

import pytest

from backend.recognizer_worker.gen3_data import MoveCategory, load_gen3_knowledge_base


def test_knowledge_base_loads_complete_gen3_dex_and_moves() -> None:
    kb = load_gen3_knowledge_base()

    # Complete Generation 3 National Dex (Bulbasaur #1..Deoxys #386) and all 354 Gen 3 moves.
    assert len(kb.species_names) == 386
    assert len(kb.move_names) == 354

    marshtomp = kb.get_pokemon("marshtomp")
    assert marshtomp is not None
    assert marshtomp.types == ("Water", "Ground")
    assert marshtomp.base_stats.attack == 85

    # Verify authentic Gen 3 historical types, stats, and move values (no Gen 4-9 leakage).
    assert kb.get_pokemon("Clefairy").types == ("Normal",)  # type: ignore[union-attr]
    assert kb.get_pokemon("Alakazam").base_stats.sp_defense == 85  # type: ignore[union-attr]
    assert kb.get_pokemon("Deoxys") is not None
    assert kb.get_move("Flamethrower").power == 95  # type: ignore[union-attr]
    assert kb.get_move("Charm").move_type == "Normal"  # type: ignore[union-attr]
    assert kb.get_move("Curse").move_type == "Unknown"  # type: ignore[union-attr]

    weather_ball = kb.get_move("Weather Ball")
    assert weather_ball is not None
    assert weather_ball.dynamic_type is True
    assert kb.get_move("Psycho Boost") is not None


def test_gen3_type_chart_respects_authentic_gen3_rules() -> None:
    kb = load_gen3_knowledge_base()

    # Water vs Fire/Ground (Camerupt/Numel) is 4x super effective.
    assert kb.type_multiplier("Water", ("Fire", "Ground")) == pytest.approx(4.0)
    # Electric vs Water/Ground (Marshtomp/Swampert) is 0x immune.
    assert kb.type_multiplier("Electric", ("Water", "Ground")) == pytest.approx(0.0)
    # In Gen 3, Steel still resisted both Ghost and Dark (changed only in Gen 6).
    assert kb.type_multiplier("Ghost", ("Steel", "Psychic")) == pytest.approx(1.0)  # 0.5 * 2.0
    assert kb.type_multiplier("Dark", ("Steel",)) == pytest.approx(0.5)
    # Gardevoir is pure Psychic in Gen 3 (no Fairy type).
    gardevoir = kb.get_pokemon("Gardevoir")
    assert gardevoir is not None
    assert gardevoir.types == ("Psychic",)


def test_gen3_physical_special_split_is_determined_by_move_type() -> None:
    kb = load_gen3_knowledge_base()

    # Classic Gen 3 traps: Shadow Ball is Physical (Ghost); Bite/Water Pulse/Crunch are Special!
    assert kb.move_category("Shadow Ball") == MoveCategory.PHYSICAL
    assert kb.move_category("Earthquake") == MoveCategory.PHYSICAL
    assert kb.move_category("Water Pulse") == MoveCategory.SPECIAL
    assert kb.move_category("Bite") == MoveCategory.SPECIAL
    assert kb.move_category("Leaf Blade") == MoveCategory.SPECIAL
    assert kb.move_category("Calm Mind") == MoveCategory.STATUS


def test_matchup_evaluation_ranks_marshtomp_far_above_breloom_against_torkoal() -> None:
    kb = load_gen3_knowledge_base()

    breloom_vs_torkoal = kb.evaluate_matchup("Breloom", "Torkoal")
    marshtomp_vs_torkoal = kb.evaluate_matchup("Marshtomp", "Torkoal")

    assert breloom_vs_torkoal is not None
    assert marshtomp_vs_torkoal is not None
    assert breloom_vs_torkoal.worst_incoming_stab_multiplier == pytest.approx(2.0)
    assert marshtomp_vs_torkoal.best_offensive_stab_multiplier == pytest.approx(2.0)
    assert marshtomp_vs_torkoal.worst_incoming_stab_multiplier == pytest.approx(0.5)
    assert marshtomp_vs_torkoal.score > breloom_vs_torkoal.score + 2.0
