from __future__ import annotations

import json
import math
from collections.abc import Sequence
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

DEFAULT_GEN3_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "gen3"


class MoveCategory(StrEnum):
    PHYSICAL = "physical"
    SPECIAL = "special"
    STATUS = "status"


class PokemonBaseStats(BaseModel):
    hp: int
    attack: int
    defense: int
    sp_attack: int
    sp_defense: int
    speed: int


class PokemonSpecies(BaseModel):
    name: str
    types: tuple[str, ...]
    base_stats: PokemonBaseStats


class MoveData(BaseModel):
    name: str
    move_type: str
    power: int | None = None
    accuracy: int | None = None
    is_status: bool = False
    dynamic_type: bool = False


class MatchupEvaluation(BaseModel):
    player_species: str
    opponent_species: str
    best_offensive_stab_multiplier: float
    worst_incoming_stab_multiplier: float
    speed_advantage: Literal["faster", "slower", "tie"]
    score: float


def _effectiveness_weight(multiplier: float) -> float:
    """Convert a type multiplier into a symmetric log-scale score (2x=+1, 4x=+2, 0.5x=-1)."""
    if multiplier <= 0.0:
        return -3.0
    return math.log2(multiplier)


class Gen3KnowledgeBase:
    """Read-only Gen 3 Pokédex, Type Chart, and Move DB loaded from `data/gen3/`."""

    def __init__(
        self,
        *,
        physical_types: frozenset[str],
        special_types: frozenset[str],
        multipliers: dict[str, dict[str, float]],
        pokedex: dict[str, PokemonSpecies],
        moves: dict[str, MoveData],
    ) -> None:
        self._physical_types = physical_types
        self._special_types = special_types
        self._multipliers = multipliers
        self._pokedex_by_lower = {name.lower(): entry for name, entry in pokedex.items()}
        self._moves_by_lower = {name.lower(): entry for name, entry in moves.items()}
        self._species_names = tuple(pokedex.keys())
        self._move_names = tuple(moves.keys())

    @property
    def species_names(self) -> tuple[str, ...]:
        return self._species_names

    @property
    def move_names(self) -> tuple[str, ...]:
        return self._move_names

    def get_pokemon(self, species_name: str) -> PokemonSpecies | None:
        return self._pokedex_by_lower.get(species_name.strip().lower())

    def get_move(self, move_name: str) -> MoveData | None:
        return self._moves_by_lower.get(move_name.strip().lower())

    def type_multiplier(self, attack_type: str, defender_types: Sequence[str]) -> float:
        """Compute total Gen 3 type effectiveness against single- or dual-type defenders."""
        attack_row = self._multipliers.get(attack_type, {})
        total = 1.0
        for defender_type in defender_types:
            total *= attack_row.get(defender_type, 1.0)
        return round(total, 4)

    def move_category(self, move: MoveData | str) -> MoveCategory | None:
        """Determine Physical, Special, or Status using Gen 3's type-based split."""
        move_data = self.get_move(move) if isinstance(move, str) else move
        if move_data is None:
            return None
        if move_data.is_status:
            return MoveCategory.STATUS
        if move_data.move_type in self._physical_types:
            return MoveCategory.PHYSICAL
        if move_data.move_type in self._special_types:
            return MoveCategory.SPECIAL
        return None

    def has_stab(self, species: PokemonSpecies, move: MoveData) -> bool:
        return not move.is_status and move.move_type in species.types

    def evaluate_matchup(
        self,
        player_species_name: str,
        opponent_species_name: str,
    ) -> MatchupEvaluation | None:
        """Score a head-to-head Gen 3 matchup from STAB typing and base speed."""
        player = self.get_pokemon(player_species_name)
        opponent = self.get_pokemon(opponent_species_name)
        if player is None or opponent is None:
            return None

        best_offensive = max(
            self.type_multiplier(atk_type, opponent.types) for atk_type in player.types
        )
        worst_incoming = max(
            self.type_multiplier(atk_type, player.types) for atk_type in opponent.types
        )

        if player.base_stats.speed > opponent.base_stats.speed:
            speed_advantage: Literal["faster", "slower", "tie"] = "faster"
            speed_bonus = 0.35
        elif player.base_stats.speed < opponent.base_stats.speed:
            speed_advantage = "slower"
            speed_bonus = -0.35
        else:
            speed_advantage = "tie"
            speed_bonus = 0.0

        # Defensive weakness is weighted slightly heavier than offense to reflect Nuzlocke/safe play.
        composite_score = round(
            _effectiveness_weight(best_offensive)
            - 1.25 * _effectiveness_weight(worst_incoming)
            + speed_bonus,
            2,
        )

        return MatchupEvaluation(
            player_species=player.name,
            opponent_species=opponent.name,
            best_offensive_stab_multiplier=best_offensive,
            worst_incoming_stab_multiplier=worst_incoming,
            speed_advantage=speed_advantage,
            score=composite_score,
        )


@lru_cache(maxsize=4)
def load_gen3_knowledge_base(data_dir: Path = DEFAULT_GEN3_DATA_DIR) -> Gen3KnowledgeBase:
    type_chart_raw = json.loads((data_dir / "type_chart.json").read_text(encoding="utf-8"))
    pokedex_raw = json.loads((data_dir / "pokedex.json").read_text(encoding="utf-8"))
    moves_raw = json.loads((data_dir / "moves.json").read_text(encoding="utf-8"))

    pokedex: dict[str, PokemonSpecies] = {}
    for name, entry in pokedex_raw.items():
        hp, atk, defense, spa, spd, spe = entry["stats"]
        pokedex[name] = PokemonSpecies(
            name=name,
            types=tuple(entry["types"]),
            base_stats=PokemonBaseStats(
                hp=hp,
                attack=atk,
                defense=defense,
                sp_attack=spa,
                sp_defense=spd,
                speed=spe,
            ),
        )

    moves: dict[str, MoveData] = {
        name: MoveData(
            name=name,
            move_type=entry["type"],
            power=entry["power"],
            accuracy=entry["accuracy"],
            is_status=bool(entry["is_status"]),
            dynamic_type=bool(entry.get("dynamic_type", False)),
        )
        for name, entry in moves_raw.items()
    }

    return Gen3KnowledgeBase(
        physical_types=frozenset(type_chart_raw["physical_types"]),
        special_types=frozenset(type_chart_raw["special_types"]),
        multipliers=type_chart_raw["multipliers"],
        pokedex=pokedex,
        moves=moves,
    )
