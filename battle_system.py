"""Pure-Python rules for the turn-based five-slot battle demo."""

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum, IntEnum
import random
from typing import Protocol


DEFAULT_MAX_HP = 300
MAX_SKILL_SLOTS = 5
PLANNING_DURATION_SECONDS = 30
SKILL_POOL_WEIGHTS = (60, 25, 15)
SKILL_DAMAGE = {
    1: 1,
    2: 2,
    3: 10,
}


class Skill(IntEnum):
    SKILL1 = 1
    SKILL2 = 2
    SKILL3 = 3


class DefenseAction(str, Enum):
    EVADE = "Evade"
    GUARD = "Guard"


BattleAction = Skill | DefenseAction
EVADE_SUCCESS_PROBABILITY = {
    Skill.SKILL1: 1.0,
    Skill.SKILL2: 0.4,
    Skill.SKILL3: 0.1,
}
GUARD_SHIELD_VALUE = 2
HIGHER_SKILL_WIN_PROBABILITY = {
    (2, 1): 0.70,
    (3, 2): 0.70,
    (3, 1): 0.85,
}


class BattlePhase(str, Enum):
    PLANNING = "planning"
    RESOLUTION = "resolution"
    BATTLE_END = "battle_end"


class RandomSource(Protocol):
    def choices(
        self,
        population: tuple[Skill, ...],
        weights: tuple[int, ...],
        *,
        k: int,
    ) -> list[Skill]: ...

    def random(self) -> float: ...


@dataclass
class BattlePlayer:
    hp: int
    candidate_skills: list[Skill] = field(default_factory=list)
    selected_actions: list[BattleAction] = field(default_factory=list)

    @property
    def selected_skills(self) -> list[Skill]:
        return [
            action for action in self.selected_actions if isinstance(action, Skill)
        ]

    @property
    def candidate_counts(self) -> Counter[Skill]:
        return Counter(self.candidate_skills)

    @property
    def slots(self) -> tuple[BattleAction | None, ...]:
        return tuple(self.selected_actions) + (None,) * (
            MAX_SKILL_SLOTS - len(self.selected_actions)
        )


@dataclass(frozen=True)
class SlotResult:
    slot_number: int
    p1_action: BattleAction | None
    p2_action: BattleAction | None
    winner_id: int | None
    damage: int
    damaged_player_id: int | None
    attack_player_id: int | None
    defender_player_id: int | None
    evaded: bool
    evade_probability: float | None
    shield_absorbed: int
    p1_hp: int
    p2_hp: int
    battle_winner_id: int | None
    is_clash: bool
    p1_win_probability: float | None = None
    roll: float | None = None

    @property
    def p1_skill(self) -> Skill | None:
        return self.p1_action if isinstance(self.p1_action, Skill) else None

    @property
    def p2_skill(self) -> Skill | None:
        return self.p2_action if isinstance(self.p2_action, Skill) else None


def p1_clash_win_probability(
    p1_skill: Skill,
    p2_skill: Skill,
) -> float:
    if p1_skill == p2_skill:
        return 0.5
    if p1_skill > p2_skill:
        return HIGHER_SKILL_WIN_PROBABILITY[(int(p1_skill), int(p2_skill))]
    return 1.0 - HIGHER_SKILL_WIN_PROBABILITY[(int(p2_skill), int(p1_skill))]


class BattleEngine:
    """Own candidate inventories, planning, sequential resolution, and HP."""

    def __init__(
        self,
        max_hp: int = DEFAULT_MAX_HP,
        rng: RandomSource | None = None,
    ) -> None:
        if max_hp <= 0:
            raise ValueError("Maximum HP must be greater than zero.")
        if sum(SKILL_POOL_WEIGHTS) != 100:
            raise ValueError("Skill pool weights must sum to 100.")
        self.max_hp = max_hp
        self.rng = rng if rng is not None else random.Random()
        self.reset()

    def reset(self) -> None:
        self.players = {
            1: BattlePlayer(self.max_hp),
            2: BattlePlayer(self.max_hp),
        }
        self.round_number = 1
        self.phase = BattlePhase.PLANNING
        self.current_slot_index = 0
        self.winner_id: int | None = None
        self.last_result: SlotResult | None = None
        self.results: list[SlotResult] = []
        self._generate_round_candidates()

    def player(self, player_id: int) -> BattlePlayer:
        if player_id not in self.players:
            raise ValueError("Player ID must be 1 or 2.")
        return self.players[player_id]

    def _generate_round_candidates(self) -> None:
        for player in self.players.values():
            # Each round rolls a five-item inventory; selected skills consume
            # inventory, while Evade and Guard occupy slots without doing so.
            player.candidate_skills = self.rng.choices(
                (Skill.SKILL1, Skill.SKILL2, Skill.SKILL3),
                weights=SKILL_POOL_WEIGHTS,
                k=MAX_SKILL_SLOTS,
            )
            player.selected_actions.clear()

    def select_skill(self, player_id: int, skill: Skill) -> bool:
        if self.phase is not BattlePhase.PLANNING:
            return False
        try:
            selected_skill = Skill(skill)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Unknown skill: {skill!r}") from error
        return self.select_action(player_id, selected_skill)

    def select_action(self, player_id: int, action: BattleAction) -> bool:
        if self.phase is not BattlePhase.PLANNING:
            return False
        player = self.player(player_id)
        if isinstance(action, DefenseAction):
            selected_action = action
        else:
            try:
                selected_action = Skill(action)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Unknown action: {action!r}") from error

        if len(player.selected_actions) >= MAX_SKILL_SLOTS:
            return False
        if isinstance(selected_action, Skill):
            if selected_action not in player.candidate_skills:
                return False
            player.candidate_skills.remove(selected_action)
        player.selected_actions.append(selected_action)
        if all(
            len(self.players[player_id].selected_actions) == MAX_SKILL_SLOTS
            for player_id in (1, 2)
        ):
            self.finish_planning()
        return True

    def finish_planning(self) -> bool:
        if self.phase is not BattlePhase.PLANNING:
            return False
        self.phase = BattlePhase.RESOLUTION
        self.current_slot_index = 0
        self.results.clear()
        self.last_result = None
        return True

    def resolve_next_slot(self) -> SlotResult:
        if self.phase is not BattlePhase.RESOLUTION:
            raise RuntimeError("Slots can only be resolved during the resolution phase.")
        if self.current_slot_index >= MAX_SKILL_SLOTS:
            raise RuntimeError("All five slots have already been resolved.")

        slot_number = self.current_slot_index + 1
        p1_action = self.players[1].slots[self.current_slot_index]
        p2_action = self.players[2].slots[self.current_slot_index]
        p1_skill = p1_action if isinstance(p1_action, Skill) else None
        p2_skill = p2_action if isinstance(p2_action, Skill) else None
        winner_id: int | None = None
        damage = 0
        damaged_player_id: int | None = None
        attack_player_id: int | None = None
        defender_player_id: int | None = None
        evaded = False
        evade_probability: float | None = None
        shield_absorbed = 0
        is_clash = p1_skill is not None and p2_skill is not None
        p1_probability: float | None = None
        roll: float | None = None

        if p1_skill is not None and p2_skill is not None:
            # Only attack-vs-attack slots clash; an empty or defense slot instead
            # lets the attacker resolve damage against that action.
            p1_probability = p1_clash_win_probability(p1_skill, p2_skill)
            roll = self.rng.random()
            winner_id = 1 if roll < p1_probability else 2
            winning_skill = p1_skill if winner_id == 1 else p2_skill
            if winning_skill is None:
                raise RuntimeError("A winning player must have a selected skill.")
            attack_player_id = winner_id
            defender_player_id = 2 if winner_id == 1 else 1
            damage = SKILL_DAMAGE[int(winning_skill)]
        elif p1_skill is not None or p2_skill is not None:
            attack_player_id = 1 if p1_skill is not None else 2
            defender_player_id = 2 if attack_player_id == 1 else 1
            attacking_skill = p1_skill if attack_player_id == 1 else p2_skill
            defender_action = p2_action if attack_player_id == 1 else p1_action
            if attacking_skill is None:
                raise RuntimeError("An attacker must have a skill for this slot.")
            damage = SKILL_DAMAGE[int(attacking_skill)]
            if defender_action is DefenseAction.EVADE:
                # Evade is a per-slot roll against the incoming skill's fixed
                # success probability; a failed evade takes the full hit.
                evade_probability = EVADE_SUCCESS_PROBABILITY[attacking_skill]
                if evade_probability >= 1.0:
                    evaded = True
                else:
                    roll = self.rng.random()
                    evaded = roll < evade_probability
                if evaded:
                    damage = 0
            elif defender_action is DefenseAction.GUARD:
                # The shield is intentionally scoped to this slot and does not
                # carry unused points into later slots.
                shield_absorbed = min(GUARD_SHIELD_VALUE, damage)
                damage -= shield_absorbed

            winner_id = (
                defender_player_id if damage == 0 else attack_player_id
            )

        if defender_player_id is not None and damage > 0:
            damaged_player_id = defender_player_id
            damaged_player = self.players[damaged_player_id]
            damaged_player.hp = max(0, damaged_player.hp - damage)
            if damaged_player.hp == 0:
                self.winner_id = attack_player_id
                self.phase = BattlePhase.BATTLE_END

        result = SlotResult(
            slot_number=slot_number,
            p1_action=p1_action,
            p2_action=p2_action,
            winner_id=winner_id,
            damage=damage,
            damaged_player_id=damaged_player_id,
            attack_player_id=attack_player_id,
            defender_player_id=defender_player_id,
            evaded=evaded,
            evade_probability=evade_probability,
            shield_absorbed=shield_absorbed,
            p1_hp=self.players[1].hp,
            p2_hp=self.players[2].hp,
            battle_winner_id=self.winner_id,
            is_clash=is_clash,
            p1_win_probability=p1_probability,
            roll=roll,
        )
        self.current_slot_index += 1
        self.last_result = result
        self.results.append(result)
        return result

    def start_next_round(self) -> bool:
        if self.phase is not BattlePhase.RESOLUTION:
            return False
        if self.current_slot_index != MAX_SKILL_SLOTS:
            return False
        self.round_number += 1
        self.phase = BattlePhase.PLANNING
        self.current_slot_index = 0
        self.results.clear()
        self.last_result = None
        self._generate_round_candidates()
        return True
