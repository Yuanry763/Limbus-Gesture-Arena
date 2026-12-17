"""Camera-controlled, turn-based five-slot PVP battle demo."""

import argparse
import time
from enum import Enum
from typing import Any

import pygame

from animation_preview import CharacterRenderer
from asset_loader import load_character_a_clips, load_character_b_clips
from battle_system import (
    DEFAULT_MAX_HP,
    BattleAction,
    PLANNING_DURATION_SECONDS,
    MAX_SKILL_SLOTS,
    BattleEngine,
    BattlePhase,
    DefenseAction,
    Skill,
    SlotResult,
)
from camera_demo import MAX_CONSECUTIVE_READ_FAILURES, _draw_hand
from character import Character
from gesture_recognition import (
    Gesture,
    GestureClassifier,
    GestureController,
    GestureEvent,
    GestureEventType,
)
from hand_tracking import HandObservation, HandTracker, PlayerAssigner


WINDOW_SIZE = (1280, 800)
FLOOR_Y = 570
CHARACTER_HEIGHT = 310
HP_BAR_WIDTH = 430
HP_BAR_HEIGHT = 22
SLOT_WIDTH = 80
SLOT_HEIGHT = 54
SLOT_GAP = 8
CAMERA_PREVIEW_SIZE = (240, 135)
RESOLUTION_MINIMUM_MS = 850
HURT_FEEDBACK_MS = 600

GESTURE_ACTIONS: dict[Gesture, BattleAction] = {
    Gesture.SKILL1: Skill.SKILL1,
    Gesture.SKILL2: Skill.SKILL2,
    Gesture.SKILL3: Skill.SKILL3,
    Gesture.EVADE: DefenseAction.EVADE,
    Gesture.GUARD: DefenseAction.GUARD,
}
DEBUG_SKILLS = {
    pygame.K_1: Skill.SKILL1,
    pygame.K_2: Skill.SKILL2,
    pygame.K_3: Skill.SKILL3,
}
SKILL_COLORS = {
    Skill.SKILL1: (74, 144, 226),
    Skill.SKILL2: (150, 88, 190),
    Skill.SKILL3: (220, 88, 75),
}
DEFENSE_COLORS = {
    DefenseAction.EVADE: (57, 153, 191),
    DefenseAction.GUARD: (49, 143, 84),
}
DEBUG_SKILLS_P2 = {
    pygame.K_KP1: Skill.SKILL1,
    pygame.K_KP2: Skill.SKILL2,
    pygame.K_KP3: Skill.SKILL3,
}


class InputMode(str, Enum):
    SINGLE = "single"
    DUAL = "dual"


class BattleDemo:
    def __init__(
        self,
        camera_index: int = 0,
        demo_hp: int = DEFAULT_MAX_HP,
        input_mode: InputMode = InputMode.DUAL,
    ) -> None:
        try:
            import cv2
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "OpenCV is missing. Install dependencies with "
                "'python -m pip install -r requirements.txt'."
            ) from error

        self.cv2: Any = cv2
        self.camera_index = camera_index
        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError(
                f"Could not open camera {camera_index}. Check the camera "
                "connection or try another index with --camera-index."
            )

        try:
            pygame.init()
            self.screen = pygame.display.set_mode(WINDOW_SIZE)
            pygame.display.set_caption("Limbus Gesture Arena - Turn-Based PVP")
            self.clock = pygame.time.Clock()
            self.title_font = pygame.font.Font(None, 36)
            self.font = pygame.font.Font(None, 28)
            self.small_font = pygame.font.Font(None, 22)
            self.tiny_font = pygame.font.Font(None, 19)

            clips = {
                1: load_character_a_clips(),
                2: load_character_b_clips(),
            }
            self.renderers = {
                player_id: CharacterRenderer(
                    player_clips,
                    character_height=CHARACTER_HEIGHT,
                    canvas_padding=(0, 0),
                )
                for player_id, player_clips in clips.items()
            }
            self.characters = {
                player_id: Character(renderer.clips)
                for player_id, renderer in self.renderers.items()
            }
            self.engine = BattleEngine(demo_hp)
            self.tracker = HandTracker()
        except Exception:
            self.camera.release()
            pygame.quit()
            raise

        self.assigner = PlayerAssigner()
        self.classifier = GestureClassifier()
        self.input_mode = input_mode
        self.gesture_controller = GestureController(
            cooldowns={
                Gesture.SKILL1: 0.0,
                Gesture.SKILL2: 0.0,
                Gesture.SKILL3: 0.0,
                Gesture.EVADE: 0.0,
            }
        )
        self.active_player = 1
        self.gestures: dict[int, Gesture | None] = {1: None, 2: None}
        self.camera_frame: Any = None
        self.detected_hand_count = 0
        self.consecutive_read_failures = 0
        self.running = True
        now = time.monotonic()
        self.planning_deadline = now + PLANNING_DURATION_SECONDS
        self.resolution_elapsed_ms = 0
        self.resolution_duration_ms = 0
        self.current_result: SlotResult | None = None
        self.hurt_elapsed_ms = {1: 0, 2: 0}
        self.feedback_message = ""
        self.feedback_until = 0.0
        self.active_gesture_text = "None"

    def _set_feedback(self, message: str, now: float) -> None:
        self.feedback_message = message
        self.feedback_until = now + 2.0

    def _select_action(
        self,
        player_id: int,
        action: BattleAction,
        now: float,
    ) -> bool:
        if self.engine.phase is not BattlePhase.PLANNING:
            return False
        if len(self.engine.player(player_id).selected_actions) >= MAX_SKILL_SLOTS:
            self._set_feedback(
                f"P{player_id} selection is complete",
                now,
            )
            return False
        accepted = self.engine.select_action(player_id, action)
        if not accepted:
            if isinstance(action, Skill):
                message = (
                    f"P{player_id} has no remaining Skill {int(action)} candidate"
                )
            else:
                message = f"P{player_id} could not select {action.value}"
            self._set_feedback(message, now)
            return False

        selected_count = len(self.engine.player(player_id).selected_actions)
        if selected_count == MAX_SKILL_SLOTS:
            self._set_feedback(f"P{player_id} selection complete; waiting", now)
        else:
            action_name = (
                f"Skill {int(action)}" if isinstance(action, Skill) else action.value
            )
            self._set_feedback(
                f"P{player_id} selected {action_name} ({selected_count}/5)",
                now,
            )
        if self.engine.phase is BattlePhase.RESOLUTION:
            self._begin_resolution_slot()
        return True

    def _finish_planning(self, now: float) -> None:
        if self.engine.finish_planning():
            self._set_feedback("Planning complete", now)
            self._begin_resolution_slot()

    def _restart_battle(self, now: float) -> None:
        self.engine.reset()
        for character in self.characters.values():
            character.set_state("idle")
        self.active_player = 1
        self.current_result = None
        self.resolution_elapsed_ms = 0
        self.resolution_duration_ms = 0
        self.hurt_elapsed_ms = {1: 0, 2: 0}
        self.planning_deadline = now + PLANNING_DURATION_SECONDS
        self._set_feedback("New battle", now)

    def _handle_keyboard(
        self,
        event: pygame.event.Event,
        now: float | None = None,
    ) -> None:
        timestamp = time.monotonic() if now is None else now
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type != pygame.KEYDOWN:
            return
        if event.key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif event.key == pygame.K_TAB:
            if (
                self.engine.phase is BattlePhase.PLANNING
                and self.input_mode is InputMode.SINGLE
            ):
                self.active_player = 3 - self.active_player
                self._set_feedback(f"Gesture input: Player {self.active_player}", timestamp)
        elif event.key in DEBUG_SKILLS:
            self._select_action(
                self.active_player if self.input_mode is InputMode.SINGLE else 1,
                DEBUG_SKILLS[event.key],
                timestamp,
            )
        elif event.key in DEBUG_SKILLS_P2 and self.input_mode is InputMode.DUAL:
            self._select_action(2, DEBUG_SKILLS_P2[event.key], timestamp)
        elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
            self._finish_planning(timestamp)
        elif event.key == pygame.K_r and self.engine.phase is BattlePhase.BATTLE_END:
            self._restart_battle(timestamp)

    def _handle_gesture_event(
        self,
        player_id: int,
        event: GestureEvent,
        now: float,
    ) -> None:
        if (
            self.engine.phase is BattlePhase.PLANNING
            and (
                self.input_mode is InputMode.DUAL
                or player_id == self.active_player
            )
            and event.event_type is GestureEventType.PRESSED
            and event.action_triggered
        ):
            action = GESTURE_ACTIONS.get(event.gesture)
            if action is not None:
                self._select_action(player_id, action, now)

    def _update_gesture_states(
        self,
        assignments: dict[int, HandObservation],
        now: float,
    ) -> None:
        self.detected_hand_count = len(assignments)
        for player_id in (1, 2):
            hand = assignments.get(player_id)
            observed = (
                self.classifier.classify(hand.landmarks)
                if hand is not None
                else None
            )
            events = self.gesture_controller.update(player_id, observed, now=now)
            self.gestures[player_id] = self.gesture_controller.current_gesture(player_id)
            if player_id == self.active_player:
                self.active_gesture_text = (
                    observed.value if observed is not None else "None"
                )
            for event in events:
                self._handle_gesture_event(player_id, event, now)

    def _assign_hands(
        self,
        hands: tuple[HandObservation, ...],
    ) -> dict[int, HandObservation]:
        # Dual mode assigns both tracked hands by left/right position; single
        # mode routes one hand to the player selected with Tab.
        if len(hands) > 2:
            ordered_hands = sorted(hands, key=lambda hand: hand.wrist_x)
            hands = (ordered_hands[0], ordered_hands[-1])
        if len(hands) == 1 and self.input_mode is InputMode.SINGLE:
            return {self.active_player: hands[0]}
        return self.assigner.assign(hands)

    def _read_camera(self, now: float) -> None:
        success, frame = self.camera.read()
        if not success or frame is None:
            self.consecutive_read_failures += 1
            if self.consecutive_read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                raise RuntimeError(
                    f"Camera {self.camera_index} failed to provide "
                    f"{MAX_CONSECUTIVE_READ_FAILURES} consecutive frames."
                )
            self.camera_frame = None
            self._update_gesture_states({}, now)
            return

        self.consecutive_read_failures = 0
        frame = self.cv2.flip(frame, 1)
        hands = self.tracker.process(frame)
        assignments = self._assign_hands(hands)
        for player_id, hand in assignments.items():
            _draw_hand(self.cv2, frame, hand, player_id)
        self.camera_frame = frame
        self._update_gesture_states(assignments, now)

    def _begin_resolution_slot(self) -> None:
        result = self.engine.resolve_next_slot()
        self.current_result = result
        self.resolution_elapsed_ms = 0
        self.resolution_duration_ms = RESOLUTION_MINIMUM_MS
        for player_id, character in self.characters.items():
            if character.state != "idle":
                character.set_state("idle")
            self.hurt_elapsed_ms[player_id] = 0

        actions = {1: result.p1_action, 2: result.p2_action}
        # Animate the resolved actions, not the planning gestures, so both
        # characters visually respond to the same slot outcome.
        for player_id, action in actions.items():
            if action is DefenseAction.EVADE:
                self.characters[player_id].play_action("evade")
            elif action is DefenseAction.GUARD:
                self.characters[player_id].set_state("guard")

        if result.attack_player_id is not None:
            attack_action = actions[result.attack_player_id]
            if not isinstance(attack_action, Skill):
                raise RuntimeError("An attacker must have a skill action.")
            attack_state = f"skill{int(attack_action)}"
            attacker = self.characters[result.attack_player_id]
            attacker.play_action(attack_state)
            self.resolution_duration_ms = max(
                self.resolution_duration_ms,
                sum(attacker.clips[attack_state].durations_ms),
            )
        if result.damaged_player_id is not None:
            self.characters[result.damaged_player_id].set_state("hurt")
            self.hurt_elapsed_ms[result.damaged_player_id] = HURT_FEEDBACK_MS

    def _update_round(self, elapsed_ms: int, now: float) -> None:
        for player_id, character in self.characters.items():
            character.advance(elapsed_ms)
            if self.hurt_elapsed_ms[player_id] > 0:
                self.hurt_elapsed_ms[player_id] = max(
                    0,
                    self.hurt_elapsed_ms[player_id] - elapsed_ms,
                )
                if (
                    self.hurt_elapsed_ms[player_id] == 0
                    and character.state == "hurt"
                ):
                    character.set_state("idle")

        if self.engine.phase is BattlePhase.PLANNING:
            if now >= self.planning_deadline:
                self._finish_planning(now)
            return
        if self.engine.phase is not BattlePhase.RESOLUTION:
            return

        self.resolution_elapsed_ms += elapsed_ms
        if self.resolution_elapsed_ms < self.resolution_duration_ms:
            return
        if self.engine.phase is BattlePhase.BATTLE_END:
            return
        if self.engine.current_slot_index < MAX_SKILL_SLOTS:
            self._begin_resolution_slot()
            return
        if self.engine.start_next_round():
            self.current_result = None
            self.planning_deadline = now + PLANNING_DURATION_SECONDS
            self._set_feedback("New round: select skills", now)

    def _draw_hp(self, player_id: int, x: int, y: int, label: str) -> None:
        player = self.engine.player(player_id)
        self.screen.blit(self.font.render(label, True, (32, 36, 40)), (x, y))
        value_text = self.small_font.render(
            f"{player.hp} / {self.engine.max_hp}",
            True,
            (32, 36, 40),
        )
        self.screen.blit(value_text, (x + HP_BAR_WIDTH - value_text.get_width(), y))
        bar_y = y + 28
        pygame.draw.rect(
            self.screen,
            (222, 225, 228),
            (x, bar_y, HP_BAR_WIDTH, HP_BAR_HEIGHT),
            border_radius=6,
        )
        ratio = player.hp / self.engine.max_hp
        if ratio > 0:
            pygame.draw.rect(
                self.screen,
                (67, 174, 107) if ratio > 0.35 else (214, 82, 72),
                (x, bar_y, max(1, round(HP_BAR_WIDTH * ratio)), HP_BAR_HEIGHT),
                border_radius=6,
            )

    def _draw_slots(self, player_id: int, x: int, y: int) -> None:
        player = self.engine.player(player_id)
        for slot_index, action in enumerate(player.slots):
            rect = pygame.Rect(
                x + slot_index * (SLOT_WIDTH + SLOT_GAP),
                y,
                SLOT_WIDTH,
                SLOT_HEIGHT,
            )
            current = (
                self.engine.phase is BattlePhase.RESOLUTION
                and self.current_result is not None
                and self.current_result.slot_number == slot_index + 1
            )
            pygame.draw.rect(
                self.screen,
                (255, 242, 188) if current else (246, 247, 248),
                rect,
                border_radius=7,
            )
            pygame.draw.rect(
                self.screen,
                (45, 114, 198) if current else (190, 195, 201),
                rect,
                width=3 if current else 1,
                border_radius=7,
            )
            if action is None:
                action_label = "—"
                color = (110, 115, 120)
            elif isinstance(action, Skill):
                action_label = f"Skill {int(action)}"
                color = SKILL_COLORS[action]
            else:
                action_label = action.value
                color = DEFENSE_COLORS[action]
            text = (
                "—"
                if action is None
                else f"Slot {slot_index + 1}\n{action_label}"
            )
            lines = text.splitlines()
            for line_index, line in enumerate(lines):
                rendered = self.tiny_font.render(line, True, color)
                self.screen.blit(
                    rendered,
                    rendered.get_rect(
                        center=(
                            rect.centerx,
                            rect.centery + (line_index - (len(lines) - 1) / 2) * 19,
                        )
                    ),
                )

    def _draw_candidate_counts(self, player_id: int, x: int, y: int) -> None:
        counts = self.engine.player(player_id).candidate_counts
        label = "Candidates:  " + "   ".join(
            f"S{int(skill)}: ×{counts.get(skill, 0)}"
            for skill in (Skill.SKILL1, Skill.SKILL2, Skill.SKILL3)
        )
        is_active = (
            self.input_mode is InputMode.DUAL or self.active_player == player_id
        )
        color = (45, 114, 198) if is_active else (75, 80, 85)
        self.screen.blit(self.small_font.render(label, True, color), (x, y))
        if len(self.engine.player(player_id).selected_actions) == MAX_SKILL_SLOTS:
            complete = self.small_font.render("Selection complete", True, (47, 145, 86))
            self.screen.blit(complete, (x, y + 22))

    def _draw_characters(self) -> None:
        for player_id, center_x in ((1, 320), (2, 960)):
            sprite = self.characters[player_id].current_frame
            if player_id == 2:
                sprite = pygame.transform.flip(sprite, True, False)
            self.screen.blit(sprite, sprite.get_rect(midbottom=(center_x, FLOOR_Y)))
        pygame.draw.line(
            self.screen,
            (95, 99, 104),
            (25, FLOOR_Y),
            (WINDOW_SIZE[0] - 25, FLOOR_Y),
            2,
        )

    def _result_text(self) -> str:
        result = self.current_result
        if result is None:
            return ""
        p1_text = self._action_label(result.p1_action)
        p2_text = self._action_label(result.p2_action)
        defender_text = (
            f"P{result.defender_player_id}"
            if result.defender_player_id is not None
            else "Defender"
        )
        if result.evaded:
            probability_text = (
                ""
                if result.evade_probability is None
                else f" ({result.evade_probability:.0%})"
            )
            outcome = f"{defender_text} evades{probability_text}"
        elif result.shield_absorbed:
            outcome = f"{defender_text} Guard absorbs {result.shield_absorbed}"
        elif result.is_clash:
            outcome = f"Coin: P{result.winner_id} WIN"
        elif result.attack_player_id is not None:
            outcome = f"P{result.attack_player_id} hits"
            if result.evade_probability is not None:
                outcome += f"; Evade failed ({result.evade_probability:.0%})"
        else:
            outcome = "No action"
        if result.damaged_player_id is not None:
            outcome += f" (-{result.damage} HP)"
        return f"Slot {result.slot_number}: {p1_text} vs {p2_text}  →  {outcome}"

    @staticmethod
    def _action_label(action: BattleAction | None) -> str:
        if action is None:
            return "Empty"
        if isinstance(action, Skill):
            return f"Skill {int(action)}"
        return action.value

    def _draw_camera_preview(self) -> None:
        x, y = 30, 650
        rect = pygame.Rect(x, y, *CAMERA_PREVIEW_SIZE)
        pygame.draw.rect(self.screen, (224, 227, 230), rect)
        if self.camera_frame is not None:
            resized = self.cv2.resize(self.camera_frame, CAMERA_PREVIEW_SIZE)
            rgb = self.cv2.cvtColor(resized, self.cv2.COLOR_BGR2RGB)
            surface = pygame.image.frombuffer(
                rgb.tobytes(),
                CAMERA_PREVIEW_SIZE,
                "RGB",
            )
            self.screen.blit(surface, rect)
        pygame.draw.rect(self.screen, (105, 110, 115), rect, width=1)

    def _draw(self, now: float) -> None:
        self.screen.fill((255, 255, 255))
        self._draw_hp(1, 30, 18, "Player 1 · Rodion")
        self._draw_hp(2, 820, 18, "Player 2 · Ryōshū")
        if self.engine.phase is BattlePhase.PLANNING:
            remaining = max(0, self.planning_deadline - now)
            timer_label = f"{remaining:04.1f}s"
            if self.input_mode is InputMode.DUAL:
                timer_label += " shared"
            center_status = f"Round {self.engine.round_number}  |  {timer_label}"
        elif self.engine.phase is BattlePhase.RESOLUTION:
            center_status = f"Round {self.engine.round_number}  |  RESOLUTION"
        else:
            center_status = f"Round {self.engine.round_number}  |  GAME OVER"
        status = self.font.render(center_status, True, (35, 40, 45))
        self.screen.blit(status, status.get_rect(center=(WINDOW_SIZE[0] // 2, 44)))

        self._draw_slots(1, 30, 112)
        self._draw_slots(2, 820, 112)
        self._draw_candidate_counts(1, 30, 178)
        self._draw_candidate_counts(2, 820, 178)
        self._draw_characters()

        if self.engine.phase is BattlePhase.PLANNING:
            if self.input_mode is InputMode.SINGLE:
                gesture_line = (
                    f"Single input: Player {self.active_player}  |  Gesture: "
                    f"{self.active_gesture_text}  |  "
                    f"{len(self.engine.player(self.active_player).selected_actions)}/5"
                )
            else:
                p1_gesture = self.gestures[1].value if self.gestures[1] else "None"
                p2_gesture = self.gestures[2].value if self.gestures[2] else "None"
                p1_count = len(self.engine.player(1).selected_actions)
                p2_count = len(self.engine.player(2).selected_actions)
                gesture_line = (
                    f"Dual input  |  P1: {p1_gesture} {p1_count}/5"
                    f"  |  P2: {p2_gesture} {p2_count}/5"
                )
        else:
            gesture_line = self._result_text()
        if gesture_line:
            rendered = self.font.render(gesture_line, True, (35, 40, 45))
            self.screen.blit(
                rendered,
                rendered.get_rect(center=(WINDOW_SIZE[0] // 2, 602)),
            )

        self._draw_camera_preview()
        if self.input_mode is InputMode.SINGLE:
            controls = [
                "Mode: SINGLE  |  Tab: switch player",
                "Skill 1/2/3, Evade, Guard gestures fill slots",
                "1/2/3: debug skills  |  Enter/Space: resolve  |  R: restart  |  Q/Esc: quit",
            ]
        else:
            controls = [
                "Mode: DUAL  |  left hand: P1  |  right hand: P2",
                "Skill 1/2/3, Evade, Guard gestures fill slots  |  Enter/Space: resolve",
                "1/2/3: debug P1  |  Num 1/2/3: debug P2  |  R: restart  |  Q/Esc: quit",
            ]
        for index, text in enumerate(controls):
            self.screen.blit(
                self.tiny_font.render(text, True, (74, 80, 86)),
                (295, 656 + index * 22),
            )
        if self.feedback_message and now < self.feedback_until:
            feedback = self.small_font.render(
                self.feedback_message,
                True,
                (47, 119, 73),
            )
            self.screen.blit(
                feedback,
                feedback.get_rect(center=(WINDOW_SIZE[0] // 2, 635)),
            )

        if self.engine.phase is BattlePhase.BATTLE_END:
            winner = self.engine.winner_id
            text = f"Player {winner} Wins  |  Press R to restart"
            overlay = pygame.Surface(WINDOW_SIZE, pygame.SRCALPHA)
            overlay.fill((255, 255, 255, 210))
            self.screen.blit(overlay, (0, 0))
            result = self.title_font.render(text, True, (39, 45, 50))
            self.screen.blit(result, result.get_rect(center=(WINDOW_SIZE[0] // 2, 390)))
        pygame.display.flip()

    def run(self) -> None:
        try:
            while self.running:
                elapsed_ms = self.clock.tick(60)
                now = time.monotonic()
                for event in pygame.event.get():
                    self._handle_keyboard(event, now)
                if not self.running:
                    break
                self._read_camera(now)
                self._update_round(elapsed_ms, now)
                self._draw(now)
        finally:
            self.camera.release()
            self.tracker.close()
            pygame.quit()


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("HP must be a positive integer.") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("HP must be a positive integer.")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="camera device index (default: 0)",
    )
    parser.add_argument(
        "--demo-hp",
        type=_positive_integer,
        default=DEFAULT_MAX_HP,
        help=f"starting HP for each player (default: {DEFAULT_MAX_HP})",
    )
    parser.add_argument(
        "--input-mode",
        choices=tuple(mode.value for mode in InputMode),
        default=InputMode.DUAL.value,
        help="gesture input mode: dual (default) or single",
    )
    args = parser.parse_args()
    BattleDemo(
        camera_index=args.camera_index,
        demo_hp=args.demo_hp,
        input_mode=InputMode(args.input_mode),
    ).run()


if __name__ == "__main__":
    main()
