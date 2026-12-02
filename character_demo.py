"""Two-character camera-controlled animation demo."""

import argparse
import time
from typing import Any

import pygame

from animation_preview import (
    CHARACTER_A_SCALE_FACTORS,
    CHARACTER_HEIGHT,
    FLOOR_Y,
    STATE_SCALE_FACTORS,
    WINDOW_SIZE,
    CharacterRenderer,
)
from asset_loader import load_character_a_clips, load_character_b_clips
from camera_demo import (
    MAX_CONSECUTIVE_READ_FAILURES,
    _draw_hand,
)
from character import Character
from gesture_recognition import (
    Gesture,
    GestureClassifier,
    GestureController,
    GestureEventType,
)
from hand_tracking import HandObservation, HandTracker, PlayerAssigner


KEY_TO_PLAYER_ACTION = {
    pygame.K_1: (1, "idle"),
    pygame.K_2: (1, "skill1"),
    pygame.K_3: (1, "skill2"),
    pygame.K_4: (1, "skill3"),
    pygame.K_g: (1, "guard"),
    pygame.K_e: (1, "evade"),
    pygame.K_m: (1, "move"),
    pygame.K_KP1: (2, "idle"),
    pygame.K_KP2: (2, "skill1"),
    pygame.K_KP3: (2, "skill2"),
    pygame.K_KP4: (2, "skill3"),
    pygame.K_KP5: (2, "guard"),
    pygame.K_KP6: (2, "evade"),
    pygame.K_KP7: (2, "move"),
}
STATE_LABELS = {
    "idle": "Idle",
    "skill1": "Skill 1",
    "skill2": "Skill 2",
    "skill3": "Skill 3",
    "guard": "Guard",
    "evade": "Evade",
    "move": "Move",
}
GESTURE_TO_STATE = {
    Gesture.SKILL1: "skill1",
    Gesture.SKILL2: "skill2",
    Gesture.SKILL3: "skill3",
    Gesture.EVADE: "evade",
}


class CharacterGestureDemo:
    def __init__(self, camera_index: int = 0) -> None:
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

        pygame.init()
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("Limbus Gesture Arena - Two-Character Gesture Demo")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 32)
        self.small_font = pygame.font.Font(None, 24)

        self.renderers = {
            1: CharacterRenderer(
                load_character_a_clips(),
                character_height=CHARACTER_HEIGHT,
                state_scales=CHARACTER_A_SCALE_FACTORS,
            ),
            2: CharacterRenderer(
                load_character_b_clips(),
                character_height=CHARACTER_HEIGHT,
                state_scales=STATE_SCALE_FACTORS,
            ),
        }
        self.characters = {
            player_id: Character(renderer.clips)
            for player_id, renderer in self.renderers.items()
        }
        self.tracker = HandTracker()
        self.assigner = PlayerAssigner()
        self.classifier = GestureClassifier()
        self.gesture_controller = GestureController()
        self.gestures: dict[int, Gesture | None] = {1: None, 2: None}
        self.detected_hand_count = 0
        self.running = True
        self.consecutive_read_failures = 0

    def _handle_keyboard(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                self.running = False
            elif event.key in KEY_TO_PLAYER_ACTION:
                player_id, action = KEY_TO_PLAYER_ACTION[event.key]
                self.characters[player_id].set_state(action)

    def _update_players(
        self,
        assignments: dict[int, HandObservation],
        now: float,
    ) -> None:
        for player_id in (1, 2):
            hand = assignments.get(player_id)
            observed = (
                self.classifier.classify(hand.landmarks)
                if hand is not None
                else None
            )
            events = self.gesture_controller.update(player_id, observed, now=now)
            self.gestures[player_id] = self.gesture_controller.current_gesture(player_id)
            character = self.characters[player_id]
            for event in events:
                character.handle_gesture_event(event)
                if (
                    event.event_type is GestureEventType.PRESSED
                    and event.gesture in GESTURE_TO_STATE
                    and event.action_triggered
                ):
                    print(
                        f"Player {player_id}: "
                        f"{GESTURE_TO_STATE[event.gesture]} triggered"
                    )

    def _assign_detected_hands(
        self,
        hands: tuple[HandObservation, ...],
    ) -> dict[int, HandObservation]:
        self.detected_hand_count = len(hands)
        if len(hands) > 2:
            ordered_hands = sorted(hands, key=lambda hand: hand.wrist_x)
            hands = (ordered_hands[0], ordered_hands[-1])
        return self.assigner.assign(hands)

    def _handle_gesture_events(self, now: float) -> None:
        success, frame = self.camera.read()
        if not success or frame is None:
            self.consecutive_read_failures += 1
            if self.consecutive_read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                raise RuntimeError(
                    f"Camera {self.camera_index} failed to provide "
                    f"{MAX_CONSECUTIVE_READ_FAILURES} consecutive frames."
                )
            self.detected_hand_count = 0
            self._update_players({}, now)
            return

        self.consecutive_read_failures = 0
        frame = self.cv2.flip(frame, 1)
        hands = self.tracker.process(frame)
        assignments = self._assign_detected_hands(hands)
        for player_id, hand in assignments.items():
            _draw_hand(self.cv2, frame, hand, player_id)
        if self.detected_hand_count >= 2:
            self.cv2.putText(
                frame,
                "2+ hands detected - demo continues (max 2 players)",
                (12, frame.shape[0] - 42),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 180, 255),
                2,
            )
        self.cv2.imshow("Limbus Gesture Arena - Camera", frame)
        self._update_players(assignments, now)

        key = self.cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            self.running = False

    def _draw(self) -> None:
        self.screen.fill((23, 27, 33))
        pygame.draw.line(
            self.screen,
            (77, 84, 92),
            (0, FLOOR_Y),
            (WINDOW_SIZE[0], FLOOR_Y),
            2,
        )
        self.screen.blit(
            self.font.render(
                "Two-Character Gesture Animation Demo",
                True,
                (225, 229, 232),
            ),
            (24, 20),
        )
        for player_id, center_x, name, label_x in (
            (1, WINDOW_SIZE[0] // 4, "Player 1 - Character A", 24),
            (
                2,
                WINDOW_SIZE[0] * 3 // 4,
                "Player 2 - Character B",
                WINDOW_SIZE[0] // 2 + 24,
            ),
        ):
            character = self.characters[player_id]
            renderer = self.renderers[player_id]
            sprite = character.current_frame
            if player_id == 2:
                sprite = pygame.transform.flip(sprite, True, False)
            self.screen.blit(
                sprite,
                sprite.get_rect(
                    midbottom=(
                        center_x,
                        FLOOR_Y + renderer.bottom_padding,
                    )
                ),
            )
            self.screen.blit(
                self.font.render(name, True, (225, 229, 232)),
                (label_x, 60),
            )
            gesture = self.gestures[player_id]
            gesture_label = gesture.value if gesture is not None else "None"
            if gesture is Gesture.GUARD:
                gesture_label += " (active)"
            self.screen.blit(
                self.small_font.render(
                    f"Animation: {STATE_LABELS[character.state]}",
                    True,
                    (225, 229, 232),
                ),
                (label_x, 94),
            )
            self.screen.blit(
                self.small_font.render(
                    f"Gesture: {gesture_label}",
                    True,
                    (190, 200, 210),
                ),
                (label_x, 122),
            )
        self.screen.blit(
            self.small_font.render(
                "Debug P1: 1 Idle  2-4 Skills  G Guard  E Evade  M Move",
                True,
                (190, 200, 210),
            ),
            (24, WINDOW_SIZE[1] - 58),
        )
        self.screen.blit(
            self.small_font.render(
                "Debug P2 numpad: 1 Idle  2-4 Skills  5 Guard  6 Evade  7 Move  |  Q/Esc Quit",
                True,
                (190, 200, 210),
            ),
            (24, WINDOW_SIZE[1] - 30),
        )
        if self.detected_hand_count >= 2:
            warning = self.small_font.render(
                "2+ HANDS DETECTED - DEMO CONTINUES (MAX 2 PLAYERS)",
                True,
                (255, 220, 150),
            )
            warning_background = pygame.Surface(
                (warning.get_width() + 28, warning.get_height() + 12),
                pygame.SRCALPHA,
            )
            warning_background.fill((90, 48, 12, 220))
            warning_rect = warning_background.get_rect(
                center=(WINDOW_SIZE[0] // 2, 670)
            )
            self.screen.blit(warning_background, warning_rect)
            self.screen.blit(warning, warning.get_rect(center=warning_rect.center))
        pygame.display.flip()

    def run(self) -> None:
        try:
            while self.running:
                elapsed_ms = self.clock.tick(60)
                for event in pygame.event.get():
                    self._handle_keyboard(event)
                if not self.running:
                    break
                self._handle_gesture_events(time.monotonic())
                for character in self.characters.values():
                    character.advance(elapsed_ms)
                self._draw()
        finally:
            self.camera.release()
            self.tracker.close()
            self.cv2.destroyAllWindows()
            pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="camera device index (default: 0)",
    )
    args = parser.parse_args()
    CharacterGestureDemo(camera_index=args.camera_index).run()


if __name__ == "__main__":
    main()
