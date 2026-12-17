"""MediaPipe hand tracking and screen-side player assignment."""

from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class HandLandmark:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class HandObservation:
    landmarks: tuple[HandLandmark, ...]
    handedness: str | None = None

    @property
    def wrist_x(self) -> float:
        if not self.landmarks:
            raise ValueError("A hand observation must contain its wrist landmark.")
        return self.landmarks[0].x


class PlayerAssigner:
    """Assign up to two detected hands to the left and right screen players."""

    def __init__(self, center_buffer: float = 0.05) -> None:
        if not isfinite(center_buffer) or not 0 <= center_buffer < 0.5:
            raise ValueError("Center buffer must be a finite value in [0, 0.5).")

        self.center_buffer = center_buffer
        self._last_single_player: int | None = None
        self._last_wrist_x: dict[int, float] = {}

    def assign(self, hands: tuple[HandObservation, ...]) -> dict[int, HandObservation]:
        if len(hands) > 2:
            raise ValueError("Player assignment supports at most two hands.")
        if not hands:
            return {}

        if len(hands) == 2:
            # In dual mode, screen-side order is the player identity; handedness
            # is unreliable for assigning players who may swap hands.
            left_hand, right_hand = sorted(hands, key=lambda hand: hand.wrist_x)
            assignments = {1: left_hand, 2: right_hand}
            self._last_single_player = None
        else:
            hand = hands[0]
            wrist_x = hand.wrist_x
            left_boundary = 0.5 - self.center_buffer
            right_boundary = 0.5 + self.center_buffer

            # Keep the previous assignment inside a center dead zone to avoid
            # flicker when one tracked wrist moves around the player boundary.
            if wrist_x <= left_boundary:
                player_id = 1
            elif wrist_x >= right_boundary:
                player_id = 2
            elif self._last_single_player is not None:
                player_id = self._last_single_player
            else:
                player_id = min(
                    (1, 2),
                    key=lambda candidate: (
                        abs(wrist_x - self._last_wrist_x.get(candidate, candidate - 1)),
                        candidate,
                    ),
                )

            self._last_single_player = player_id
            assignments = {player_id: hand}

        for player_id, hand in assignments.items():
            self._last_wrist_x[player_id] = hand.wrist_x
        return assignments


class HandTracker:
    """Track up to two hands in BGR camera frames using MediaPipe Hands."""

    def __init__(
        self,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        try:
            import cv2
            import mediapipe as mp
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Camera tracking dependencies are missing. Install them with "
                "'python -m pip install -r requirements.txt'."
            ) from error

        self._cv2: Any = cv2
        # Video mode reuses MediaPipe's tracker and caps inference at two hands.
        self._hands: Any = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: Any) -> tuple[HandObservation, ...]:
        frame_rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        result = self._hands.process(frame_rgb)
        raw_hands = result.multi_hand_landmarks or ()
        handedness_results = result.multi_handedness or ()

        observations = []
        for index, raw_hand in enumerate(raw_hands):
            classification = (
                handedness_results[index].classification[0].label
                if index < len(handedness_results)
                and handedness_results[index].classification
                else None
            )
            observations.append(
                HandObservation(
                    landmarks=tuple(
                        HandLandmark(point.x, point.y, point.z)
                        for point in raw_hand.landmark
                    ),
                    handedness=classification,
                )
            )
        return tuple(observations)

    def close(self) -> None:
        self._hands.close()
