"""Static hand gesture classification, stabilization, and action events."""

from dataclasses import dataclass, field
from enum import Enum
from math import acos, degrees, isfinite, sqrt
from time import monotonic
from typing import Mapping

from hand_tracking import HandLandmark


class Gesture(str, Enum):
    SKILL1 = "Skill 1"
    SKILL2 = "Skill 2"
    SKILL3 = "Skill 3"
    EVADE = "Evade"
    GUARD = "Guard"


class GestureEventType(str, Enum):
    PRESSED = "pressed"
    RELEASED = "released"


@dataclass(frozen=True)
class GestureEvent:
    player_id: int
    gesture: Gesture
    event_type: GestureEventType
    action_triggered: bool = False


@dataclass
class _PlayerState:
    candidate: Gesture | None = None
    candidate_frames: int = 0
    stable: Gesture | None = None
    next_action_time: dict[Gesture, float] = field(default_factory=dict)


DEFAULT_ACTION_COOLDOWNS = {
    Gesture.SKILL1: 1.0,
    Gesture.SKILL2: 1.0,
    Gesture.SKILL3: 1.0,
    Gesture.EVADE: 0.75,
}

FINGER_ANGLE_THRESHOLD = 150.0
INDEX_ANGLE_THRESHOLD = 138.0
THUMB_ANGLE_THRESHOLD = 145.0
FINGER_EXTENSION_RATIO = 0.85
INDEX_EXTENSION_RATIO_THRESHOLD = 0.78
THUMB_SPREAD_RATIO = 0.4


def _joint_angle(
    first: HandLandmark,
    joint: HandLandmark,
    last: HandLandmark,
) -> float | None:
    first_vector = (first.x - joint.x, first.y - joint.y, first.z - joint.z)
    last_vector = (last.x - joint.x, last.y - joint.y, last.z - joint.z)
    if not all(isfinite(component) for component in (*first_vector, *last_vector)):
        return None
    first_length = sqrt(sum(component * component for component in first_vector))
    last_length = sqrt(sum(component * component for component in last_vector))
    if first_length == 0 or last_length == 0:
        return None

    cosine = sum(
        first_component * last_component
        for first_component, last_component in zip(first_vector, last_vector)
    ) / (first_length * last_length)
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _distance(first: HandLandmark, last: HandLandmark) -> float:
    return sqrt(
        (first.x - last.x) ** 2
        + (first.y - last.y) ** 2
        + (first.z - last.z) ** 2
    )


def _digit_is_extended(
    landmarks: tuple[HandLandmark, ...],
    base: int,
    joint: int,
    distal: int,
    tip: int,
    angle_threshold: float,
    extension_ratio_threshold: float = FINGER_EXTENSION_RATIO,
) -> bool | None:
    # Combine the joint angle with tip-to-base straightness; the ratio is less
    # sensitive than a single image-axis comparison to hand orientation.
    angle = _joint_angle(landmarks[base], landmarks[joint], landmarks[distal])
    if angle is None:
        return None

    path_length = sum(
        _distance(landmarks[start], landmarks[end])
        for start, end in ((base, joint), (joint, distal), (distal, tip))
    )
    if path_length == 0:
        return None
    extension_ratio = _distance(landmarks[base], landmarks[tip]) / path_length
    return (
        angle >= angle_threshold
        and extension_ratio >= extension_ratio_threshold
    )


class GestureClassifier:
    """Classify the required gestures from MediaPipe's 21 hand landmarks."""

    def finger_extensions(
        self,
        landmarks: tuple[HandLandmark, ...],
    ) -> tuple[bool | None, bool, bool, bool, bool] | None:
        if len(landmarks) != 21:
            return None
        if any(
            not isfinite(coordinate)
            for point in landmarks
            for coordinate in (point.x, point.y, point.z)
        ):
            return None

        thumb_extended = _digit_is_extended(
            landmarks,
            base=1,
            joint=2,
            distal=3,
            tip=4,
            angle_threshold=THUMB_ANGLE_THRESHOLD,
        )
        palm_width = _distance(landmarks[5], landmarks[17])
        if thumb_extended is not None and palm_width != 0:
            thumb_spread = _distance(landmarks[4], landmarks[5]) / palm_width
            thumb_extended = thumb_extended and thumb_spread >= THUMB_SPREAD_RATIO
        else:
            thumb_extended = None

        finger_joints = ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))
        fingers_extended = []
        for finger_index, (base, joint, distal) in enumerate(finger_joints):
            tip = distal + 1
            is_index_finger = finger_index == 0
            extended = _digit_is_extended(
                landmarks,
                base=base,
                joint=joint,
                distal=distal,
                tip=tip,
                angle_threshold=(
                    INDEX_ANGLE_THRESHOLD
                    if is_index_finger
                    else FINGER_ANGLE_THRESHOLD
                ),
                extension_ratio_threshold=(
                    INDEX_EXTENSION_RATIO_THRESHOLD
                    if is_index_finger
                    else FINGER_EXTENSION_RATIO
                ),
            )
            if extended is None:
                return None
            fingers_extended.append(extended)

        return (
            thumb_extended,
            fingers_extended[0],
            fingers_extended[1],
            fingers_extended[2],
            fingers_extended[3],
        )

    def classify_extensions(
        self,
        extended: tuple[bool | None, bool, bool, bool, bool] | None,
    ) -> Gesture | None:
        if extended is None:
            return None
        # Skill 1 is defined by the index and the three folded fingers; thumb
        # posture is intentionally don't-care because it varies between users.
        if extended[1:] == (True, False, False, False):
            return Gesture.SKILL1
        if any(value is None for value in extended):
            return None
        if not any(extended):
            return Gesture.EVADE
        if all(extended):
            return Gesture.GUARD
        if extended == (False, True, True, False, False):
            return Gesture.SKILL2
        if extended == (False, True, True, True, False):
            return Gesture.SKILL3
        return None

    def classify(self, landmarks: tuple[HandLandmark, ...]) -> Gesture | None:
        return self.classify_extensions(self.finger_extensions(landmarks))


class GestureController:
    """Stabilize per-player gesture states and emit debounced action events."""

    def __init__(
        self,
        stabilization_frames: int = 4,
        release_frames: int = 3,
        cooldowns: Mapping[Gesture, float] | None = None,
    ) -> None:
        if stabilization_frames < 1:
            raise ValueError("Stabilization frames must be at least one.")
        if release_frames < 1:
            raise ValueError("Release frames must be at least one.")

        self.stabilization_frames = stabilization_frames
        self.release_frames = release_frames
        self.cooldowns = {**DEFAULT_ACTION_COOLDOWNS, **(cooldowns or {})}
        if any(not isfinite(duration) or duration < 0 for duration in self.cooldowns.values()):
            raise ValueError("Gesture cooldowns must be finite, non-negative durations.")
        self._players: dict[int, _PlayerState] = {}

    def update(
        self,
        player_id: int,
        observed: Gesture | None,
        now: float | None = None,
    ) -> tuple[GestureEvent, ...]:
        if player_id not in (1, 2):
            raise ValueError("Player ID must be 1 or 2.")
        timestamp = monotonic() if now is None else now
        if not isfinite(timestamp):
            raise ValueError("Update time must be finite.")

        state = self._players.setdefault(player_id, _PlayerState())
        if observed == state.candidate:
            state.candidate_frames += 1
        else:
            state.candidate = observed
            state.candidate_frames = 1

        required_frames = (
            self.release_frames if observed is None else self.stabilization_frames
        )
        if (
            state.candidate_frames < required_frames
            or observed == state.stable
        ):
            return ()

        # Emit a press only after a stable pose, and a release only after neutral
        # frames, so per-frame landmark noise cannot repeatedly trigger actions.
        previous = state.stable
        state.stable = observed
        events = []
        if previous is not None:
            events.append(
                GestureEvent(
                    player_id=player_id,
                    gesture=previous,
                    event_type=GestureEventType.RELEASED,
                )
            )
        if observed is None:
            return tuple(events)

        next_action_time = state.next_action_time.get(observed, float("-inf"))
        action_triggered = timestamp >= next_action_time
        if action_triggered:
            cooldown = self.cooldowns.get(observed, 0.0)
            state.next_action_time[observed] = timestamp + cooldown
        events.append(
            GestureEvent(
                player_id=player_id,
                gesture=observed,
                event_type=GestureEventType.PRESSED,
                action_triggered=action_triggered,
            )
        )
        return tuple(events)

    def current_gesture(self, player_id: int) -> Gesture | None:
        if player_id not in (1, 2):
            raise ValueError("Player ID must be 1 or 2.")
        state = self._players.get(player_id)
        return state.stable if state is not None else None
