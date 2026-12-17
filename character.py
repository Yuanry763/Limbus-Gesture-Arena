"""Reusable character animation state controller."""

from typing import Protocol

import pygame

from gesture_recognition import Gesture, GestureEvent, GestureEventType


ONE_SHOT_STATES = {"skill1", "skill2", "skill3", "evade"}
GESTURE_TO_ACTION = {
    Gesture.SKILL1: "skill1",
    Gesture.SKILL2: "skill2",
    Gesture.SKILL3: "skill3",
    Gesture.EVADE: "evade",
}


class AnimationClip(Protocol):
    frames: tuple[pygame.Surface, ...]
    durations_ms: tuple[int, ...]


class Character:
    """Own animation state and translate stabilized gesture events to actions."""

    def __init__(
        self,
        clips: dict[str, AnimationClip],
        evade_duration_ms: int = 600,
    ) -> None:
        if "idle" not in clips:
            raise ValueError("Character clips must include an idle state.")
        if evade_duration_ms <= 0:
            raise ValueError("Evade duration must be greater than zero.")

        self.clips = clips
        self.evade_duration_ms = evade_duration_ms
        self.state = "idle"
        self.frame_index = 0
        self.frame_elapsed_ms = 0
        self._guard_held = False

    def set_state(self, state: str) -> None:
        if state not in self.clips:
            raise ValueError(f"Unknown character state: {state}")
        if state == self.state and state in ONE_SHOT_STATES:
            return
        self.state = state
        self.frame_index = 0
        self.frame_elapsed_ms = 0

    def play_action(self, state: str) -> bool:
        if state not in self.clips:
            return False
        if self.state in ONE_SHOT_STATES:
            return False
        self.set_state(state)
        return True

    def handle_gesture_event(self, event: GestureEvent) -> bool:
        if event.event_type is GestureEventType.RELEASED:
            if event.gesture is Gesture.GUARD:
                self._guard_held = False
                if self.state == "guard":
                    self.set_state("idle")
                    return True
            return False

        if event.gesture is Gesture.GUARD:
            if "guard" not in self.clips:
                return False
            self._guard_held = True
            if self.state in ONE_SHOT_STATES:
                return False
            self.set_state("guard")
            return True
        if not event.action_triggered:
            return False

        action = GESTURE_TO_ACTION.get(event.gesture)
        return self.play_action(action) if action is not None else False

    def advance(self, elapsed_ms: int) -> None:
        if elapsed_ms < 0:
            raise ValueError("Elapsed time cannot be negative.")
        clip = self.clips[self.state]
        if len(clip.frames) == 1:
            if self.state == "evade":
                self.frame_elapsed_ms += elapsed_ms
                if self.frame_elapsed_ms >= self.evade_duration_ms:
                    self.set_state("idle")
            return

        self.frame_elapsed_ms += elapsed_ms
        while self.frame_elapsed_ms >= clip.durations_ms[self.frame_index]:
            self.frame_elapsed_ms -= clip.durations_ms[self.frame_index]
            if self.frame_index + 1 < len(clip.frames):
                self.frame_index += 1
            elif self.state == "idle":
                self.frame_index = 0
            elif self.state in ONE_SHOT_STATES:
                # One-shot attacks return to idle, or resume a held Guard pose.
                next_state = (
                    "guard"
                    if self._guard_held and "guard" in self.clips
                    else "idle"
                )
                self.set_state(next_state)
                return
            else:
                self.frame_elapsed_ms = 0
                return

    @property
    def current_frame(self) -> pygame.Surface:
        return self.clips[self.state].frames[self.frame_index]
