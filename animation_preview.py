"""Keyboard and mouse Pygame preview for both supplied characters."""

from dataclasses import dataclass
import math

import pygame
from PIL import Image

from asset_loader import (
    AnimationFrame,
    load_character_a_clips,
    load_character_b_clips,
)


WINDOW_SIZE = (1100, 760)
CHARACTER_HEIGHT = 400
STATE_SCALE_FACTORS = {"move": 0.87}
CHARACTER_A_SCALE_FACTORS = {
    **STATE_SCALE_FACTORS,
    "guard": 1.2,
    "skill1": 1.5,
    "skill3": 1.5,
}
CANVAS_PADDING = (24, 0)
FLOOR_Y = 635
BUTTON_TOP = 670
BUTTON_WIDTH = 120
BUTTON_HEIGHT = 34
BUTTON_GAP = 12
FLIP_BUTTON = pygame.Rect(WINDOW_SIZE[0] - 150, 82, 126, BUTTON_HEIGHT)
CHARACTER_BUTTON = pygame.Rect(WINDOW_SIZE[0] - 150, 20, 126, BUTTON_HEIGHT)

KEY_TO_STATE = {
    pygame.K_1: "idle",
    pygame.K_2: "skill1",
    pygame.K_3: "skill2",
    pygame.K_4: "skill3",
    pygame.K_g: "guard",
    pygame.K_e: "evade",
    pygame.K_m: "move",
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
BUTTON_STATES = ("idle", "skill1", "skill2", "skill3", "guard", "evade", "move")
ONE_SHOT_STATES = {"skill1", "skill2", "skill3", "evade"}


@dataclass(frozen=True)
class CachedClip:
    frames: tuple[pygame.Surface, ...]
    durations_ms: tuple[int, ...]


def _visible_bounds(images: tuple[Image.Image, ...]) -> tuple[int, int, int, int]:
    bounds = [image.getchannel("A").getbbox() for image in images]
    visible_bounds = [box for box in bounds if box is not None]
    if not visible_bounds:
        raise ValueError("Animation clip has no visible pixels.")

    return (
        min(box[0] for box in visible_bounds),
        min(box[1] for box in visible_bounds),
        max(box[2] for box in visible_bounds),
        max(box[3] for box in visible_bounds),
    )


class CharacterRenderer:
    def __init__(
        self,
        clips: dict[str, tuple[AnimationFrame, ...]],
        character_height: int = CHARACTER_HEIGHT,
        state_offsets: dict[str, tuple[int, int]] | None = None,
        canvas_padding: tuple[int, int] = CANVAS_PADDING,
        state_scales: dict[str, float] | None = None,
    ) -> None:
        if character_height <= 0:
            raise ValueError("Character height must be greater than zero.")
        if any(padding < 0 for padding in canvas_padding):
            raise ValueError("Canvas padding cannot be negative.")

        offsets = state_offsets or {}
        unknown_states = offsets.keys() - clips.keys()
        if unknown_states:
            raise ValueError(f"Offsets specified for unknown states: {sorted(unknown_states)}")
        scales = state_scales or {}
        unknown_states = scales.keys() - clips.keys()
        if unknown_states:
            raise ValueError(f"Scales specified for unknown states: {sorted(unknown_states)}")
        invalid_scales = {
            name: scale
            for name, scale in scales.items()
            if not math.isfinite(scale) or scale <= 0
        }
        if invalid_scales:
            raise ValueError(f"State scale factors must be positive finite numbers: {invalid_scales}")

        self.character_height = character_height
        self.state_offsets = {
            name: offsets.get(name, (0, 0))
            for name in clips
        }
        self.state_scales = {
            name: scales.get(name, 1.0)
            for name in clips
        }
        prepared = {}
        for name, frames in clips.items():
            crop_box = _visible_bounds(tuple(frame.image for frame in frames))
            source_width = crop_box[2] - crop_box[0]
            source_height = crop_box[3] - crop_box[1]
            scaled_height = max(1, round(character_height * self.state_scales[name]))
            scaled_width = max(1, round(source_width * scaled_height / source_height))
            prepared[name] = (frames, crop_box, scaled_width, scaled_height)

        self.top_padding = max(
            canvas_padding[0],
            max(
                (
                    max(0, scaled_height - character_height + self.state_offsets[name][1])
                    for name, (_, _, _, scaled_height) in prepared.items()
                ),
                default=0,
            ),
        )
        self.bottom_padding = max(
            canvas_padding[1],
            max((max(0, -offset[1]) for offset in self.state_offsets.values()), default=0),
        )
        self.canvas_size = (
            max(
                scaled_width + 2 * abs(self.state_offsets[name][0])
                for name, (_, _, scaled_width, _) in prepared.items()
            ),
            character_height + self.top_padding + self.bottom_padding,
        )
        self.clips = {
            name: self._render_clip(
                frames,
                crop_box,
                scaled_width,
                scaled_height,
                self.state_offsets[name],
            )
            for name, (frames, crop_box, scaled_width, scaled_height) in prepared.items()
        }

    def _render_clip(
        self,
        frames: tuple[AnimationFrame, ...],
        crop_box: tuple[int, int, int, int],
        scaled_width: int,
        scaled_height: int,
        offset: tuple[int, int],
    ) -> CachedClip:
        surfaces = []
        for frame in frames:
            cropped = frame.image.crop(crop_box)
            scaled = cropped.resize(
                (scaled_width, scaled_height),
                Image.Resampling.LANCZOS,
            )
            canvas = Image.new("RGBA", self.canvas_size, (0, 0, 0, 0))
            x = (self.canvas_size[0] - scaled_width) // 2 + offset[0]
            y = self.top_padding + self.character_height - scaled_height - offset[1]
            canvas.alpha_composite(scaled, (x, y))
            surfaces.append(
                pygame.image.frombytes(canvas.tobytes(), canvas.size, "RGBA")
            )

        return CachedClip(
            frames=tuple(surfaces),
            durations_ms=tuple(frame.duration_ms for frame in frames),
        )


class AnimationPreview:
    def __init__(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 28)
        self.small_font = pygame.font.Font(None, 22)
        self.character = "A"
        self.renderer = self._load_character(self.character)
        self.clips = self.renderer.clips
        self.control_buttons = self._create_control_buttons()
        self.state = "idle"
        self.frame_index = 0
        self.frame_elapsed_ms = 0
        self.flipped = False
        self.running = True
        self._update_title()

    def _load_character(self, character: str) -> CharacterRenderer:
        if character == "A":
            clips = load_character_a_clips()
            state_scales = CHARACTER_A_SCALE_FACTORS
        else:
            clips = load_character_b_clips()
            state_scales = STATE_SCALE_FACTORS
        return CharacterRenderer(clips, state_scales=state_scales)

    def _update_title(self) -> None:
        pygame.display.set_caption(f"Limbus Gesture Arena - Character {self.character} Preview")

    def _create_control_buttons(self) -> tuple[tuple[pygame.Rect, str], ...]:
        available_states = tuple(state for state in BUTTON_STATES if state in self.clips)
        total_width = len(available_states) * BUTTON_WIDTH + (len(available_states) - 1) * BUTTON_GAP
        start_x = (WINDOW_SIZE[0] - total_width) // 2
        return tuple(
            (
                pygame.Rect(
                    start_x + index * (BUTTON_WIDTH + BUTTON_GAP),
                    BUTTON_TOP,
                    BUTTON_WIDTH,
                    BUTTON_HEIGHT,
                ),
                state,
            )
            for index, state in enumerate(available_states)
        )

    def _toggle_character(self) -> None:
        self.character = "B" if self.character == "A" else "A"
        self.renderer = self._load_character(self.character)
        self.clips = self.renderer.clips
        self.state = "idle"
        self.frame_index = 0
        self.frame_elapsed_ms = 0
        self.control_buttons = self._create_control_buttons()
        self._update_title()

    def _set_state(self, state: str) -> None:
        if state == self.state and state in ONE_SHOT_STATES:
            return
        self.state = state
        self.frame_index = 0
        self.frame_elapsed_ms = 0

    def _handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_f:
                self.flipped = not self.flipped
            elif event.key == pygame.K_c:
                self._toggle_character()
            elif event.key in KEY_TO_STATE:
                state = KEY_TO_STATE[event.key]
                if state in self.clips:
                    self._set_state(state)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if CHARACTER_BUTTON.collidepoint(event.pos):
                self._toggle_character()
            elif FLIP_BUTTON.collidepoint(event.pos):
                self.flipped = not self.flipped
            else:
                for button, state in self.control_buttons:
                    if button.collidepoint(event.pos):
                        self._set_state(state)
                        break

    def _advance_animation(self, elapsed_ms: int) -> None:
        clip = self.clips[self.state]
        if len(clip.frames) == 1:
            if self.state == "evade":
                self.frame_elapsed_ms += elapsed_ms
                if self.frame_elapsed_ms >= 600:
                    self._set_state("idle")
            return

        self.frame_elapsed_ms += elapsed_ms
        while self.frame_elapsed_ms >= clip.durations_ms[self.frame_index]:
            self.frame_elapsed_ms -= clip.durations_ms[self.frame_index]
            if self.frame_index + 1 < len(clip.frames):
                self.frame_index += 1
            elif self.state == "idle":
                self.frame_index = 0
            elif self.state in ONE_SHOT_STATES:
                self._set_state("idle")
                return
            else:
                self.frame_elapsed_ms = 0
                return

    def _draw_text(self, text: str, position: tuple[int, int], font: pygame.font.Font) -> None:
        self.screen.blit(font.render(text, True, (225, 229, 232)), position)

    def _display_sprite(self) -> pygame.Surface:
        sprite = self.clips[self.state].frames[self.frame_index]
        if self.flipped:
            return pygame.transform.flip(sprite, True, False)
        return sprite

    def _draw(self) -> None:
        self.screen.fill((23, 27, 33))
        pygame.draw.line(self.screen, (77, 84, 92), (0, FLOOR_Y), (WINDOW_SIZE[0], FLOOR_Y), 2)

        sprite = self._display_sprite()
        self.screen.blit(
            sprite,
            sprite.get_rect(
                midbottom=(
                    WINDOW_SIZE[0] // 2,
                    FLOOR_Y + self.renderer.bottom_padding,
                )
            ),
        )

        self._draw_text(f"Character {self.character} - Animation Debug Preview", (24, 20), self.font)
        self._draw_text(f"State: {STATE_LABELS[self.state]}", (24, 56), self.font)
        facing = "Flipped" if self.flipped else "Normal"
        self._draw_text(f"Facing: {facing}", (24, 87), self.small_font)
        flip_color = (106, 77, 48) if self.flipped else (48, 55, 64)
        pygame.draw.rect(self.screen, flip_color, FLIP_BUTTON, border_radius=5)
        pygame.draw.rect(self.screen, (125, 135, 145), FLIP_BUTTON, width=1, border_radius=5)
        flip_text = self.small_font.render("Flip [F]", True, (242, 242, 242))
        self.screen.blit(flip_text, flip_text.get_rect(center=FLIP_BUTTON.center))
        pygame.draw.rect(self.screen, (48, 55, 64), CHARACTER_BUTTON, border_radius=5)
        pygame.draw.rect(self.screen, (125, 135, 145), CHARACTER_BUTTON, width=1, border_radius=5)
        character_text = self.small_font.render("Switch [C]", True, (242, 242, 242))
        self.screen.blit(character_text, character_text.get_rect(center=CHARACTER_BUTTON.center))
        asset_type = "PNG image" if self.state in {"guard", "evade", "move"} else "GIF animation"
        self._draw_text(f"Asset: {asset_type}", (24, 112), self.small_font)
        for button, state in self.control_buttons:
            active = state == self.state
            color = (106, 77, 48) if active else (48, 55, 64)
            pygame.draw.rect(self.screen, color, button, border_radius=5)
            pygame.draw.rect(self.screen, (125, 135, 145), button, width=1, border_radius=5)
            label = f"{STATE_LABELS[state]} [{self._key_label(state)}]"
            text = self.small_font.render(label, True, (242, 242, 242))
            self.screen.blit(text, text.get_rect(center=button.center))
        self._draw_text(
            "Click actions or use keys   C Switch   F Flip   Esc Quit",
            (24, WINDOW_SIZE[1] - 32),
            self.small_font,
        )
        pygame.display.flip()

    @staticmethod
    def _key_label(state: str) -> str:
        for key, mapped_state in KEY_TO_STATE.items():
            if mapped_state == state:
                return pygame.key.name(key).upper()
        return ""

    def run(self) -> None:
        while self.running:
            elapsed_ms = self.clock.tick(60)
            for event in pygame.event.get():
                self._handle_event(event)
            self._advance_animation(elapsed_ms)
            self._draw()
        pygame.quit()


def main() -> None:
    AnimationPreview().run()
