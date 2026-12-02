"""Image loading and inspection helpers for the supplied character assets."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


PREPROCESSED_ASSET_ROOT = Path(__file__).resolve().parent / "preprocessed_assets"


@dataclass(frozen=True)
class AnimationFrame:
    image: Image.Image
    duration_ms: int


@dataclass(frozen=True)
class AssetInfo:
    path: Path
    image_format: str
    size: tuple[int, int]
    frame_count: int
    durations_ms: tuple[int, ...]
    has_transparency: bool


def load_gif_frames(path: Path) -> tuple[AnimationFrame, ...]:
    """Decode a GIF into composited RGBA frames with each frame's delay."""
    frames = []
    with Image.open(path) as image:
        for index in range(image.n_frames):
            image.seek(index)
            duration_ms = int(image.info.get("duration", 100))
            frames.append(
                AnimationFrame(
                    image=image.convert("RGBA").copy(),
                    duration_ms=max(10, duration_ms),
                )
            )
    return tuple(frames)


def load_static_image(path: Path) -> Image.Image:
    """Load a static image as RGBA so transparent pixels are retained."""
    with Image.open(path) as image:
        return image.convert("RGBA").copy()


def inspect_asset(path: Path) -> AssetInfo:
    """Decode an image and report its dimensions, timing, and transparency."""
    durations_ms = []
    has_transparency = False

    with Image.open(path) as image:
        image_format = image.format or path.suffix.lstrip(".").upper()
        size = image.size
        frame_count = getattr(image, "n_frames", 1)

        for index in range(frame_count):
            image.seek(index)
            frame = image.convert("RGBA")
            durations_ms.append(int(image.info.get("duration", 0)))
            if frame.getchannel("A").getextrema()[0] < 255:
                has_transparency = True

    return AssetInfo(
        path=path,
        image_format=image_format,
        size=size,
        frame_count=frame_count,
        durations_ms=tuple(durations_ms),
        has_transparency=has_transparency,
    )


def find_asset(directory: Path, suffix: str) -> Path:
    """Find exactly one asset by its filename suffix."""
    matches = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.name.endswith(suffix)
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one asset ending in {suffix!r} in {directory}; "
            f"found {len(matches)}."
        )
    return matches[0]


def load_character_a_clips(
    directory: Path | None = None,
) -> dict[str, tuple[AnimationFrame, ...]]:
    """Load the preview clips for character A."""
    if directory is None:
        directory = PREPROCESSED_ASSET_ROOT / "character_a"

    gif_suffixes = {
        "idle": "_Idle_Animation.gif",
        "skill1": "_Skill_1.gif",
        "skill2": "_Skill_2.gif",
        "skill3": "_Skill_3.gif",
    }
    clips = {
        name: load_gif_frames(find_asset(directory, suffix))
        for name, suffix in gif_suffixes.items()
    }

    for name, suffix in (
        ("guard", "_Guard_Sprite.png"),
        ("evade", "_Evade_Sprite.png"),
        ("move", "_Moving_Sprite.png"),
    ):
        image = load_static_image(find_asset(directory, suffix))
        clips[name] = (AnimationFrame(image=image, duration_ms=0),)

    return clips


def load_character_b_clips(
    directory: Path | None = None,
) -> dict[str, tuple[AnimationFrame, ...]]:
    """Load the preview clips for character B from its processed assets."""
    if directory is None:
        directory = PREPROCESSED_ASSET_ROOT / "character_b"

    gif_suffixes = {
        "idle": "_Idle_Animation.gif",
        "skill1": "_Skill_1.gif",
        "skill2": "_Skill_2.gif",
        "skill3": "_Skill_3.gif",
    }
    clips = {
        name: load_gif_frames(find_asset(directory, suffix))
        for name, suffix in gif_suffixes.items()
    }

    for name, suffix in (
        ("guard", "_Guard_Sprite.png"),
        ("evade", "_Evade_Sprite.png"),
        ("move", "_Moving_Sprite.png"),
    ):
        image = load_static_image(find_asset(directory, suffix))
        clips[name] = (AnimationFrame(image=image, duration_ms=0),)

    return clips
