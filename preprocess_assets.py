"""Normalize each character image asset to a target visible-content height."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ASSET_ROOT = PROJECT_ROOT / "assets" / "characters"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "preprocessed_assets"
PREVIEW_NAME = "preprocessing_preview.png"
PREVIEW_SCALE = 0.35
PREVIEW_LABEL_WIDTH = 260
PREVIEW_GUTTER = 28
PREVIEW_ROW_MIN_HEIGHT = 180
PREVIEW_ROW_PADDING = 32
BODY_OPENING_KERNELS = {
    "character_a": 17,
    "character_b": 21,
}


@dataclass(frozen=True)
class ProcessedAsset:
    source_path: Path
    output_path: Path
    preview_image: Image.Image
    preview_ground_y: int
    character_scale: float
    source_bounds: tuple[int, int, int, int]
    source_animation_bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class CharacterResult:
    name: str
    assets: tuple[ProcessedAsset, ...]


def _image_paths(directory: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".gif"}
        )
    )


def _union_alpha_bounds(image: Image.Image) -> tuple[int, int, int, int]:
    bounds = None
    frame_count = getattr(image, "n_frames", 1)
    for frame_index in range(frame_count):
        image.seek(frame_index)
        frame_bounds = image.convert("RGBA").getchannel("A").getbbox()
        if frame_bounds is None:
            continue
        if bounds is None:
            bounds = frame_bounds
        else:
            bounds = (
                min(bounds[0], frame_bounds[0]),
                min(bounds[1], frame_bounds[1]),
                max(bounds[2], frame_bounds[2]),
                max(bounds[3], frame_bounds[3]),
            )

    if bounds is None:
        raise ValueError(f"Image contains no non-transparent pixels: {image.filename}")
    return bounds


def _person_bounds(frame: Image.Image, character_name: str) -> tuple[int, int, int, int]:
    alpha = frame.convert("RGBA").getchannel("A")
    thresholded = alpha.point(lambda value: 255 if value >= 32 else 0)
    kernel_size = BODY_OPENING_KERNELS.get(character_name.lower(), 5)
    # Morphological opening removes small detached effect pixels when measuring
    # body height, without changing the original alpha used in the output.
    opened = thresholded.filter(
        ImageFilter.MinFilter(kernel_size)
    ).filter(ImageFilter.MaxFilter(kernel_size))
    bounds = opened.getbbox()
    if bounds is None:
        bounds = thresholded.getbbox()
    if bounds is None:
        raise ValueError(f"Image contains no visible character pixels: {frame.filename}")
    return bounds


def _idle_reference(paths: tuple[Path, ...]) -> Path:
    candidates = [
        path
        for path in paths
        if path.name.lower().endswith("_idle_animation.gif")
    ]
    if not candidates:
        raise FileNotFoundError("Expected an *_Idle_Animation.gif scale reference.")
    return next(
        (path for path in candidates if "_gaze_" in path.name.lower()),
        candidates[0],
    )


def _idle_scale(
    paths: tuple[Path, ...],
    character_name: str,
    target_height: int,
) -> float:
    # Use one idle-body reference per character so skills and defensive sprites
    # share a stable character scale despite different animation extents.
    reference_path = _idle_reference(paths)
    with Image.open(reference_path) as image:
        image.seek(0)
        first_frame = image.convert("RGBA")
        body_bounds = _person_bounds(first_frame, character_name)
    body_height = body_bounds[3] - body_bounds[1]
    return target_height / body_height


def _resized_frame(
    frame: Image.Image,
    bounds: tuple[int, int, int, int],
    scale: float,
) -> Image.Image:
    cropped = frame.convert("RGBA").crop(bounds)
    size = (
        max(1, round(cropped.width * scale)),
        max(1, round(cropped.height * scale)),
    )
    return cropped.resize(size, Image.Resampling.LANCZOS)


def _process_png(
    source_path: Path,
    output_path: Path,
    target_height: int,
    character_name: str,
    scale_override: float | None = None,
) -> ProcessedAsset:
    with Image.open(source_path) as source:
        rgba = source.convert("RGBA")
        animation_bounds = rgba.getchannel("A").getbbox()
        if animation_bounds is None:
            raise ValueError(f"Image contains no non-transparent pixels: {source_path}")
        person_bounds = _person_bounds(rgba, character_name)
        source_height = person_bounds[3] - person_bounds[1]
        scale = scale_override or target_height / source_height
        processed = _resized_frame(rgba, animation_bounds, scale)
    preview_bounds = processed.getchannel("A").getbbox()
    if preview_bounds is None:
        raise ValueError(f"Processed image contains no visible pixels: {source_path}")
    preview = processed.crop(preview_bounds)
    preview_ground_y = (
        round((person_bounds[3] - animation_bounds[1]) * scale) - preview_bounds[1]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.save(output_path, format="PNG", optimize=True)
    return ProcessedAsset(
        source_path,
        output_path,
        preview,
        preview_ground_y,
        scale,
        person_bounds,
        animation_bounds,
    )


def _process_gif(
    source_path: Path,
    output_path: Path,
    target_height: int,
    character_name: str,
    scale_override: float | None = None,
) -> ProcessedAsset:
    with Image.open(source_path) as source:
        animation_bounds = _union_alpha_bounds(source)
        source.seek(0)
        first_frame = source.convert("RGBA").copy()
        person_bounds = _person_bounds(first_frame, character_name)
        source_height = person_bounds[3] - person_bounds[1]
        scale = scale_override or target_height / source_height
        frame_count = source.n_frames
        loop = source.info.get("loop", 0)
        frames = []
        durations = []
        for frame_index in range(frame_count):
            source.seek(frame_index)
            frame = source.convert("RGBA").copy()
            frames.append(_resized_frame(frame, animation_bounds, scale))
            durations.append(max(10, int(source.info.get("duration", 100))))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=loop,
        disposal=2,
        optimize=False,
    )
    preview_frame = frames[0]
    preview_bounds = preview_frame.getchannel("A").getbbox()
    if preview_bounds is None:
        raise ValueError(f"Selected preview frame contains no visible pixels: {source_path}")
    preview_ground_y = (
        round((person_bounds[3] - animation_bounds[1]) * scale) - preview_bounds[1]
    )
    return ProcessedAsset(
        source_path,
        output_path,
        preview_frame.crop(preview_bounds),
        preview_ground_y,
        scale,
        person_bounds,
        animation_bounds,
    )


def _load_existing_result(
    character_directory: Path,
    output_root: Path,
    target_height: int,
) -> CharacterResult | None:
    paths = _image_paths(character_directory)
    existing_paths = tuple(
        (source_path, output_root / character_directory.name / source_path.name)
        for source_path in paths
    )
    if not paths or any(not output_path.is_file() for _, output_path in existing_paths):
        return None

    scale = _idle_scale(paths, character_directory.name, target_height)
    assets = []
    for source_path, output_path in existing_paths:
        with Image.open(source_path) as source:
            if source_path.suffix.lower() == ".gif":
                animation_bounds = _union_alpha_bounds(source)
                source.seek(0)
                person_bounds = _person_bounds(
                    source.convert("RGBA"),
                    character_directory.name,
                )
            else:
                rgba = source.convert("RGBA")
                animation_bounds = rgba.getchannel("A").getbbox()
                if animation_bounds is None:
                    raise ValueError(f"Image contains no visible pixels: {source_path}")
                person_bounds = _person_bounds(rgba, character_directory.name)
        with Image.open(output_path) as processed:
            if output_path.suffix.lower() == ".gif":
                processed.seek(0)
            preview_frame = processed.convert("RGBA").copy()
        preview_bounds = preview_frame.getchannel("A").getbbox()
        if preview_bounds is None:
            raise ValueError(f"Processed asset contains no visible pixels: {output_path}")
        preview_ground_y = (
            round((person_bounds[3] - animation_bounds[1]) * scale) - preview_bounds[1]
        )
        assets.append(
            ProcessedAsset(
                source_path=source_path,
                output_path=output_path,
                preview_image=preview_frame.crop(preview_bounds),
                preview_ground_y=preview_ground_y,
                character_scale=scale,
                source_bounds=person_bounds,
                source_animation_bounds=animation_bounds,
            )
        )
    return CharacterResult(character_directory.name, tuple(assets))


def _preview_label(path: Path) -> str:
    normalized_name = path.stem.lower()
    labels = (
        ("_gaze_idle_animation", "Idle (Gaze)"),
        ("_idle_animation", "Idle"),
        ("_gaze_evade_sprite", "Evade (Gaze)"),
        ("_evade_sprite", "Evade"),
        ("_gaze_guard_sprite", "Guard (Gaze)"),
        ("_guard_sprite", "Guard"),
        ("_gaze_hurt_sprite", "Hurt (Gaze)"),
        ("_hurt_sprite", "Hurt"),
        ("_gaze_moving_sprite", "Move (Gaze)"),
        ("_moving_sprite", "Move"),
        ("_skill_3-2", "Skill 3 (alt)"),
        ("_skill_1", "Skill 1"),
        ("_skill_2", "Skill 2"),
        ("_skill_3", "Skill 3"),
    )
    for suffix, label in labels:
        if normalized_name.endswith(suffix):
            return label
    label = path.stem.encode("unicode_escape").decode("ascii")
    return label if len(label) <= 38 else f"{label[:35]}..."


def _make_preview(
    results: tuple[CharacterResult, ...],
    destination: Path,
    target_height: int,
) -> None:
    font = ImageFont.load_default()
    panels = []
    for result in results:
        entries = []
        panel_width = PREVIEW_LABEL_WIDTH
        total_height = 54
        for asset in result.assets:
            image = asset.preview_image
            preview_size = (
                max(1, round(image.width * PREVIEW_SCALE)),
                max(1, round(image.height * PREVIEW_SCALE)),
            )
            preview = image.resize(preview_size, Image.Resampling.LANCZOS)
            row_height = max(
                PREVIEW_ROW_MIN_HEIGHT,
                preview.height + PREVIEW_ROW_PADDING,
            )
            entries.append((asset, preview, row_height))
            panel_width = max(panel_width, PREVIEW_LABEL_WIDTH + preview.width)
            total_height += row_height
        panels.append((result, entries, panel_width, total_height))

    preview_width = sum(panel[2] for panel in panels)
    preview_width += PREVIEW_GUTTER * (len(panels) + 1)
    preview_height = max(panel[3] for panel in panels) + 20
    canvas = Image.new("RGB", (preview_width, preview_height), (24, 28, 34))
    draw = ImageDraw.Draw(canvas)

    panel_x = PREVIEW_GUTTER
    for result, entries, panel_width, _ in panels:
        draw.text(
            (panel_x, 12),
            f"{result.name} | body target: {target_height}px",
            font=font,
            fill=(245, 220, 160),
        )
        y = 44
        for asset, sprite, row_height in entries:
            card = (panel_x, y, panel_x + panel_width - 8, y + row_height)
            draw.rounded_rectangle(card, radius=5, fill=(42, 48, 57))
            baseline_y = y + row_height - 18
            draw.line(
                (panel_x + 8, baseline_y, panel_x + panel_width - 16, baseline_y),
                fill=(110, 125, 140),
                width=1,
            )
            draw.text(
                (panel_x + 10, y + 10),
                (
                    f"{_preview_label(asset.source_path)} | "
                    f"body {asset.source_bounds[3] - asset.source_bounds[1]}px | "
                    f"x{asset.character_scale:.3f}"
                ),
                font=font,
                fill=(225, 230, 235),
            )
            sprite_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            sprite_x = panel_x + PREVIEW_LABEL_WIDTH + (panel_width - PREVIEW_LABEL_WIDTH - sprite.width) // 2
            sprite_y = baseline_y - round(asset.preview_ground_y * PREVIEW_SCALE)
            sprite_layer.alpha_composite(sprite, (sprite_x, sprite_y))
            canvas = Image.alpha_composite(canvas.convert("RGBA"), sprite_layer).convert("RGB")
            draw = ImageDraw.Draw(canvas)
            y += row_height
        panel_x += panel_width + PREVIEW_GUTTER

    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="PNG", optimize=True)


def preprocess_assets(
    asset_root: Path = DEFAULT_ASSET_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    target_height: int = 400,
    character_names: set[str] | None = None,
) -> tuple[CharacterResult, ...]:
    if target_height <= 0:
        raise ValueError("Target character height must be greater than zero.")
    if not asset_root.is_dir():
        raise FileNotFoundError(f"Asset directory does not exist: {asset_root}")
    asset_root_resolved = asset_root.resolve()
    output_root_resolved = output_root.resolve()
    try:
        common_path = os.path.commonpath((asset_root_resolved, output_root_resolved))
    except ValueError:
        common_path = None
    if common_path in {str(asset_root_resolved), str(output_root_resolved)}:
        raise ValueError("Output directory must not overlap the original asset directory.")

    character_directories = sorted(path for path in asset_root.iterdir() if path.is_dir())
    available_names = {directory.name for directory in character_directories}
    if character_names is not None:
        unknown_names = character_names - available_names
        if unknown_names:
            raise ValueError(f"Unknown character directories: {sorted(unknown_names)}")

    results = []
    for character_directory in character_directories:
        paths = _image_paths(character_directory)
        if not paths:
            continue

        if character_names is not None and character_directory.name not in character_names:
            existing_result = _load_existing_result(
                character_directory,
                output_root,
                target_height,
            )
            if existing_result is not None:
                results.append(existing_result)
            continue

        scale_override = _idle_scale(
            paths,
            character_directory.name,
            target_height,
        )

        processed_assets = []
        for source_path in paths:
            output_path = output_root / character_directory.name / source_path.name
            if source_path.suffix.lower() == ".gif":
                processed = _process_gif(
                    source_path,
                    output_path,
                    target_height,
                    character_directory.name,
                    scale_override,
                )
            else:
                processed = _process_png(
                    source_path,
                    output_path,
                    target_height,
                    character_directory.name,
                    scale_override,
                )
            processed_assets.append(processed)

        output_directory = output_root / character_directory.name
        expected_names = {path.name for path in paths}
        for output_path in output_directory.iterdir():
            if (
                output_path.is_file()
                and output_path.suffix.lower() in {".png", ".gif"}
                and output_path.name not in expected_names
            ):
                output_path.unlink()

        results.append(
            CharacterResult(
                name=character_directory.name,
                assets=tuple(processed_assets),
            )
        )

    if not results:
        raise FileNotFoundError(f"No character image assets found in {asset_root}")

    result_tuple = tuple(results)
    _make_preview(result_tuple, output_root / PREVIEW_NAME, target_height)
    return result_tuple


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--target-height", type=int, default=400)
    parser.add_argument(
        "--characters",
        nargs="+",
        help="Only reprocess these character directories; other existing outputs are reused in the preview.",
    )
    args = parser.parse_args()

    results = preprocess_assets(
        asset_root=args.asset_root,
        output_root=args.output_root,
        target_height=args.target_height,
        character_names=set(args.characters) if args.characters else None,
    )
    for result in results:
        print(f"{result.name}: assets={len(result.assets)}")
        for asset in result.assets:
            person_height = asset.source_bounds[3] - asset.source_bounds[1]
            animation_height = (
                asset.source_animation_bounds[3] - asset.source_animation_bounds[1]
            )
            print(
                f"  {asset.source_path.name}: first/body height={person_height}px, "
                f"animation bounds={animation_height}px, scale={asset.character_scale:.6f}"
            )
    print(f"Processed images and preview saved to: {args.output_root.resolve()}")
    print(f"Preview: {(args.output_root / PREVIEW_NAME).resolve()}")


if __name__ == "__main__":
    main()
