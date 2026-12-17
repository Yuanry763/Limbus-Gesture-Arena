"""Inspect action media and extract a video effect candidate for a GIF."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from asset_loader import AnimationFrame, load_gif_frames


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass(frozen=True)
class ExtractionResult:
    effect_gif: Path
    merged_gif: Path
    report: Path
    action_duration_ms: int
    tail_duration_ms: int
    effect_frame_count: int


def _read_video_info(video_path: Path) -> VideoInfo:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise ValueError(f"Video has invalid FPS or frame count: {video_path}")
    if width <= 0 or height <= 0:
        raise ValueError(f"Video has invalid dimensions: {video_path}")
    return VideoInfo(width, height, fps, frame_count)


def _contact_sheet(
    images: Sequence[Image.Image],
    labels: Sequence[str],
    output_path: Path,
    columns: int = 5,
    cell_size: tuple[int, int] = (240, 180),
) -> None:
    if not images:
        raise ValueError("Cannot create a contact sheet with no images.")
    cell_width, cell_height = cell_size
    rows = math.ceil(len(images) / columns)
    sheet = Image.new("RGB", (columns * cell_width, rows * (cell_height + 24)), (35, 39, 46))
    draw = ImageDraw.Draw(sheet)
    for index, image in enumerate(images):
        x = (index % columns) * cell_width
        y = (index // columns) * (cell_height + 24)
        thumbnail = image.convert("RGBA")
        thumbnail.thumbnail(cell_size, Image.Resampling.LANCZOS)
        background = Image.new("RGBA", cell_size, (55, 59, 67, 255))
        background.alpha_composite(
            thumbnail,
            ((cell_width - thumbnail.width) // 2, (cell_height - thumbnail.height) // 2),
        )
        sheet.paste(background.convert("RGB"), (x, y))
        draw.text((x + 8, y + cell_height + 4), labels[index], fill=(245, 245, 245))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def _gif_contact_sheet(
    frames: tuple[AnimationFrame, ...],
    output_path: Path,
) -> None:
    _contact_sheet(
        [frame.image for frame in frames],
        [
            f"Frame {index} | {frame.duration_ms} ms"
            for index, frame in enumerate(frames)
        ],
        output_path,
    )


def _video_contact_sheet(
    video_path: Path,
    info: VideoInfo,
    output_path: Path,
    sample_count: int = 12,
) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {video_path}")

    images = []
    labels = []
    try:
        for sample_index in range(sample_count):
            timestamp = (
                0.0
                if sample_count == 1
                else (info.duration_seconds - 1 / info.fps)
                * sample_index
                / (sample_count - 1)
            )
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            success, frame = capture.read()
            if not success or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(rgb))
            labels.append(f"{timestamp:.2f} s")
    finally:
        capture.release()

    if not images:
        raise ValueError(f"No video frames could be read from {video_path}")
    _contact_sheet(images, labels, output_path)


def inspect_media(
    gif_path: Path,
    video_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    gif_frames = load_gif_frames(gif_path)
    video = _read_video_info(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    gif_sheet = output_dir / "gif_contact_sheet.png"
    video_sheet = output_dir / "video_contact_sheet.png"
    _gif_contact_sheet(gif_frames, gif_sheet)
    _video_contact_sheet(video_path, video, video_sheet)

    report: dict[str, object] = {
        "gif": {
            "path": str(gif_path.resolve()),
            "width": gif_frames[0].image.width,
            "height": gif_frames[0].image.height,
            "frame_count": len(gif_frames),
            "duration_ms": sum(frame.duration_ms for frame in gif_frames),
            "frame_durations_ms": [frame.duration_ms for frame in gif_frames],
            "contact_sheet": str(gif_sheet.resolve()),
        },
        "video": {
            **asdict(video),
            "duration_seconds": video.duration_seconds,
            "contact_sheet": str(video_sheet.resolve()),
        },
    }
    return report


def _parse_box(
    box: tuple[int, int, int, int] | None,
    image_size: tuple[int, int],
    name: str,
) -> tuple[int, int, int, int]:
    if box is None:
        return (0, 0, image_size[0], image_size[1])
    x, y, width, height = box
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"{name} must have non-negative origin and positive size.")
    if x + width > image_size[0] or y + height > image_size[1]:
        raise ValueError(f"{name} extends outside the {image_size[0]}x{image_size[1]} image.")
    return box


def extract_effect_layer(
    frame_bgr: np.ndarray,
    baseline_bgr: np.ndarray,
    source_box: tuple[int, int, int, int],
    difference_threshold: int = 28,
    saturation_threshold: int = 45,
    minimum_effect_value: int | None = None,
) -> Image.Image:
    """Make a transparent effect candidate from changes against a pre-action frame."""
    if frame_bgr.shape != baseline_bgr.shape:
        raise ValueError("Video frame and baseline must have matching dimensions.")
    if not 0 <= difference_threshold <= 255:
        raise ValueError("Difference threshold must be between 0 and 255.")
    if not 0 <= saturation_threshold <= 255:
        raise ValueError("Saturation threshold must be between 0 and 255.")
    if minimum_effect_value is not None and not 0 <= minimum_effect_value <= 255:
        raise ValueError("Minimum effect value must be between 0 and 255.")

    x, y, width, height = _parse_box(
        source_box,
        (frame_bgr.shape[1], frame_bgr.shape[0]),
        "Video ROI",
    )
    # Pixel changes isolate motion from the pre-action background; the color gate
    # then suppresses low-chroma movement while retaining bright effects.
    difference = cv2.absdiff(frame_bgr, baseline_bgr)
    change_mask = np.max(difference, axis=2) >= difference_threshold
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    if minimum_effect_value is None:
        effect_color_mask = (saturation >= saturation_threshold) | (value >= 205)
    else:
        effect_color_mask = (saturation >= saturation_threshold) & (
            value >= minimum_effect_value
        )
    alpha = (change_mask & effect_color_mask).astype(np.uint8) * 255
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

    rgb = cv2.cvtColor(frame_bgr[y:y + height, x:x + width], cv2.COLOR_BGR2RGB)
    rgba = np.dstack((rgb, alpha[y:y + height, x:x + width]))
    return Image.fromarray(rgba, mode="RGBA")


def _place_effect(
    effect: Image.Image,
    canvas_size: tuple[int, int],
    destination_box: tuple[int, int, int, int],
) -> Image.Image:
    x, y, width, height = _parse_box(destination_box, canvas_size, "GIF effect box")
    resized = effect.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    canvas.alpha_composite(resized, (x, y))
    return canvas


def _save_gif(
    frames: Sequence[Image.Image],
    durations_ms: Sequence[int],
    output_path: Path,
) -> None:
    if not frames or len(frames) != len(durations_ms):
        raise ValueError("GIF frames and durations must be non-empty and have equal lengths.")
    if any(duration <= 0 for duration in durations_ms):
        raise ValueError("GIF frame durations must be positive.")
    output_frames = []
    for image in frames:
        quantized = image.convert("RGB").quantize(
            colors=255,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.NONE,
        )
        palette = (quantized.getpalette() or [])[: 255 * 3]
        palette.extend([0] * (255 * 3 - len(palette)))
        palette.extend((0, 0, 0))
        quantized.putpalette(palette)
        indices = bytearray(quantized.tobytes())
        alpha = image.getchannel("A").tobytes()
        for pixel_index, alpha_value in enumerate(alpha):
            if alpha_value < 128:
                indices[pixel_index] = 255
        quantized.frombytes(bytes(indices))
        quantized.info["transparency"] = 255
        output_frames.append(quantized)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frames[0].save(
        output_path,
        save_all=True,
        append_images=output_frames[1:],
        duration=list(durations_ms),
        loop=0,
        disposal=2,
        transparency=255,
        optimize=False,
    )


def _sample_video_effects(
    video_path: Path,
    info: VideoInfo,
    start_seconds: float,
    end_seconds: float,
    tail_pad_seconds: float,
    source_box: tuple[int, int, int, int],
    difference_threshold: int,
    saturation_threshold: int,
    minimum_effect_value: int | None = None,
) -> list[tuple[float, Image.Image]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {video_path}")

    baseline_samples = []
    baseline_start = max(0.0, start_seconds - 0.25)
    baseline_frame_indices = {
        round(float(sample_time) * info.fps)
        for sample_time in np.linspace(baseline_start, start_seconds, num=5)
    }
    # A short median pre-action window reduces transient noise without requiring
    # a separately captured clean background plate.
    start_frame_index = math.ceil(start_seconds * info.fps)
    end_frame_index = math.floor((end_seconds + tail_pad_seconds) * info.fps)

    try:
        samples: list[tuple[float, Image.Image]] = []
        baseline: np.ndarray | None = None
        frame_index = 0
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                break
            if frame_index in baseline_frame_indices:
                baseline_samples.append(frame)
            if frame_index >= start_frame_index:
                if frame_index > end_frame_index:
                    break
                if not baseline_samples:
                    raise ValueError(
                        "Could not read pre-action frames to estimate the background."
                    )
                if baseline is None:
                    baseline = np.median(np.stack(baseline_samples), axis=0).astype(
                        np.uint8
                    )
                timestamp = frame_index / info.fps
                effect = extract_effect_layer(
                    frame,
                    baseline,
                    source_box,
                    difference_threshold=difference_threshold,
                    saturation_threshold=saturation_threshold,
                    minimum_effect_value=minimum_effect_value,
                )
                samples.append((timestamp, effect))
            frame_index += 1
    finally:
        capture.release()

    if not baseline_samples:
        raise ValueError("Could not read pre-action frames to estimate the background.")
    if not samples:
        raise ValueError("No video frames were found in the selected action interval.")
    return samples


def _nearest_effect(
    samples: Sequence[tuple[float, Image.Image]],
    timestamp: float,
) -> Image.Image:
    return min(samples, key=lambda sample: abs(sample[0] - timestamp))[1]


def _video_time_at_gif_time(
    gif_time_ms: float,
    anchors: Sequence[tuple[int, float]],
) -> float | None:
    """Map GIF time to video time by piecewise-linear interpolation of anchors."""
    if gif_time_ms < anchors[0][0] or gif_time_ms > anchors[-1][0]:
        return None
    for (left_gif_ms, left_video_sec), (right_gif_ms, right_video_sec) in zip(
        anchors,
        anchors[1:],
    ):
        if gif_time_ms <= right_gif_ms:
            progress = (gif_time_ms - left_gif_ms) / (right_gif_ms - left_gif_ms)
            return left_video_sec + progress * (right_video_sec - left_video_sec)
    return anchors[-1][1]


def _gif_time_at_video_time(
    video_time_seconds: float,
    anchors: Sequence[tuple[int, float]],
) -> float | None:
    if video_time_seconds < anchors[0][1] or video_time_seconds > anchors[-1][1]:
        return None
    for (left_gif_ms, left_video_sec), (right_gif_ms, right_video_sec) in zip(
        anchors,
        anchors[1:],
    ):
        if video_time_seconds <= right_video_sec:
            progress = (video_time_seconds - left_video_sec) / (
                right_video_sec - left_video_sec
            )
            return left_gif_ms + progress * (right_gif_ms - left_gif_ms)
    return float(anchors[-1][0])


def _gif_frame_index_at_time(
    frames: Sequence[AnimationFrame],
    time_ms: float,
) -> int:
    elapsed_ms = 0
    for index, frame in enumerate(frames):
        elapsed_ms += frame.duration_ms
        if time_ms < elapsed_ms:
            return index
    return len(frames) - 1


def _affine_from_matches(
    source: Image.Image,
    target: AnimationFrame,
    orb: cv2.ORB,
    matcher: cv2.BFMatcher,
) -> tuple[np.ndarray | None, int]:
    source_rgb = np.asarray(source.convert("RGB"))
    target_rgba = np.asarray(target.image.convert("RGBA"))
    source_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    target_gray = cv2.cvtColor(target_rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
    # Restrict target features to visible sprite pixels so transparent canvas
    # regions do not dominate the video-to-GIF match.
    target_mask = np.where(target_rgba[:, :, 3] > 127, 255, 0).astype(np.uint8)
    source_keypoints, source_descriptors = orb.detectAndCompute(source_gray, None)
    target_keypoints, target_descriptors = orb.detectAndCompute(
        target_gray,
        target_mask,
    )
    if source_descriptors is None or target_descriptors is None:
        return None, 0

    matches = matcher.knnMatch(target_descriptors, source_descriptors, k=2)
    good_matches = [
        pair[0]
        for pair in matches
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]
    if len(good_matches) < 4:
        return None, 0

    # RANSAC rejects inconsistent feature pairs; weak matches are left for the
    # temporal interpolation step rather than being used as a bad warp.
    source_points = np.float32(
        [source_keypoints[match.trainIdx].pt for match in good_matches]
    )
    target_points = np.float32(
        [target_keypoints[match.queryIdx].pt for match in good_matches]
    )
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        source_points,
        target_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=8.0,
        maxIters=3000,
        confidence=0.99,
    )
    inlier_count = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if affine is None or inlier_count < 12 or not np.isfinite(affine).all():
        return None, inlier_count
    scale = math.hypot(float(affine[0, 0]), float(affine[1, 0]))
    if not 0.4 <= scale <= 1.8:
        return None, inlier_count
    return affine, inlier_count


def _interpolate_affines(
    samples: Sequence[tuple[float, Image.Image]],
    estimates: Sequence[np.ndarray | None],
) -> list[np.ndarray]:
    valid_indices = [index for index, affine in enumerate(estimates) if affine is not None]
    if not valid_indices:
        raise ValueError("Could not align any video frames to the GIF character.")

    parameters: dict[int, tuple[float, float, float, float]] = {}
    for index in valid_indices:
        affine = estimates[index]
        if affine is None:
            continue
        parameters[index] = (
            math.hypot(float(affine[0, 0]), float(affine[1, 0])),
            math.atan2(float(affine[1, 0]), float(affine[0, 0])),
            float(affine[0, 2]),
            float(affine[1, 2]),
        )

    interpolated = []
    for index, sample in enumerate(samples):
        if index in parameters:
            scale, angle, translate_x, translate_y = parameters[index]
        else:
            # Fast motion and camera cuts can defeat feature matching; interpolate
            # the neighboring valid transforms to keep the overlay continuous.
            before = max((item for item in valid_indices if item < index), default=None)
            after = min((item for item in valid_indices if item > index), default=None)
            if before is None:
                before = after
            if after is None:
                after = before
            if before is None or after is None:
                raise ValueError("Could not interpolate a video alignment transform.")
            if before == after:
                progress = 0.0
            else:
                before_time = samples[before][0]
                after_time = samples[after][0]
                progress = (sample[0] - before_time) / (after_time - before_time)
            before_values = parameters[before]
            after_values = parameters[after]
            scale, angle, translate_x, translate_y = (
                left + progress * (right - left)
                for left, right in zip(before_values, after_values)
            )

        cosine = scale * math.cos(angle)
        sine = scale * math.sin(angle)
        interpolated.append(
            np.asarray(
                [
                    [cosine, -sine, translate_x],
                    [sine, cosine, translate_y],
                ],
                dtype=np.float32,
            )
        )
    return interpolated


def _align_effect_samples(
    samples: Sequence[tuple[float, Image.Image]],
    base_frames: Sequence[AnimationFrame],
    canvas_size: tuple[int, int],
    timeline_anchors: Sequence[tuple[int, float]],
    mirror_video_from_gif_ms: int | None = None,
) -> tuple[list[tuple[float, Image.Image]], int, int]:
    orb = cv2.ORB_create(nfeatures=1500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    estimates: list[np.ndarray | None] = []
    inlier_counts = []
    alignment_samples = []

    for timestamp, layer in samples:
        gif_time_ms = _gif_time_at_video_time(timestamp, timeline_anchors)
        if gif_time_ms is None:
            raise ValueError(f"No GIF timeline anchor covers video time {timestamp:.3f}s.")
        if (
            mirror_video_from_gif_ms is not None
            and gif_time_ms >= mirror_video_from_gif_ms
        ):
            layer = layer.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        alignment_samples.append((timestamp, layer))
        frame_index = _gif_frame_index_at_time(base_frames, gif_time_ms)
        target = base_frames[frame_index]
        affine, inliers = _affine_from_matches(layer, target, orb, matcher)
        estimates.append(affine)
        inlier_counts.append(inliers)

    transforms = _interpolate_affines(alignment_samples, estimates)
    width, height = canvas_size
    aligned_samples = []
    for (timestamp, layer), affine in zip(alignment_samples, transforms):
        warped = cv2.warpAffine(
            np.asarray(layer.convert("RGBA")),
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        aligned_samples.append((timestamp, Image.fromarray(warped, mode="RGBA")))

    successful_count = sum(estimate is not None for estimate in estimates)
    minimum_inliers = min(
        (count for count, estimate in zip(inlier_counts, estimates) if estimate is not None),
        default=0,
    )
    return aligned_samples, successful_count, minimum_inliers


def extract_and_merge(
    gif_path: Path,
    video_path: Path,
    output_dir: Path,
    start_seconds: float,
    end_seconds: float,
    tail_pad_seconds: float = 0.3,
    video_roi: tuple[int, int, int, int] | None = None,
    gif_effect_box: tuple[int, int, int, int] | None = None,
    difference_threshold: int = 28,
    saturation_threshold: int = 45,
    gif_start_ms: int = 0,
    gif_end_ms: int | None = None,
    timeline_anchors: Sequence[tuple[int, float]] | None = None,
    effect_gaps_ms: Sequence[tuple[int, int]] = (),
    mirror_video_from_gif_ms: int | None = None,
    minimum_effect_value: int | None = None,
) -> ExtractionResult:
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("Start time must be finite and non-negative.")
    if not math.isfinite(end_seconds) or end_seconds <= start_seconds:
        raise ValueError("End time must be finite and greater than start time.")
    if not math.isfinite(tail_pad_seconds) or tail_pad_seconds < 0:
        raise ValueError("Tail padding must be finite and non-negative.")
    if minimum_effect_value is not None and not 0 <= minimum_effect_value <= 255:
        raise ValueError("Minimum effect value must be between 0 and 255.")

    base_frames = load_gif_frames(gif_path)
    canvas_size = base_frames[0].image.size
    action_duration_ms = sum(frame.duration_ms for frame in base_frames)
    if gif_end_ms is None:
        gif_end_ms = action_duration_ms
    if gif_start_ms < 0 or gif_end_ms <= gif_start_ms or gif_end_ms > action_duration_ms:
        raise ValueError(
            "GIF action range must be positive and within the GIF's total duration."
        )
    if (
        mirror_video_from_gif_ms is not None
        and not 0 <= mirror_video_from_gif_ms < action_duration_ms
    ):
        raise ValueError("Video mirror start must be within the GIF's duration.")
    video_info = _read_video_info(video_path)
    if end_seconds + tail_pad_seconds > video_info.duration_seconds:
        raise ValueError(
            f"Requested end plus tail ({end_seconds + tail_pad_seconds:.3f}s) "
            f"exceeds video duration ({video_info.duration_seconds:.3f}s)."
        )
    if timeline_anchors is None:
        resolved_anchors = [
            (gif_start_ms, start_seconds),
            (gif_end_ms, end_seconds),
        ]
        if tail_pad_seconds > 0:
            resolved_anchors.append(
                (gif_end_ms + round(tail_pad_seconds * 1000), end_seconds + tail_pad_seconds)
            )
    else:
        resolved_anchors = list(timeline_anchors)
    timeline_anchors = resolved_anchors
    if len(timeline_anchors) < 2:
        raise ValueError("At least two GIF/video timeline anchors are required.")
    if any(
        not math.isfinite(video_time)
        or gif_time < 0
        or (index > 0 and (
            gif_time <= timeline_anchors[index - 1][0]
            or video_time <= timeline_anchors[index - 1][1]
        ))
        for index, (gif_time, video_time) in enumerate(timeline_anchors)
    ):
        raise ValueError("Timeline anchors must be finite and strictly increasing.")
    if (
        timeline_anchors[0][1] < start_seconds
        or timeline_anchors[-1][1] > end_seconds + tail_pad_seconds
        or timeline_anchors[-1][0] > action_duration_ms + round(tail_pad_seconds * 1000)
    ):
        raise ValueError("Timeline anchors must fit within the selected GIF/video intervals.")
    if any(
        gap_start < 0 or gap_end <= gap_start
        for gap_start, gap_end in effect_gaps_ms
    ):
        raise ValueError("Effect gaps must have non-negative starts and positive durations.")

    source_box = _parse_box(
        video_roi,
        (video_info.width, video_info.height),
        "Video ROI",
    )
    if gif_effect_box is None:
        destination_box = (0, 0, canvas_size[0], canvas_size[1])
    else:
        destination_box = _parse_box(gif_effect_box, canvas_size, "GIF effect box")

    samples = _sample_video_effects(
        video_path,
        video_info,
        start_seconds,
        end_seconds,
        tail_pad_seconds,
        source_box,
        difference_threshold,
        saturation_threshold,
        minimum_effect_value,
    )
    aligned_samples, alignment_count, minimum_alignment_inliers = _align_effect_samples(
        samples,
        base_frames,
        canvas_size,
        timeline_anchors,
        mirror_video_from_gif_ms,
    )
    placed_samples = [
        (timestamp, _place_effect(layer, canvas_size, destination_box))
        for timestamp, layer in aligned_samples
    ]

    action_duration_seconds = action_duration_ms / 1000.0
    merged_frames = []
    effect_frames = []
    frame_durations = []
    elapsed_ms = 0
    output_duration_ms = max(action_duration_ms, timeline_anchors[-1][0])
    output_step_ms = 50

    def compose_at(
        base_image: Image.Image,
        gif_time_ms: float,
    ) -> None:
        effect_layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
        if not any(start <= gif_time_ms < end for start, end in effect_gaps_ms):
            video_time = _video_time_at_gif_time(gif_time_ms, timeline_anchors)
            if video_time is not None:
                effect_layer = _nearest_effect(placed_samples, video_time)
        effect_frames.append(effect_layer)
        merged_frames.append(Image.alpha_composite(base_image, effect_layer))

    for base_frame in base_frames:
        frame_offset_ms = 0
        while frame_offset_ms < base_frame.duration_ms:
            segment_duration_ms = min(
                output_step_ms,
                base_frame.duration_ms - frame_offset_ms,
            )
            sample_time_ms = elapsed_ms + frame_offset_ms + segment_duration_ms / 2
            compose_at(base_frame.image.convert("RGBA"), sample_time_ms)
            frame_durations.append(segment_duration_ms)
            frame_offset_ms += segment_duration_ms
        elapsed_ms += base_frame.duration_ms

    extra_tail_ms = max(0, output_duration_ms - action_duration_ms)
    tail_elapsed_ms = action_duration_ms
    while tail_elapsed_ms < output_duration_ms:
        frame_duration = min(output_step_ms, output_duration_ms - tail_elapsed_ms)
        compose_at(
            base_frames[-1].image.convert("RGBA"),
            tail_elapsed_ms + frame_duration / 2,
        )
        frame_durations.append(frame_duration)
        tail_elapsed_ms += frame_duration

    output_dir.mkdir(parents=True, exist_ok=True)
    effect_gif = output_dir / f"{gif_path.stem}_effect_layer.gif"
    merged_gif = output_dir / f"{gif_path.stem}_with_video_effect.gif"
    report_path = output_dir / "extraction_report.json"
    _save_gif(
        effect_frames,
        frame_durations,
        effect_gif,
    )
    _save_gif(merged_frames, frame_durations, merged_gif)

    report = {
        "gif_path": str(gif_path.resolve()),
        "video_path": str(video_path.resolve()),
        "video_info": asdict(video_info),
        "selected_interval_seconds": {
            "start": start_seconds,
            "end": end_seconds,
            "tail_pad": tail_pad_seconds,
        },
        "video_roi": source_box,
        "gif_effect_box": destination_box,
        "difference_threshold": difference_threshold,
        "saturation_threshold": saturation_threshold,
        "minimum_effect_value": minimum_effect_value,
        "gif_duration_seconds": action_duration_seconds,
        "gif_action_range_ms": {
            "start": gif_start_ms,
            "end": gif_end_ms,
        },
        "timeline_anchors": [
            {"gif_ms": gif_time, "video_seconds": video_time}
            for gif_time, video_time in timeline_anchors
        ],
        "effect_gaps_ms": list(effect_gaps_ms),
        "mirror_video_from_gif_ms": mirror_video_from_gif_ms,
        "spatial_alignment": {
            "registered_frame_count": alignment_count,
            "fallback_frame_count": len(samples) - alignment_count,
            "minimum_inliers": minimum_alignment_inliers,
        },
        "effect_frame_count": len(placed_samples),
        "effect_layer_gif": str(effect_gif.resolve()),
        "merged_gif": str(merged_gif.resolve()),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return ExtractionResult(
        effect_gif=effect_gif,
        merged_gif=merged_gif,
        report=report_path,
        action_duration_ms=action_duration_ms,
        tail_duration_ms=extra_tail_ms,
        effect_frame_count=len(placed_samples),
    )


def _parse_box_argument(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    try:
        parts = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Box must use x,y,width,height integers.") from error
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Box must use x,y,width,height integers.")
    return parts


def _parse_timeline_anchor_argument(value: str) -> tuple[int, float]:
    try:
        gif_time, video_time = value.split(",")
        anchor = int(gif_time.strip()), float(video_time.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Timeline anchor must use gif_ms,video_seconds."
        ) from error
    if not math.isfinite(anchor[1]) or anchor[0] < 0:
        raise argparse.ArgumentTypeError("Timeline anchor values must be finite and non-negative.")
    return anchor


def _parse_effect_gap_argument(value: str) -> tuple[int, int]:
    try:
        start_ms, end_ms = (int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Effect gap must use start_ms,end_ms integers."
        ) from error
    if start_ms < 0 or end_ms <= start_ms:
        raise argparse.ArgumentTypeError("Effect gap must have a positive duration.")
    return start_ms, end_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gif", required=True, type=Path, help="source character GIF")
    parser.add_argument("--video", required=True, type=Path, help="source gameplay video")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("effect_extraction_output"),
        help="directory for contact sheets and generated files",
    )
    parser.add_argument("--start-sec", type=float, help="manual action start time in the video")
    parser.add_argument("--end-sec", type=float, help="manual action end time in the video")
    parser.add_argument(
        "--tail-pad-sec",
        type=float,
        default=0.3,
        help="extra effect tail after the selected interval (default: 0.3)",
    )
    parser.add_argument(
        "--video-roi",
        type=_parse_box_argument,
        help="source effect region as x,y,width,height in video pixels",
    )
    parser.add_argument(
        "--gif-effect-box",
        type=_parse_box_argument,
        help="effect placement as x,y,width,height in GIF canvas pixels",
    )
    parser.add_argument(
        "--difference-threshold",
        type=int,
        default=28,
        help="minimum pixel change against pre-action background (0-255)",
    )
    parser.add_argument(
        "--saturation-threshold",
        type=int,
        default=45,
        help="saturation cutoff for changed pixels (0-255)",
    )
    parser.add_argument(
        "--minimum-effect-value",
        type=int,
        help="when set, require both saturation and brightness thresholds (0-255)",
    )
    parser.add_argument(
        "--gif-start-ms",
        type=int,
        default=0,
        help="GIF time where the corresponding video action starts (default: 0)",
    )
    parser.add_argument(
        "--gif-end-ms",
        type=int,
        help="GIF time where the corresponding video action ends (default: GIF duration)",
    )
    parser.add_argument(
        "--timeline-anchor",
        type=_parse_timeline_anchor_argument,
        action="append",
        help="GIF milliseconds and video seconds for a manual sync point; repeat in order",
    )
    parser.add_argument(
        "--gif-effect-gap-ms",
        type=_parse_effect_gap_argument,
        action="append",
        help="leave an effect-only gap between start_ms and end_ms; repeat if needed",
    )
    parser.add_argument(
        "--mirror-video-from-gif-ms",
        type=int,
        help="mirror extracted video effect frames from this GIF time onward",
    )
    args = parser.parse_args()

    if args.start_sec is None and args.end_sec is None:
        report = inspect_media(args.gif, args.video, args.output_dir)
        report_path = args.output_dir / "media_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"GIF contact sheet: {report['gif']['contact_sheet']}")
        print(f"Video contact sheet: {report['video']['contact_sheet']}")
        print(f"Media report: {report_path.resolve()}")
        print("Review the contact sheets, then run again with --start-sec and --end-sec.")
        return
    if args.start_sec is None or args.end_sec is None:
        parser.error("--start-sec and --end-sec must be provided together.")

    result = extract_and_merge(
        args.gif,
        args.video,
        args.output_dir,
        args.start_sec,
        args.end_sec,
        tail_pad_seconds=args.tail_pad_sec,
        video_roi=args.video_roi,
        gif_effect_box=args.gif_effect_box,
        difference_threshold=args.difference_threshold,
        saturation_threshold=args.saturation_threshold,
        gif_start_ms=args.gif_start_ms,
        gif_end_ms=args.gif_end_ms,
        timeline_anchors=args.timeline_anchor,
        effect_gaps_ms=args.gif_effect_gap_ms or (),
        mirror_video_from_gif_ms=args.mirror_video_from_gif_ms,
        minimum_effect_value=args.minimum_effect_value,
    )
    print(f"Effect layer: {result.effect_gif.resolve()}")
    print(f"Merged preview: {result.merged_gif.resolve()}")
    print(f"Report: {result.report.resolve()}")
    print(
        f"Frames extracted: {result.effect_frame_count}; "
        f"GIF duration: {result.action_duration_ms} ms; "
        f"tail duration: {result.tail_duration_ms} ms"
    )


if __name__ == "__main__":
    main()
