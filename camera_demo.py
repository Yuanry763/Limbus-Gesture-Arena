"""Live camera demo for two-player hand tracking."""

import argparse
import time
from typing import Any

from hand_tracking import HandObservation, HandTracker, PlayerAssigner


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

WINDOW_NAME = "Limbus Gesture Arena - Hand Tracking"
MAX_CONSECUTIVE_READ_FAILURES = 30


def _draw_hand(
    cv2: Any,
    frame: Any,
    hand: HandObservation,
    player_id: int,
) -> None:
    height, width = frame.shape[:2]
    points = [
        (round(point.x * width), round(point.y * height))
        for point in hand.landmarks
    ]

    for start, end in HAND_CONNECTIONS:
        if start < len(points) and end < len(points):
            cv2.line(frame, points[start], points[end], (90, 220, 120), 2)
    for point in points:
        cv2.circle(frame, point, 4, (40, 100, 255), -1)

    if points:
        cv2.putText(
            frame,
            f"Player {player_id}",
            (points[0][0] + 8, points[0][1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )


def run_camera_demo(camera_index: int = 0) -> None:
    try:
        import cv2
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "OpenCV is missing. Install dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from error

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera {camera_index}. Check the camera connection "
            "or try another index with --camera-index."
        )

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker()
        assigner = PlayerAssigner()
        previous_frame_time = time.perf_counter()
        consecutive_read_failures = 0

        while True:
            success, frame = camera.read()
            if not success or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    raise RuntimeError(
                        f"Camera {camera_index} failed to provide "
                        f"{MAX_CONSECUTIVE_READ_FAILURES} consecutive frames."
                    )
                cv2.waitKey(1)
                continue
            consecutive_read_failures = 0

            frame = cv2.flip(frame, 1)
            assignments = assigner.assign(tracker.process(frame))
            for player_id, hand in assignments.items():
                _draw_hand(cv2, frame, hand, player_id)

            now = time.perf_counter()
            elapsed = now - previous_frame_time
            previous_frame_time = now
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            for player_id, y in ((1, 32), (2, 62)):
                status = "Hand detected" if player_id in assignments else "No hand"
                cv2.putText(
                    frame,
                    f"Player {player_id}: {status}",
                    (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}  |  Q / Esc: quit",
                (12, frame.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="camera device index (default: 0)",
    )
    args = parser.parse_args()
    run_camera_demo(args.camera_index)


if __name__ == "__main__":
    main()
