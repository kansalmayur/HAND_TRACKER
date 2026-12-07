from __future__ import annotations

import argparse
import math
import os
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

WRIST = 0
INDEX_MCP = 5  
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

EXTENSION_RATIO = 1.3

SMOOTHING_WINDOW = 5

HYSTERESIS_DEG = 5.0

MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)

DIRECTIONS = (
    "Right",       #   0
    "Up-Right",    #  45
    "Up",          #  90
    "Up-Left",     # 135
    "Left",        # 180
    "Down-Left",   # 225
    "Down",        # 270
    "Down-Right",  # 315
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

# Result states.
NO_HAND = "no_hand"
NOT_EXTENDED = "not_extended"
POINTING = "pointing"

Point = Tuple[float, float]


# --------------------------------------------------------------------------
# Geometry and classification (pure functions, no camera or MediaPipe needed)
# --------------------------------------------------------------------------

def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def is_index_extended(points: Sequence[Point], ratio: float = EXTENSION_RATIO) -> bool:
    """True if the index tip is clearly farther from the wrist than its base."""
    return _dist(points[WRIST], points[INDEX_TIP]) > ratio * _dist(
        points[WRIST], points[INDEX_MCP]
    )


def pointing_angle(points: Sequence[Point]) -> float:
    """Angle of the index-base -> index-tip vector in degrees, in [0, 360).

    `points` are pixel coordinates (y grows downwards). The result uses the
    usual maths convention: 0 = right, 90 = up, 180 = left, 270 = down.
    """
    dx = points[INDEX_TIP][0] - points[INDEX_MCP][0]
    dy = points[INDEX_MCP][1] - points[INDEX_TIP][1] 
    return math.degrees(math.atan2(dy, dx)) % 360.0


def direction_index(angle_deg: float) -> int:
    """Index (0-7) into DIRECTIONS for an angle in degrees."""
    return int(((angle_deg + 22.5) % 360.0) // 45.0)


def classify_direction(angle_deg: float) -> str:
    """Map an angle in degrees to one of the eight compass directions."""
    return DIRECTIONS[direction_index(angle_deg)]


class AngleSmoother:
    """Moving average of angles over the last `window` frames.

    Angles are averaged as unit vectors (a circular mean) so that values on
    either side of the 0/360 wrap-around do not cancel out incorrectly.
    """

    def __init__(self, window: int = SMOOTHING_WINDOW) -> None:
        self._samples = deque(maxlen=max(1, int(window)))

    def update(self, angle_deg: Optional[float]) -> Optional[float]:
        """Add a new angle (or None when nothing valid was seen).

        Passing None clears the history so a stale gesture never bleeds into
        the next one.
        """
        if angle_deg is None:
            self._samples.clear()
            return None
        rad = math.radians(angle_deg)
        self._samples.append((math.cos(rad), math.sin(rad)))
        sum_x = sum(c for c, _ in self._samples)
        sum_y = sum(s for _, s in self._samples)
        if math.hypot(sum_x, sum_y) < 1e-9:  
            return angle_deg % 360.0
        return math.degrees(math.atan2(sum_y, sum_x)) % 360.0


class DirectionFilter:
    """Moving-average smoothing plus a hysteresis dead-band on the label.

    The moving average removes frame-to-frame noise. The dead-band handles
    the case a plain average cannot: a finger held *on* a sector boundary,
    where the average itself hovers either side of the line.
    """

    def __init__(self, window: int = SMOOTHING_WINDOW,
                 margin: float = HYSTERESIS_DEG) -> None:
        self._angles = AngleSmoother(window)
        self._margin = max(0.0, margin)
        self._index: Optional[int] = None

    def update(self, raw_angle: Optional[float]) -> Tuple[Optional[float], Optional[int]]:
        """Return (smoothed angle, direction index); both None if no angle."""
        smooth = self._angles.update(raw_angle)
        if smooth is None:
            self._index = None
            return None, None
        candidate = direction_index(smooth)
        if self._index is None:
            self._index = candidate
        elif candidate != self._index:
            offset = abs((smooth - 45.0 * self._index + 180.0) % 360.0 - 180.0)
            if offset > 22.5 + self._margin:
                self._index = candidate
        return smooth, self._index


@dataclass
class PointingResult:
    """Everything the on-screen display needs for one frame."""

    status: str                               
    points: Optional[List[Point]] = None      
    raw_angle: Optional[float] = None         
    angle: Optional[float] = None             
    direction: Optional[str] = None           


def analyse_frame(
    normalized_landmarks: Optional[Sequence[Point]],
    width: int,
    height: int,
    direction_filter: DirectionFilter,
    ratio: float = EXTENSION_RATIO,
) -> PointingResult:
    """Turn one frame's landmarks into a PointingResult."""
    if not normalized_landmarks:
        direction_filter.update(None)
        return PointingResult(NO_HAND)

    points = [(x * width, y * height) for x, y in normalized_landmarks]

    if not is_index_extended(points, ratio):
        direction_filter.update(None)
        return PointingResult(NOT_EXTENDED, points=points)

    raw = pointing_angle(points)
    smooth, index = direction_filter.update(raw)
    return PointingResult(
        POINTING, points=points, raw_angle=raw, angle=smooth,
        direction=DIRECTIONS[index],
    )


# --------------------------------------------------------------------------
# MediaPipe backends: both return 21 (x, y) normalised landmarks or None
# --------------------------------------------------------------------------

class SolutionsBackend:
    """Legacy mp.solutions.hands API (older MediaPipe; model is bundled)."""

    name = "mp.solutions.hands"

    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

    def detect(self, rgb_frame, timestamp_ms: int) -> Optional[List[Point]]:
        rgb_frame.flags.writeable = False  
        result = self._hands.process(rgb_frame)
        rgb_frame.flags.writeable = True
        if not result.multi_hand_landmarks:
            return None
        return [(lm.x, lm.y) for lm in result.multi_hand_landmarks[0].landmark]

    def close(self) -> None:
        self._hands.close()


class TasksBackend:
    """MediaPipe Tasks HandLandmarker (newer MediaPipe; needs a .task model)."""

    name = "mediapipe.tasks HandLandmarker"

    def __init__(self, model_path: str) -> None:
        ensure_model(model_path)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_TRACKING_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame, timestamp_ms: int) -> Optional[List[Point]]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            return None
        return [(lm.x, lm.y) for lm in result.hand_landmarks[0]]

    def close(self) -> None:
        self._landmarker.close()


def ensure_model(path: str) -> None:
    """Download the hand landmarker model next to the script if it is missing."""
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return
    print("Downloading hand landmarker model (one time, ~8 MB) ...")
    partial = path + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        os.replace(partial, path)
    except Exception as exc:  # network, permissions, certificates ...
        if os.path.exists(partial):
            os.remove(partial)
        raise SystemExit(
            "Could not download the MediaPipe hand model ({}).\n"
            "Download it manually from:\n  {}\n"
            "and save it as:\n  {}".format(exc, MODEL_URL, path)
        )


def has_legacy_solutions() -> bool:
    try:
        return hasattr(mp.solutions, "hands")
    except AttributeError:
        return False


def create_backend(kind: str, model_path: str):
    """Build the hand-landmark backend: 'auto', 'solutions' or 'tasks'."""
    if kind == "auto":
        kind = "solutions" if has_legacy_solutions() else "tasks"
    if kind == "solutions":
        if not has_legacy_solutions():
            raise SystemExit(
                "This MediaPipe version has no mp.solutions.hands. "
                "Use --backend tasks (or auto)."
            )
        return SolutionsBackend()
    return TasksBackend(model_path)


# --------------------------------------------------------------------------
# On-screen display
# --------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GRAY = (170, 170, 170)
GREEN = (90, 230, 110)
DARK_GREEN = (40, 110, 55)
ORANGE = (0, 150, 255)
YELLOW = (0, 215, 255)
PANEL = (25, 25, 25)


def _ipt(x: float, y: float) -> Tuple[int, int]:
    return int(round(x)), int(round(y))


def put_text(img, text, org, scale=0.6, color=WHITE, thickness=1) -> None:
    """Text with a dark outline so it stays readable on any background.

    The outline is the same text at the same thickness, shifted by one pixel
    in each diagonal. (A thicker outline pass would not line up on OpenCV 5,
    where thickness changes glyph widths.)
    """
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), FONT, scale, (0, 0, 0),
                    thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def text_width(text: str, scale: float, thickness: int = 1) -> int:
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def draw_panel(img, x0, y0, x1, y1, alpha=0.55) -> None:
    """Semi-transparent dark rectangle (clipped to the frame)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    dark = roi.copy()
    dark[:] = PANEL
    img[y0:y1, x0:x1] = cv2.addWeighted(dark, alpha, roi, 1 - alpha, 0)


def draw_skeleton(img, points: Sequence[Point]) -> None:
    index_bones = {(5, 6), (6, 7), (7, 8)}
    for a, b in HAND_CONNECTIONS:
        color = YELLOW if (a, b) in index_bones else (200, 200, 200)
        cv2.line(img, _ipt(*points[a]), _ipt(*points[b]), color, 2, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(img, _ipt(x, y), 3, (60, 60, 255), -1, cv2.LINE_AA)


def draw_pointer(img, result: PointingResult) -> None:
    """Arrow along the index finger, in the smoothed pointing direction."""
    base = result.points[INDEX_MCP]
    tip = result.points[INDEX_TIP]
    if result.status == POINTING:
        length = _dist(base, tip)
        rad = math.radians(result.angle)
        end = (base[0] + 1.6 * length * math.cos(rad),
               base[1] - 1.6 * length * math.sin(rad))
        cv2.arrowedLine(img, _ipt(*base), _ipt(*end), GREEN, 4, cv2.LINE_AA,
                        tipLength=0.2)
    else:
        cv2.line(img, _ipt(*base), _ipt(*tip), ORANGE, 3, cv2.LINE_AA)


def draw_compass(img, result: PointingResult) -> None:
    """Compass rose (bottom-right) with the active 45-degree sector lit."""
    h, w = img.shape[:2]
    cx, cy, r = w - 85, h - 85, 55
    cv2.circle(img, (cx, cy), r + 6, PANEL, -1, cv2.LINE_AA)

    if result.status == POINTING:
        centre = -45.0 * DIRECTIONS.index(result.direction)
        cv2.ellipse(img, (cx, cy), (r, r), 0, centre - 22.5, centre + 22.5,
                    DARK_GREEN, -1, cv2.LINE_AA)

    cv2.circle(img, (cx, cy), r, GRAY, 1, cv2.LINE_AA)
    for i in range(8):
        rad = math.radians(45 * i)
        inner = (cx + (r - 9) * math.cos(rad), cy - (r - 9) * math.sin(rad))
        outer = (cx + r * math.cos(rad), cy - r * math.sin(rad))
        cv2.line(img, _ipt(*inner), _ipt(*outer), GRAY, 1, cv2.LINE_AA)

    for label, (ox, oy) in (("U", (-5, -r - 12)), ("D", (-5, r + 22)),
                            ("L", (-r - 20, 5)), ("R", (r + 8, 5))):
        put_text(img, label, (cx + ox, cy + oy), 0.45, GRAY)

    if result.status == POINTING:
        rad = math.radians(result.angle)
        tip = (cx + 0.85 * r * math.cos(rad), cy - 0.85 * r * math.sin(rad))
        cv2.arrowedLine(img, (cx, cy), _ipt(*tip), GREEN, 3, cv2.LINE_AA,
                        tipLength=0.3)


STATUS_TEXT = {
    NO_HAND: ("No hand detected", GRAY),
    NOT_EXTENDED: ("Extend your index finger", ORANGE),
    POINTING: ("Pointing", GREEN),
}


def draw_overlay(frame, result: PointingResult, fps: float) -> None:
    """Draw the complete OSD for one frame, in place."""
    h, w = frame.shape[:2]

    if result.points is not None:
        draw_skeleton(frame, result.points)
        draw_pointer(frame, result)

    panel_w = 36 + max(
        text_width("Down-Right", 1.1, 2),
        text_width("Angle 359.9 deg  (raw 359.9)", 0.55),
        text_width("Extend your index finger", 0.55),
    )
    draw_panel(frame, 8, 8, 8 + panel_w, 128)
    put_text(frame, "DIRECTION", (18, 30), 0.5, GRAY)
    if result.status == POINTING:
        put_text(frame, result.direction, (18, 66), 1.1, GREEN, 2)
        put_text(frame, "Angle {:.1f} deg  (raw {:.1f})".format(
            result.angle, result.raw_angle), (18, 92), 0.55, WHITE)
    else:
        put_text(frame, "--", (18, 66), 1.1, GRAY, 2)
        put_text(frame, "Angle   --", (18, 92), 0.55, GRAY)
    text, color = STATUS_TEXT[result.status]
    put_text(frame, text, (18, 116), 0.55, color)

    draw_compass(frame, result)
    put_text(frame, "FPS {:.0f}".format(fps), (w - 90, 28), 0.6, WHITE)
    put_text(frame, "q / Esc: quit", (10, h - 12), 0.5, GRAY)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

WINDOW_NAME = "Hand Direction Tracker"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time 8-way index-finger pointing classifier.")
    parser.add_argument("--camera", type=int, default=0,
                        help="webcam index (default 0)")
    parser.add_argument("--width", type=int, default=640,
                        help="requested capture width (default 640)")
    parser.add_argument("--height", type=int, default=480,
                        help="requested capture height (default 480)")
    parser.add_argument("--smooth", type=int, default=SMOOTHING_WINDOW,
                        help="moving-average window in frames; 3-5 recommended "
                             "(default %(default)s)")
    parser.add_argument("--hysteresis", type=float, default=HYSTERESIS_DEG,
                        help="extra degrees past a sector boundary before the "
                             "label switches; 0 disables (default %(default)s)")
    parser.add_argument("--ratio", type=float, default=EXTENSION_RATIO,
                        help="finger-extension threshold: tip-to-wrist distance "
                             "must exceed this multiple of base-to-wrist "
                             "(default %(default)s)")
    parser.add_argument("--backend", choices=("auto", "solutions", "tasks"),
                        default="auto", help="MediaPipe API to use")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH,
                        help="path of hand_landmarker.task (tasks backend only)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    backend = create_backend(args.backend, args.model)
    print("MediaPipe backend:", backend.name)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        backend.close()
        print("Error: cannot open camera {}.".format(args.camera), file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    direction_filter = DirectionFilter(args.smooth, args.hysteresis)
    start = time.monotonic()
    last_tick = start
    last_ts = -1
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: failed to read a frame from the camera.",
                      file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)  # mirror: selfie view
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            now = time.monotonic()
            timestamp_ms = max(int((now - start) * 1000), last_ts + 1)  # strictly rising
            last_ts = timestamp_ms

            landmarks = backend.detect(rgb, timestamp_ms)
            result = analyse_frame(landmarks, width, height, direction_filter,
                                   args.ratio)

            dt = now - last_tick
            last_tick = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt

            draw_overlay(frame, result, fps)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        backend.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())