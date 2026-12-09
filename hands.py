"""Hand tracking (MediaPipe) + the bits that turn raw landmarks into usable input:
pinch detection with hysteresis, and a One Euro filter to remove jitter without adding lag."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2

os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe's start-up log spam (set before import)
import mediapipe as mp  # noqa: E402
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"

# MediaPipe's 21 hand landmarks; the ones we use:
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class Hand:
    label: str          # "Left" / "Right" as MediaPipe sees it (only used to tell two hands apart)
    points: np.ndarray  # (21, 2) landmark positions in pixels

    @property
    def size(self) -> float:
        """Wrist to middle knuckle: a measure of how big the hand looks, so pinch works at any distance."""
        return float(np.linalg.norm(self.points[WRIST] - self.points[MIDDLE_MCP]))

    @property
    def pinch_ratio(self) -> float:
        """Thumb-tip to index-tip distance, relative to hand size. Small = pinching."""
        return float(np.linalg.norm(self.points[THUMB_TIP] - self.points[INDEX_TIP])) / max(self.size, 1.0)

    @property
    def pinch_point(self) -> np.ndarray:
        return (self.points[THUMB_TIP] + self.points[INDEX_TIP]) / 2

    # --- finger signs ---------------------------------------------------------------------------

    def extended(self, finger: str) -> bool:
        """A finger counts as straight when its tip is clearly further from the wrist than its middle
        joint. Works whichever way the hand points, and at any distance from the camera."""
        tip, joint = FINGER_JOINTS[finger]
        wrist = self.points[WRIST]
        return float(np.linalg.norm(self.points[tip] - wrist)) > 1.12 * float(np.linalg.norm(self.points[joint] - wrist))

    @property
    def two_finger_sign(self) -> bool:
        """Index + middle straight, ring + pinky curled (thumb can do anything)."""
        return (self.extended("index") and self.extended("middle")
                and not self.extended("ring") and not self.extended("pinky"))

    @property
    def open_palm(self) -> bool:
        return all(self.extended(f) for f in ("index", "middle", "ring", "pinky"))

    def tip(self, finger: str) -> np.ndarray:
        return self.points[FINGER_JOINTS[finger][0]]

    def direction(self, finger: str) -> np.ndarray:
        """Unit vector the finger points along (middle joint -> tip)."""
        tip, joint = FINGER_JOINTS[finger]
        v = self.points[tip] - self.points[joint]
        return v / max(float(np.linalg.norm(v)), 1e-3)

    @property
    def others_curled(self) -> bool:
        """Ring + pinky folded: the hand is making a sign, not just open."""
        return not self.extended("ring") and not self.extended("pinky")

    @property
    def sign_point(self) -> np.ndarray:
        """Just past the index + middle fingertips: where an orb sits."""
        tips = (self.points[INDEX_TIP] + self.points[MIDDLE_TIP]) / 2
        knuckles = (self.points[5] + self.points[MIDDLE_MCP]) / 2
        return tips + (tips - knuckles) * 0.25


# finger: (tip, middle joint) landmark numbers
FINGER_JOINTS = {"index": (8, 6), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}
MIDDLE_TIP = 12


class Hold:
    """Debounce a yes/no signal: on after `on` frames in a row, off after `off` frames in a row.
    Stops a sign flickering on/off when the tracking wobbles for a frame."""

    def __init__(self, on: int = 3, off: int = 5) -> None:
        self.on_frames, self.off_frames = on, off
        self.active = False
        self._count = 0

    def update(self, value: bool) -> bool:
        self._count = self._count + 1 if value != self.active else 0
        if self._count >= (self.on_frames if value else self.off_frames):
            self.active, self._count = value, 0
        return self.active


class HandTracker:
    """live=False: detect() waits for the result (exact, for processing video files).
    live=True: detect() hands the frame to MediaPipe's background threads and returns the newest
    finished result straight away, so the picture keeps its full frame rate while tracking two hands
    (~30 ms per frame on this laptop) runs alongside. The hands are then about one frame behind."""

    def __init__(self, num_hands: int = 2, detect_width: int = 640, live: bool = False) -> None:
        if not MODEL.exists():
            raise FileNotFoundError(f"Missing {MODEL}. Download it from https://storage.googleapis.com/"
                                    "mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        self._live = live
        self._latest: list[Hand] = []
        self._sizes: dict[int, tuple[int, int]] = {}  # timestamp -> full frame size, for live results
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            # VIDEO / LIVE_STREAM reuse the previous frame's hand position: faster and steadier
            running_mode=vision.RunningMode.LIVE_STREAM if live else vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self._on_result if live else None,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._detect_width = detect_width
        self._last_ts = -1
        self.result_ts = -1  # timestamp (ms) of the frame the newest hands came from

    def _on_result(self, result, _image, ts: int) -> None:
        size = self._sizes.pop(ts, None)
        for old in [k for k in list(self._sizes) if k < ts]:  # frames MediaPipe skipped while busy
            self._sizes.pop(old, None)
        if size is not None:
            self._latest = self._to_hands(result, *size)
            self.result_ts = ts

    def detect(self, frame_bgr: np.ndarray, t_ms: float) -> list[Hand]:
        h, w = frame_bgr.shape[:2]
        # The model works on a small image internally anyway; shrinking first saves conversion time.
        if w > self._detect_width:
            frame_bgr = cv2.resize(frame_bgr, (self._detect_width, round(h * self._detect_width / w)))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = max(int(t_ms), self._last_ts + 1)  # timestamps must strictly increase
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._live:
            self._sizes[ts] = (w, h)
            self._landmarker.detect_async(image, ts)
            return self._latest
        self.result_ts = ts
        return self._to_hands(self._landmarker.detect_for_video(image, ts), w, h)

    @staticmethod
    def _to_hands(result, w: int, h: int) -> list[Hand]:
        hands, seen = [], set()
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name
            if label in seen:  # rare: both hands get the same label; keep them apart
                label += "2"
            seen.add(label)
            pts = np.array([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)
            hands.append(Hand(label, pts))
        return hands

    def close(self) -> None:
        self._landmarker.close()


class Pinch:
    """Pinch on/off with hysteresis (harder to let go than to start) and a 2-frame debounce,
    so a stroke doesn't break up when the fingers wobble around the threshold."""

    START, RELEASE = 0.30, 0.45

    def __init__(self) -> None:
        self.down = False
        self._pending = 0

    def update(self, ratio: float) -> bool:
        want = ratio < (self.RELEASE if self.down else self.START)
        self._pending = self._pending + 1 if want != self.down else 0
        if self._pending >= 2:
            self.down, self._pending = want, 0
        return self.down


class OneEuro:
    """One Euro filter (Casiez et al.): smooths a lot when the hand is slow (kills jitter),
    smooths little when it is fast (no lag). min_cutoff: lower = smoother; beta: higher = less lag."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self._t, 1e-3)
        dx = (x - self._x) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        a = self._alpha(dt, self.min_cutoff + self.beta * float(np.linalg.norm(self._dx)))
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x.copy()
