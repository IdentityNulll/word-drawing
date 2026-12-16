"""Whole-body tracking (MediaPipe pose): where your shoulders, hips, hands and feet are.
Works upside down too (checked on photos of real handstands).

    tracker = PoseTracker(live=True)
    body = tracker.detect(frame, t_ms)     # Body, or None if nobody is in the picture
    tracker.result_ts                      # which frame (ms) that body belongs to

Model: models/pose_landmarker_full.task (see README: Quick start).
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402
from camfx.paths import MODELS

MODEL = MODELS / "pose_landmarker_full.task"
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/"
       "float16/latest/pose_landmarker_full.task")

# body part: (left, right) landmark numbers
PARTS = {"shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16), "hip": (23, 24),
         "knee": (25, 26), "ankle": (27, 28)}
NOSE = 0
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
SEEN = 0.5  # visibility above this = the camera really sees that joint


@dataclass
class Body:
    points: np.ndarray  # (33, 2) landmark positions in pixels
    vis: np.ndarray     # (33,) how sure the model is that each one is visible, 0..1

    def mid(self, part: str) -> np.ndarray:
        """Middle between the left and right one."""
        a, b = PARTS[part]
        return (self.points[a] + self.points[b]) / 2

    def seen(self, part: str) -> list[np.ndarray]:
        """The left / right ones the camera can actually see (0, 1 or 2 points)."""
        return [self.points[i] for i in PARTS[part] if self.vis[i] >= SEEN]


class PoseTracker:
    """live=True runs in MediaPipe's own threads (the video keeps its frame rate, the body is about a
    frame behind); live=False waits for each result (for video files)."""

    def __init__(self, live: bool = False, detect_width: int = 640) -> None:
        if not MODEL.exists():
            raise FileNotFoundError(f"Missing {MODEL}. Download it from {URL}")
        self._live = live
        self._width = detect_width
        self._latest = (None, None)  # (result, its timestamp in ms), replaced in one go
        self._last_ts = -1
        self.result_ts = None
        self._lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.LIVE_STREAM if live else vision.RunningMode.VIDEO,
            num_poses=1,
            result_callback=self._on_result if live else None,
        ))

    def _on_result(self, result, _image, ts) -> None:
        self._latest = (result, ts)

    def detect(self, frame_bgr: np.ndarray, t_ms: float) -> Body | None:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self._width / max(h, w))
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame_bgr
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ts = max(int(t_ms), self._last_ts + 1)
        self._last_ts = ts
        if self._live:
            self._lm.detect_async(image, ts)
        else:
            self._latest = (self._lm.detect_for_video(image, ts), ts)
        result, self.result_ts = self._latest
        if result is None or not result.pose_landmarks:
            return None
        lm = result.pose_landmarks[0]
        return Body(np.array([(p.x * w, p.y * h) for p in lm], np.float32),
                    np.array([p.visibility for p in lm], np.float32))

    def close(self) -> None:
        self._lm.close()


def draw_body(img: np.ndarray, body: Body, color) -> None:
    thick = max(2, round(img.shape[0] / 240))
    for a, b in BONES:
        if min(body.vis[a], body.vis[b]) >= SEEN:
            cv2.line(img, body.points[a].astype(int).tolist(), body.points[b].astype(int).tolist(), color, thick, cv2.LINE_AA)
    for pair in PARTS.values():
        for i in pair:
            if body.vis[i] >= SEEN:
                cv2.circle(img, body.points[i].astype(int).tolist(), thick + 2, color, -1, cv2.LINE_AA)
