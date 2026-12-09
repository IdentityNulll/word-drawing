"""Person cut-out (MediaPipe selfie segmentation): which pixels are you, and which are the room.

    seg = PersonSegmenter(live=True)
    mask = seg.detect(frame, t_ms)     # float32, frame-sized, 1 = you, 0 = background (None at first)

live=True runs in MediaPipe's own threads (the video keeps its frame rate; the mask is ~1 frame
behind), live=False waits for each result (for video files).
Model: models/selfie_segmenter.tflite (see README: Setup).
"""

import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

MODEL = Path(__file__).parent / "models" / "selfie_segmenter.tflite"
URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/"
       "float16/latest/selfie_segmenter.tflite")


class PersonSegmenter:
    def __init__(self, live: bool = False, detect_width: int = 384, smooth: float = 0.5) -> None:
        if not MODEL.exists():
            raise FileNotFoundError(f"Missing {MODEL}. Download it from {URL}")
        self._live = live
        self._latest = None       # small mask from the newest result
        self._mask = None         # smoothed, frame-sized
        self._smooth = smooth     # how much of the previous mask to keep (less flicker at the edges)
        self._width = detect_width
        self._last_ts = -1
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.LIVE_STREAM if live else vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
            result_callback=self._on_result if live else None,
        )
        self._seg = vision.ImageSegmenter.create_from_options(options)

    def _on_result(self, result, _image, _ts) -> None:
        if result.confidence_masks:
            self._latest = result.confidence_masks[0].numpy_view().copy()

    def detect(self, frame_bgr: np.ndarray, t_ms: float):
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self._width, max(1, round(h * self._width / w))))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts = max(int(t_ms), self._last_ts + 1)
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._live:
            self._seg.segment_async(image, ts)
        else:
            result = self._seg.segment_for_video(image, ts)
            if result.confidence_masks:
                self._latest = result.confidence_masks[0].numpy_view().copy()
        if self._latest is None:
            return None
        m = self._latest
        if m.ndim == 3:
            m = m[..., 0]
        if self._mask is not None and self._mask.shape == m.shape:
            m = self._smooth * self._mask + (1 - self._smooth) * m
        self._mask = m.astype(np.float32)
        return cv2.resize(self._mask, (w, h), interpolation=cv2.INTER_LINEAR)

    def close(self) -> None:
        self._seg.close()
