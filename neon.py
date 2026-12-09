"""Rendering: strokes as glowing neon tubes, plus the little fingertip cursors."""

from dataclasses import dataclass

import cv2
import numpy as np

# Tube colours to pick from in the settings panel. BGR (OpenCV order).
PALETTE = {
    "Lime": (40, 255, 170),
    "Cyan": (255, 230, 40),
    "Pink": (200, 80, 255),
    "Orange": (30, 150, 255),
    "Purple": (255, 90, 170),
    "Yellow": (40, 235, 255),
    "White": (245, 245, 245),
}
CURSOR = (255, 255, 255)
PINCH_DOT = (255, 120, 255)

TUBE_WIDTH = 9  # default thickness
SHIFT = 2  # draw with 1/4-pixel precision: smoother curves than whole pixels
_ONE = 1 << SHIFT


def chaikin(points: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Round off corners: each pass replaces every segment with points at 1/4 and 3/4 along it."""
    for _ in range(iterations):
        if len(points) < 3:
            break
        q = 0.75 * points[:-1] + 0.25 * points[1:]
        r = 0.25 * points[:-1] + 0.75 * points[1:]
        mid = np.empty((2 * len(q), 2), dtype=np.float32)
        mid[0::2], mid[1::2] = q, r
        points = np.vstack([points[:1], mid, points[-1:]])
    return points


@dataclass
class Stroke:
    """One drawn line. Colour and width are kept per stroke, so changing them only affects new lines."""
    points: np.ndarray
    color: tuple = PALETTE["Lime"]
    width: int = TUBE_WIDTH


def _shades(color):
    """Outline (dark edge, makes it read as 3D), glow (soft light) and highlight (shine) for a colour."""
    c = np.array(color, np.float32)
    outline = tuple(int(v) for v in c * 0.35)
    glow = tuple(int(v) for v in c * 0.9)
    highlight = tuple(int(v) for v in c + (255 - c) * 0.85)
    return outline, glow, highlight


def _path(img: np.ndarray, pts: np.ndarray, color, thickness: int, offset=(0.0, 0.0)) -> None:
    p = np.round((pts + offset) * _ONE).astype(np.int32)
    if len(p) == 1:  # a quick pinch-and-release leaves a dot
        cv2.circle(img, tuple(p[0]), (thickness // 2) * _ONE, color, -1, cv2.LINE_AA, SHIFT)
    else:
        cv2.polylines(img, [p.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA, SHIFT)


def render_strokes(frame: np.ndarray, strokes: list[Stroke], glow: float = 1.0,
                   glow_scale: float = 0.25) -> np.ndarray:
    """glow: 0 = none, 1 = normal, 2 = strong."""
    if not strokes:
        return frame
    h, w = frame.shape[:2]
    out = frame

    if glow > 0:
        # Glow: draw thick lines on a small black image, blur it, scale it up, and add it as light.
        # Working at 1/4 size makes the blur ~16x cheaper and nobody can tell on a soft glow.
        gw, gh = int(w * glow_scale), int(h * glow_scale)
        layer = np.zeros((gh, gw, 3), np.uint8)
        for s in strokes:
            _path(layer, s.points * glow_scale, _shades(s.color)[1], max(2, round(s.width * glow_scale * 2.5)))
        layer = cv2.GaussianBlur(layer, (0, 0), 6 * glow_scale * 4)
        if glow != 1.0:
            layer = cv2.convertScaleAbs(layer, alpha=glow)
        out = cv2.add(frame, cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR))
    else:
        out = frame.copy()

    # Tube: outline, body, then a thin highlight nudged up-left.
    for s in strokes:
        _path(out, s.points, _shades(s.color)[0], s.width + 4)
    for s in strokes:
        _path(out, s.points, s.color, s.width)
    for s in strokes:
        _path(out, s.points, _shades(s.color)[2], max(1, s.width // 4), offset=(-1.5, -2.0))
    return out


def draw_cursor(img: np.ndarray, thumb: np.ndarray, index: np.ndarray, pinch: np.ndarray, down: bool) -> None:
    if down:
        cv2.circle(img, tuple(np.round(pinch).astype(int)), 7, PINCH_DOT, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(pinch).astype(int)), 11, PINCH_DOT, 1, cv2.LINE_AA)
    else:
        for p in (thumb, index):
            x, y = np.round(p).astype(int)
            cv2.rectangle(img, (x - 5, y - 5), (x + 5, y + 5), CURSOR, 1, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, points: np.ndarray, connections) -> None:
    p = np.round(points).astype(int)
    for a, b in connections:
        cv2.line(img, tuple(p[a]), tuple(p[b]), (200, 200, 200), 1, cv2.LINE_AA)
    for x, y in p:
        cv2.circle(img, (x, y), 2, (255, 255, 255), -1, cv2.LINE_AA)
