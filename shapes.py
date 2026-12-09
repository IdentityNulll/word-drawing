"""Recognise a shape drawn in the air: circle, triangle, square, zigzag, line (or None).

    name, info = recognise(points)      # points: (N, 2) array of the stroke

Simple measurements instead of machine learning, so it's easy to see why a shape was picked:
  closed?    start and end close together (compared to the stroke's length)
  corners    how many corners the closed outline has (OpenCV's approxPolyDP)
  roundness  4*pi*area / perimeter^2: 1.0 for a perfect circle, ~0.6 for a triangle
  straight   start-to-end distance / path length: ~1.0 for a straight line
  turns      sharp changes of direction: a zigzag has several
  outline    a real outline goes around once and stays on its edge; a scribble crosses itself
             and fills the middle, so it's rejected
The stroke is smoothed a little first, so hand jitter doesn't make a line look wiggly.
"""

import math

import cv2
import numpy as np


def resample(points: np.ndarray, n: int = 64) -> np.ndarray:
    """n points evenly spaced along the stroke (so fast and slow drawing look the same)."""
    pts = np.asarray(points, np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0], np.cumsum(seg)])
    if dist[-1] < 1e-3:
        return np.repeat(pts[:1], n, axis=0)
    targets = np.linspace(0, dist[-1], n)
    return np.stack([np.interp(targets, dist, pts[:, 0]), np.interp(targets, dist, pts[:, 1])], 1)


def sharp_turns(pts: np.ndarray, min_angle: float = 70) -> int:
    """Direction changes sharper than min_angle degrees (measured over a few points, ignoring jitter)."""
    v = pts[4:] - pts[:-4]
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    turns, last = 0, None
    for i in range(0, len(ang) - 6, 3):
        d = abs((ang[i + 6] - ang[i] + 180) % 360 - 180)
        if d > min_angle and (last is None or i - last > 8):
            turns, last = turns + 1, i
    return turns


def recognise(points) -> tuple:
    pts = np.asarray(points, np.float32)
    info = {}
    if len(pts) < 8:
        return None, info
    path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    size = max(x1 - x0, y1 - y0)
    if path < 60 or size < 40:
        return None, info  # too small to be a deliberate shape
    r = resample(pts)
    k = np.ones(5) / 5  # light smoothing: takes out jitter, keeps corners
    r = np.stack([np.convolve(np.pad(r[:, i], 2, mode="edge"), k, mode="valid") for i in (0, 1)], 1)
    path = float(np.sum(np.linalg.norm(np.diff(r, axis=0), axis=1)))
    gap = float(np.linalg.norm(r[0] - r[-1]))
    info["closed"] = closed = gap < 0.22 * path
    info["straight"] = straight = gap / path
    info["turns"] = turns = sharp_turns(r)

    if not closed:
        if straight > 0.85:
            return "line", info
        # a zigzag keeps moving one way along its main direction; a scribble doubles back
        centred = r - r.mean(0)
        axis = np.linalg.svd(centred, full_matrices=False)[2][0]
        steps = np.diff(centred @ axis)
        info["backtrack"] = back = float(np.abs(steps[steps * np.sign(steps.sum()) < 0]).sum() / max(np.abs(steps).sum(), 1e-6))
        if turns >= 2 and back < 0.15:
            return "zigzag", info
        return None, info

    hull = cv2.convexHull(r.astype(np.float32))
    area = float(cv2.contourArea(hull))
    perim = float(cv2.arcLength(hull, True))
    # an outline stays on the edge of its hull and goes around about once
    off_edge = np.mean([abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) for x, y in r]) / size
    info["off_edge"] = off_edge
    info["loops"] = loops = path / max(perim, 1e-6)
    if off_edge > 0.07 or not 0.8 < loops < 1.35:
        return None, info  # scribble
    info["roundness"] = roundness = 4 * math.pi * area / max(perim ** 2, 1e-6)
    info["corners"] = corners = len(cv2.approxPolyDP(hull, 0.06 * perim, True))
    if turns <= 1 and roundness > 0.75:  # smooth all the way round
        return "circle", info
    if roundness < 0.7 or corners == 3:
        return "triangle", info
    return "square", info


# --- test shapes (also used by the tests) -------------------------------------------------------

def example(name: str, center=(640, 360), size=220.0, noise=4.0, seed=0) -> np.ndarray:
    """A hand-drawn-ish example of a shape: wobbly, a bit uneven, not quite closed."""
    rng = np.random.default_rng(seed)
    cx, cy = center
    rot = rng.uniform(-0.3, 0.3)
    if name == "circle":
        t = np.linspace(0, 2 * math.pi * 0.97, 70) + rng.uniform(0, 6)
        pts = np.stack([np.cos(t), np.sin(t)], 1) * size / 2 * rng.uniform(0.85, 1.0, (1, 2))
    elif name in ("triangle", "square"):
        k = 3 if name == "triangle" else 4
        a = np.linspace(-math.pi / 2, 3 * math.pi / 2, k + 1)
        corners = np.stack([np.cos(a), np.sin(a)], 1) * size / 2
        pts = np.concatenate([np.linspace(corners[i], corners[i + 1], 22) for i in range(k)])
    elif name == "zigzag":
        xs = np.linspace(-size / 2, size / 2, 5)
        ys = np.array([-1, 1, -1, 1, -1]) * size / 4
        corners = np.stack([xs, ys], 1)
        pts = np.concatenate([np.linspace(corners[i], corners[i + 1], 15) for i in range(4)])
    elif name == "line":
        pts = np.linspace([-size / 2, 0], [size / 2, 0], 40)
    else:  # a scribble
        pts = np.cumsum(rng.normal(0, 25, (60, 2)), 0)
    c, s = math.cos(rot), math.sin(rot)
    pts = pts @ np.array([[c, -s], [s, c]])
    return (pts + rng.normal(0, noise, pts.shape) + [cx, cy]).astype(np.float32)
