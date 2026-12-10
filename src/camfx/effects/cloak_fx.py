"""The invisibility cloak's engine: learn the empty room, then paint it over you.

  room = Room(w, h)
  room.learn(frame, person_mask)     # every frame: remember the room wherever you are NOT
  bg = room.picture()                # the room as best known (never-seen spots filled in)
  out = cloak(frame, bg, mask, amount, hands_mask, shimmer, t)

Learning: a running average of the room, updated only where the body cut-out says "not you"
(with a safety margin, because the cut-out's edge is a little soft). Spots it has never seen,
like right behind you if you never move, are filled in from their surroundings (OpenCV inpaint).
capture() takes the room in one go while you're out of the picture: the cleanest result.
"""

import math

import cv2
import numpy as np

from camfx.core.sound import SR, _lowpass, _sweep


class Room:
    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.acc = np.zeros((h, w, 3), np.float32)   # the room, averaged
        self.seen = np.zeros((h, w), np.float32)     # 1 where we've seen the room
        self._filled = None                          # picture with the unseen spots filled in
        self._dirty = True
        self.frames = 0

    def coverage(self) -> float:
        return float(self.seen.mean())

    def learn(self, frame: np.ndarray, mask, rate: float = 0.06) -> None:
        if mask is None:
            return
        self.frames += 1
        if self.frames % 3:  # every third frame is plenty: the room hardly changes
            return
        # "not you", with a safety margin around your edges, worked out on a quarter-size copy
        small = cv2.resize((mask > 0.25).astype(np.uint8), (self.w // 4, self.h // 4), interpolation=cv2.INTER_NEAREST)
        small = cv2.dilate(small, np.ones((9, 9), np.uint8))
        person = cv2.resize(small, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        room = (1 - person).astype(np.float32)
        new = room * (1 - self.seen)              # never seen here before: take it as it is
        old = room * self.seen * rate              # seen before: blend in slowly (light changes)
        k = (new + old)[..., None]
        self.acc += (frame.astype(np.float32) - self.acc) * k
        self.seen = np.maximum(self.seen, room)
        self._dirty = True

    def capture(self, frames: list) -> None:
        """The empty room from a few frames (median: ignores a stray moving thing)."""
        self.acc = np.median(np.stack(frames).astype(np.float32), axis=0)
        self.seen[:] = 1
        self._dirty = True

    def forget(self) -> None:
        self.acc[:] = 0
        self.seen[:] = 0
        self._dirty = True

    def picture(self) -> np.ndarray:
        """The room, with never-seen spots filled in from around them (refreshed now and then)."""
        if self._filled is None or (self._dirty and self.frames % 10 == 0) or self.frames < 4:
            img = np.clip(self.acc, 0, 255).astype(np.uint8)
            holes = (self.seen < 0.5).astype(np.uint8)
            if holes.any() and holes.mean() < 0.98:
                sw, sh = self.w // 8, self.h // 8  # inpainting is slow at full size; holes are blurry anyway
                small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
                small_holes = cv2.resize(holes, (sw, sh), interpolation=cv2.INTER_NEAREST)
                fill = cv2.inpaint(small, small_holes, 5, cv2.INPAINT_TELEA)
                fill = cv2.resize(fill, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
                img = np.where(holes[..., None] > 0, fill, img)
            self._filled = img
            self._dirty = False
        return self._filled


_noise_cache: dict = {}


def _noise(w: int, h: int):
    if (w, h) not in _noise_cache:
        rng = np.random.default_rng(5)
        n = [cv2.resize(rng.normal(0, 1, (h // 16 + 2, w // 16 + 2)).astype(np.float32), (w * 2, h * 2),
                        interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        _noise_cache[(w, h)] = (n[0], n[1], gx, gy)
    return _noise_cache[(w, h)]


def cloak(frame, bg, mask, amount: float, hands_mask=None, shimmer: bool = True, t: float = 0.0):
    """Paint the room over you. amount: 0 = visible, 1 = fully invisible.
    The soft edge and the shimmer band are worked out on small copies (they're blurry anyway), and the
    shimmer is only computed in a box around your outline: full-size versions cost ~40 ms a frame."""
    if mask is None or amount <= 0.01:
        return frame
    h, w = mask.shape
    half = cv2.GaussianBlur(cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    soft_half = np.clip((half - 0.2) / 0.6, 0, 1)                   # feathered edge
    soft = cv2.resize(soft_half, (w, h), interpolation=cv2.INTER_LINEAR)
    if hands_mask is not None:
        soft = soft * (1 - hands_mask)                              # floating hands: keep them
    weight = soft * amount
    out = cv2.blendLinear(frame, bg, 1 - weight, weight)
    if shimmer:
        # A ripple along your outline: the room seen through a wobbly lens, like heat haze
        q = cv2.resize(soft_half, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        edge_q = cv2.GaussianBlur(np.abs(cv2.Laplacian(q, cv2.CV_32F, ksize=3)), (0, 0), 1.2)
        edge_q = np.clip(edge_q * 5, 0, 1) * min(1.0, amount * 1.5)
        ys, xs = np.nonzero(edge_q > 0.02)
        if len(xs):
            x0, x1 = max(0, xs.min() * 4 - 8), min(w, xs.max() * 4 + 12)
            y0, y1 = max(0, ys.min() * 4 - 8), min(h, ys.max() * 4 + 12)
            edge = cv2.resize(edge_q, (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
            n0, n1, gx, gy = _noise(w, h)
            ox, oy = int(t * 40) % w, int(t * 25) % h               # drift the noise over time
            dx = n0[oy + y0:oy + y1, ox + x0:ox + x1] * 7
            dy = n1[oy + y0:oy + y1, ox + x0:ox + x1] * 7
            warped = cv2.remap(out, gx[y0:y1, x0:x1] + dx, gy[y0:y1, x0:x1] + dy, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
            roi = out[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = cv2.blendLinear(roi, warped, 1 - edge, edge)
    return out


def hands_mask(hands, w: int, h: int):
    """Filled outlines of the hands (a bit bigger, soft-edged): what stays visible in floating-hands mode."""
    if not hands:
        return None
    m = np.zeros((h, w), np.uint8)
    for hand in hands:
        pts = hand.points.astype(np.int32)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 255)
        for i in (4, 8, 12, 16, 20, 0):  # fingertips and wrist reach past the hull a little
            cv2.circle(m, tuple(int(v) for v in pts[i]), max(6, int(hand.size * 0.18)), 255, -1)
    size = max(9, int(min(w, h) * 0.03)) | 1
    m = cv2.dilate(m, np.ones((size, size), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 5).astype(np.float32) / 255


def make_sounds() -> dict:
    """Vanish: a rising shimmer that swells away. Appear: the same, falling back in."""
    rng = np.random.default_rng(9)
    n = int(SR * 1.1)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n)
    hiss = (noise - _lowpass(noise, 4)) * np.sin(math.pi * t / t[-1]) ** 2 * 0.5
    gliss = np.sin(_sweep(300, 2400, 1.1)) * (0.6 + 0.4 * np.sin(2 * math.pi * 14 * t)) * np.exp(-t * 1.5)
    sparkle = sum(np.sin(2 * math.pi * f * t) * np.exp(-((t - d) / 0.05) ** 2) for f, d in ((2637, 0.3), (3136, 0.5), (3951, 0.7)))
    vanish = hiss + 0.5 * gliss + 0.25 * sparkle
    vanish = (vanish / np.abs(vanish).max() * 0.7).astype(np.float32)
    appear = vanish[::-1].copy()
    return {"vanish": vanish, "appear": appear}
