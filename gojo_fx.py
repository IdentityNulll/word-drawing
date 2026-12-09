"""Visual effects for gojo.py: glowing energy orbs, particles, video bending, shockwaves, flash, shake.

Everything is generated with OpenCV drawing + NumPy each frame; no images or video from anywhere.

Speed tricks (one frame has ~33 ms):
  * glow is drawn on small copies of the frame (1/8 and 1/2 size), blurred there and scaled up:
    blurring a big soft glow at full size would cost 10-50x more and look the same; when nothing
    glows, the glow step is skipped
  * video bending only touches the area around the effects (small orbs = a small patch); a big
    blast bends the whole frame, computed on a 1/4-size grid and scaled up
  * particles are NumPy arrays updated all at once, drawn with one polylines call per colour
"""

import math

import cv2
import numpy as np

# BGR colours
BLUE, BLUE_CORE = (255, 150, 40), (255, 240, 200)
RED, RED_CORE = (40, 45, 255), (205, 210, 255)
PURPLE, PURPLE_CORE = (255, 60, 200), (255, 225, 255)
COLORS = {"blue": (BLUE, BLUE_CORE), "red": (RED, RED_CORE), "purple": (PURPLE, PURPLE_CORE)}
SPARK = {"blue": (255, 205, 120), "red": (110, 140, 255), "purple": (255, 140, 240)}  # spark colours
OWNERS = ("blue", "red", "purple")
SOFT = 0.125  # size of the soft-glow layer relative to the frame


def _pt(p, scale=1.0):
    return int(round(float(p[0]) * scale)), int(round(float(p[1]) * scale))


def _dim(color, k):
    return tuple(int(min(255, c * k)) for c in color)


class Layers:
    """Glow layers at reduced size, added onto the frame as light."""

    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.soft = np.zeros((h // 8, w // 8, 3), np.uint8)   # big halos, heavy blur
        self.sharp = np.zeros((h // 2, w // 2, 3), np.uint8)  # bodies, arcs, particles, light blur
        self.cores: list = []  # white-hot orb centres, drawn sharp at full size after compose()
        self.used = False      # anything drawn this frame? (if not, compose() is free)

    def clear(self) -> None:
        if self.used:
            self.soft[:] = 0
            self.sharp[:] = 0
        self.cores.clear()
        self.used = False

    def compose(self, frame: np.ndarray) -> np.ndarray:
        if not self.used:
            return frame
        soft = cv2.GaussianBlur(self.soft, (0, 0), 3.5)
        sharp = cv2.GaussianBlur(self.sharp, (0, 0), 1.3)
        out = cv2.add(frame, cv2.resize(soft, (self.w, self.h), interpolation=cv2.INTER_LINEAR))
        return cv2.add(out, cv2.resize(sharp, (self.w, self.h), interpolation=cv2.INTER_LINEAR))


def draw_orb(layers: Layers, kind: str, c, R: float, t: float, spin: float = 1.0, alpha: float = 1.0,
             body: float = 1.0, core: float = 1.0) -> None:
    """One energy orb: halo + body + arcs + glowing core on the glow layers (added as light, so the
    room shows through), plus a small crisp white centre drawn by draw_cores.
    body: brightness of the filled sphere (low = see-through); core: size of the white-hot centre."""
    if R < 2 or alpha <= 0:
        return
    color, core_color = COLORS[kind]
    R = R * (1 + 0.05 * math.sin(t * 37) + 0.03 * math.sin(t * 61 + 1.3))  # flicker
    layers.used = True
    cv2.circle(layers.soft, _pt(c, SOFT), int(R * 2.6 * SOFT), _dim(color, 0.7 * alpha), -1, cv2.LINE_AA)
    cv2.circle(layers.sharp, _pt(c, 0.5), int(R * 0.5), _dim(color, alpha * body), -1, cv2.LINE_AA)
    if core > 0:  # glowing core as light, brightest in the middle
        cv2.circle(layers.sharp, _pt(c, 0.5), int(R * 0.5 * 0.55 * core), _dim(core_color, alpha * 0.8), -1, cv2.LINE_AA)
    # spinning energy arcs around the sphere
    bright = _dim(tuple(min(255, v + 90) for v in color), alpha)
    for k in range(4):
        ang = math.degrees(t * spin * (2.2 + 0.7 * k)) + k * 97
        ax = int(R * (1.22 + 0.13 * k) * 0.5)
        cv2.ellipse(layers.sharp, _pt(c, 0.5), (ax, int(ax * 0.8)), ang, 0, 70 + 25 * k, bright, 2, cv2.LINE_AA)
    if kind in ("red", "purple"):  # crackling spikes, different every frame
        rng = np.random.default_rng()
        for a in rng.uniform(0, 2 * math.pi, 5 if kind == "red" else 8):
            r1 = R * rng.uniform(1.4, 2.1)
            p0 = (c[0] + R * math.cos(a), c[1] + R * math.sin(a))
            mid = (c[0] + (R + r1) / 2 * math.cos(a + 0.15), c[1] + (R + r1) / 2 * math.sin(a + 0.15))
            p1 = (c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a))
            pts = np.array([_pt(p0, 0.5), _pt(mid, 0.5), _pt(p1, 0.5)], np.int32)
            cv2.polylines(layers.sharp, [pts], False, _dim(core_color, alpha), 1, cv2.LINE_AA)
    if core > 0:
        layers.cores.append((c, min(R * 0.2 * core, 40.0), alpha))


def draw_cores(img: np.ndarray, layers: Layers) -> None:
    """The small white-hot centres, drawn crisp at full size on top of the glow."""
    for c, r, alpha in layers.cores:
        if r < 1:
            continue
        if alpha < 1:
            x, y = _pt(c)
            pad = int(r) + 2
            y0, y1, x0, x1 = max(0, y - pad), y + pad, max(0, x - pad), x + pad
            roi = img[y0:y1, x0:x1]
            if roi.size:
                over = roi.copy()
                cv2.circle(over, (x - x0, y - y0), int(r), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)
        else:
            cv2.circle(img, _pt(c), int(r), (255, 255, 255), -1, cv2.LINE_AA)


def draw_ring(layers: Layers, c, radius: float, thickness: float, kind: str, alpha: float) -> None:
    """Shockwave ring."""
    if alpha <= 0 or radius < 1:
        return
    color, core = COLORS[kind]
    layers.used = True
    cv2.circle(layers.soft, _pt(c, SOFT), int(radius * SOFT), _dim(color, alpha), max(1, int(thickness * SOFT)), cv2.LINE_AA)
    cv2.circle(layers.sharp, _pt(c, 0.5), int(radius * 0.5), _dim(core, alpha * 0.8), max(1, int(thickness * 0.12)), cv2.LINE_AA)


class Particles:
    """Sparks around orbs. Each orb is an "emitter" with its own id, so several orbs (two fingers,
    two hands, thrown ones) each keep their own sparks. A spark's position is stored as
    (distance from its orb in orb-radii, angle), so it moves along with the orb.
    Modes: "in" spiral inward (Blue), "out" shoot outward (Red), "blast" fly far (Purple)."""

    MAX = 900
    FIELDS = ("emitter", "kind", "rho", "ang", "speed", "spin", "life", "limit")

    def __init__(self) -> None:
        self.emitter = np.zeros(0, np.int32)
        self.kind = np.zeros(0, np.int8)
        self.rho = np.zeros(0, np.float32)    # distance from centre, in orb radii
        self.ang = np.zeros(0, np.float32)
        self.speed = np.zeros(0, np.float32)  # radii per second (negative = inward)
        self.spin = np.zeros(0, np.float32)
        self.life = np.zeros(0, np.float32)
        self.limit = np.zeros(0, np.float32)  # how far out (in radii) a spark may fly
        self.rng = np.random.default_rng()

    def emit(self, emitter: int, kind: str, n: int, mode: str) -> None:
        if n <= 0:
            return
        r = self.rng
        if mode == "in":
            rho, speed, spin, limit = r.uniform(2.2, 4.0, n), -r.uniform(1.2, 2.4, n), r.uniform(1.5, 3.5, n), 4.5
        elif mode == "out":
            rho, speed, spin, limit = r.uniform(0.6, 1.0, n), r.uniform(3.0, 6.0, n), r.uniform(-0.6, 0.6, n), 4.0
        else:  # "blast": fast, far
            rho, speed, spin, limit = r.uniform(0.2, 0.8, n), r.uniform(2.0, 5.0, n), r.uniform(-0.3, 0.3, n), 30.0
        add = {
            "emitter": np.full(n, emitter, np.int32), "kind": np.full(n, OWNERS.index(kind), np.int8),
            "rho": rho, "ang": r.uniform(0, 2 * np.pi, n), "speed": speed, "spin": spin,
            "life": r.uniform(0.6, 1.2, n), "limit": np.full(n, limit),
        }
        for name in self.FIELDS:
            old = getattr(self, name)
            setattr(self, name, np.concatenate([old, add[name].astype(old.dtype)])[-self.MAX:])

    def update(self, dt: float, alive: set) -> None:
        if not len(self.rho):
            return
        inward = self.speed < 0
        # inward sparks speed up and spin faster as they get close (like water down a drain)
        boost = np.where(inward, 1 + 2 / np.maximum(self.rho, 0.3), 1)
        self.rho += self.speed * boost * dt
        self.ang += self.spin * np.where(inward, 3 / np.maximum(self.rho, 0.5), 1) * dt
        self.life -= dt
        orphan = ~np.isin(self.emitter, np.fromiter(alive, np.int32, len(alive)))
        self.life -= orphan * dt * 4  # orb gone: its sparks fade fast
        keep = (self.life > 0) & ~(inward & (self.rho < 0.6)) & (self.rho < self.limit)
        for name in self.FIELDS:
            setattr(self, name, getattr(self, name)[keep])

    def draw(self, layers: Layers, centers: dict) -> None:
        """centers: {emitter id: (position, radius)}"""
        for emitter, (c, R) in centers.items():
            sel = self.emitter == emitter
            if not sel.any():
                continue
            rho, ang, spin = self.rho[sel], self.ang[sel], self.spin[sel]
            step = min(0.35, 14.0 / max(R, 1.0))  # streak length: at most ~14 px
            tail = np.where(self.speed[sel] < 0, rho + step, rho - step)  # streak points back along the path
            x0 = (c[0] + rho * R * np.cos(ang)) * 0.5
            y0 = (c[1] + rho * R * np.sin(ang)) * 0.5
            x1 = (c[0] + tail * R * np.cos(ang - spin * 0.05)) * 0.5
            y1 = (c[1] + tail * R * np.sin(ang - spin * 0.05)) * 0.5
            lines = np.stack([np.stack([x0, y0], 1), np.stack([x1, y1], 1)], 1).round().astype(np.int32)
            kind = OWNERS[int(self.kind[sel][0])]
            cv2.polylines(layers.sharp, list(lines), False, SPARK[kind], 1, cv2.LINE_AA)
            layers.used = True


def draw_trail(layers: Layers, points: list, kind: str, R: float) -> None:
    """A glowing streak behind a thrown orb, fading toward its tail."""
    if len(points) < 2:
        return
    color = COLORS[kind][0]
    n = len(points)
    for i in range(1, n):
        k = i / n
        cv2.line(layers.sharp, _pt(points[i - 1], 0.5), _pt(points[i], 0.5), _dim(color, 0.8 * k),
                 max(1, int(R * 0.9 * k)), cv2.LINE_AA)
        cv2.line(layers.soft, _pt(points[i - 1], SOFT), _pt(points[i], SOFT), _dim(color, 0.6 * k),
                 max(1, int(R * 0.8 * k * SOFT * 2)), cv2.LINE_AA)
    layers.used = True


class Warp:
    """Bends the video around the effects with cv2.remap.

    Each effect says where every output pixel should take its colour from:
      pull  (Blue)   take from further out   -> the picture gets sucked toward the centre
      push  (Red)    take from closer in     -> the picture bulges outward
      swirl (Purple) take from a rotated position -> a whirlpool
      ring  (shockwave) push outward only near the ring's edge -> a ripple
    The offsets are computed on a grid 1/4 the size and scaled up (smooth anyway, 16x less work)."""

    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        gw, gh = w // 4, h // 4
        self.gx, self.gy = np.meshgrid((np.arange(gw) + 0.5) * 4, (np.arange(gh) + 0.5) * 4)
        self.gx, self.gy = self.gx.astype(np.float32), self.gy.astype(np.float32)
        self.fx, self.fy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.effects: list = []

    def add(self, kind: str, c, radius: float, strength: float, ring: float = 0.0) -> None:
        if strength > 0.01 and radius > 2:
            self.effects.append((kind, float(c[0]), float(c[1]), float(radius), float(strength), float(ring)))

    @staticmethod
    def _offsets(gx, gy, effects):
        """Source offsets (dx, dy) for every grid point, from all the effects."""
        dx = np.zeros_like(gx)
        dy = np.zeros_like(gy)
        for kind, cx, cy, radius, strength, ring in effects:
            vx, vy = gx - cx, gy - cy
            r = np.sqrt(vx * vx + vy * vy) + 1e-3
            if kind == "ring":
                f = strength * np.exp(-((r - ring) / radius) ** 2)  # radius = ring width here
                dx -= vx / r * f
                dy -= vy / r * f
                continue
            f = np.exp(-(r / radius) ** 2)
            if kind == "pull":
                dx += vx * strength * f
                dy += vy * strength * f
            elif kind == "push":
                dx -= vx * strength * f
                dy -= vy * strength * f
            elif kind == "swirl":
                a = strength * f
                ca, sa = np.cos(a), np.sin(a)
                dx += vx * ca - vy * sa - vx
                dy += vx * sa + vy * ca - vy
        return dx, dy

    def _reach(self) -> tuple:
        """Bounding box of the area the effects can move (beyond it nothing changes)."""
        x0 = y0 = float("inf")
        x1 = y1 = float("-inf")
        for kind, cx, cy, radius, strength, ring in self.effects:
            reach = ring + 3 * radius if kind == "ring" else 2.6 * radius
            x0, y0 = min(x0, cx - reach), min(y0, cy - reach)
            x1, y1 = max(x1, cx + reach), max(y1, cy + reach)
        return (max(0, int(x0)), max(0, int(y0)), min(self.w, int(x1) + 1), min(self.h, int(y1) + 1))

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if not self.effects:
            return frame
        x0, y0, x1, y1 = self._reach()
        effects, self.effects = self.effects, []
        if x1 <= x0 or y1 <= y0:
            return frame
        if (x1 - x0) * (y1 - y0) < 0.3 * self.w * self.h:
            # small: work at full resolution, but only on the patch around the effects
            gx, gy = self.fx[y0:y1, x0:x1], self.fy[y0:y1, x0:x1]
            dx, dy = self._offsets(gx, gy, effects)
            out = frame.copy()
            out[y0:y1, x0:x1] = cv2.remap(frame, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            return out
        # big (a blast): coarse grid over the whole frame, scaled up
        dx, dy = self._offsets(self.gx, self.gy, effects)
        mx = self.fx + cv2.resize(dx, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        my = self.fy + cv2.resize(dy, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


_DARK_LUTS: dict = {}


def darken(frame: np.ndarray, amount: float) -> np.ndarray:
    """Dim the picture. A lookup table per 2% step: much faster than multiplying every pixel."""
    if amount <= 0.01:
        return frame
    level = round(min(0.9, amount) * 50)
    lut = _DARK_LUTS.get(level)
    if lut is None:
        lut = _DARK_LUTS[level] = (np.arange(256) * (1 - level / 50)).astype(np.uint8)
    return cv2.LUT(frame, lut)


def flash(img: np.ndarray, amount: float, tint=(255, 230, 255)) -> np.ndarray:
    if amount <= 0.01:
        return img
    layer = np.empty_like(img)
    layer[:] = tint
    return cv2.addWeighted(img, 1 - min(1.0, amount), layer, min(1.0, amount), 0)


def shake(img: np.ndarray, amount: float, rng=np.random.default_rng()) -> np.ndarray:
    if amount < 0.5:
        return img
    dx, dy = rng.uniform(-amount, amount, 2)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
