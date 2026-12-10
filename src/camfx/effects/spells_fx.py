"""Spell effects + their sounds for spells.py. All generated with OpenCV / NumPy.

Each spell is an object: spell.update(dt) moves it on, spell.draw(fx) draws it, spell.done says
when it's over. fx bundles the glow layers, video bending, flash, shake and tint for the frame.
"""

import math

import cv2
import numpy as np

from camfx.effects.gojo_fx import Layers, Warp, _dim, _pt
from camfx.core.sound import SR, _lowpass, _sweep

RNG = np.random.default_rng()


class FX:
    """What the spells draw into this frame."""

    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.layers = Layers(w, h)
        self.warp = Warp(w, h)
        self.flash = 0.0
        self.flash_color = (255, 255, 255)
        self.shake = 0.0
        self.tint = None      # (color, amount): wash the whole picture with a colour
        self.frost = 0.0      # 0..1: frozen screen edges

    def reset(self) -> None:
        self.layers.clear()
        self.flash, self.shake, self.tint, self.frost = 0.0, 0.0, None, 0.0


class Sparks:
    """Simple world-space particles: position, velocity, life, colour ramp."""

    def __init__(self) -> None:
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.max_life = np.zeros(0, np.float32)
        self.size = np.zeros(0, np.float32)

    def emit(self, pos, vel, life, size) -> None:
        self.p = np.concatenate([self.p, np.asarray(pos, np.float32)])
        self.v = np.concatenate([self.v, np.asarray(vel, np.float32)])
        self.life = np.concatenate([self.life, np.asarray(life, np.float32)])
        self.max_life = np.concatenate([self.max_life, np.asarray(life, np.float32)])
        self.size = np.concatenate([self.size, np.asarray(size, np.float32)])

    def update(self, dt: float, gravity: float = 0.0, drag: float = 0.0) -> None:
        if not len(self.life):
            return
        self.v[:, 1] += gravity * dt
        self.v *= (1 - drag * dt)
        self.p += self.v * dt
        self.life -= dt
        keep = self.life > 0
        self.p, self.v, self.life = self.p[keep], self.v[keep], self.life[keep]
        self.max_life, self.size = self.max_life[keep], self.size[keep]

    def draw(self, layers: Layers, ramp: list) -> None:
        """ramp: colours from young to old."""
        if not len(self.life):
            return
        layers.used = True
        age = 1 - self.life / self.max_life
        idx = np.minimum((age * len(ramp)).astype(int), len(ramp) - 1)
        for i, color in enumerate(ramp):
            sel = idx == i
            fade = 1.0 - 0.5 * i / len(ramp)
            for (x, y), s in zip(self.p[sel], self.size[sel]):
                cv2.circle(layers.sharp, (int(x * 0.5), int(y * 0.5)), max(1, int(s * 0.5)), _dim(color, fade), -1, cv2.LINE_AA)
            if sel.any():
                pts = (self.p[sel] * 0.125).astype(np.int32)
                for (x, y), s in zip(pts, self.size[sel]):
                    cv2.circle(layers.soft, (int(x), int(y)), max(1, int(s * 0.3)), _dim(color, 0.5 * fade), -1)


# ---------------------------------------------------------------------------------------------------

class Spell:
    duration = 2.0
    name = "?"

    def __init__(self, center, size: float, direction=(1.0, 0.0)) -> None:
        self.c = np.asarray(center, np.float32)
        self.size = max(float(size), 60.0)
        self.dir = np.asarray(direction, np.float32)
        self.t = 0.0

    @property
    def done(self) -> bool:
        return self.t > self.duration

    def update(self, dt: float) -> None:
        self.t += dt

    def draw(self, fx: FX) -> None:
        pass


class FireRing(Spell):
    """Circle: flames erupt all along the ring you drew and rise."""
    duration, name = 2.6, "Fire ring"
    RAMP = [(120, 245, 255), (40, 190, 255), (20, 110, 255), (20, 40, 200), (40, 40, 60)]  # yellow -> smoke

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.sparks = Sparks()
        self.r = self.size / 2

    def update(self, dt: float) -> None:
        super().update(dt)
        alive = self.t < self.duration - 0.6
        if alive:
            n = int(RNG.poisson(420 * dt * min(1.0, self.t * 4)))
            a = RNG.uniform(0, 2 * math.pi, n)
            pos = self.c + np.stack([np.cos(a), np.sin(a)], 1) * self.r * RNG.uniform(0.92, 1.08, (n, 1))
            vel = np.stack([RNG.normal(0, 25, n), -RNG.uniform(90, 260, n)], 1)
            self.sparks.emit(pos, vel, RNG.uniform(0.35, 0.9, n), RNG.uniform(3, 8, n) * self.size / 250)
        self.sparks.update(dt, gravity=-120, drag=0.8)

    def draw(self, fx: FX) -> None:
        L = fx.layers
        k = min(1.0, self.t * 5) * min(1.0, (self.duration - self.t) / 0.6)
        cv2.circle(L.soft, _pt(self.c, 0.125), int(self.r * 0.125), _dim((30, 140, 255), k), max(1, int(self.size * 0.02)))
        cv2.circle(L.sharp, _pt(self.c, 0.5), int(self.r * 0.5), _dim((60, 200, 255), k), 2, cv2.LINE_AA)
        L.used = True
        self.sparks.draw(L, self.RAMP)
        fx.warp.add("push", self.c, self.r * 1.4, 0.06 * k)
        fx.tint = ((20, 90, 255), 0.12 * k)


def bolt(a, b, rough: float, depth: int = 6) -> np.ndarray:
    """A jagged lightning line from a to b (midpoint displacement)."""
    pts = np.array([a, b], np.float32)
    for _ in range(depth):
        mids = (pts[:-1] + pts[1:]) / 2
        seg = pts[1:] - pts[:-1]
        normal = np.stack([-seg[:, 1], seg[:, 0]], 1)
        mids += normal * RNG.normal(0, rough, (len(mids), 1))
        out = np.empty((len(pts) + len(mids), 2), np.float32)
        out[0::2], out[1::2] = pts, mids
        pts, rough = out, rough * 0.6
    return pts


class Lightning(Spell):
    """Zigzag: bolts crackle down from the top of the screen to where you drew."""
    duration, name = 1.3, "Lightning"

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.sparks = Sparks()
        self.bolts = []
        self._new_bolts()
        n = 120
        a = RNG.uniform(0, 2 * math.pi, n)
        self.sparks.emit(np.repeat(self.c[None], n, 0), np.stack([np.cos(a), np.sin(a)], 1) * RNG.uniform(80, 420, (n, 1)),
                         RNG.uniform(0.2, 0.6, n), RNG.uniform(1.5, 3.5, n))

    def _new_bolts(self) -> None:
        self.bolts = []
        for _ in range(3):
            top = (self.c[0] + RNG.uniform(-1, 1) * self.size, 0)
            main = bolt(top, self.c, 0.22)
            self.bolts.append(main)
            i = RNG.integers(len(main) // 4, len(main) // 2)  # a branch off the main bolt
            end = main[i] + RNG.normal(0, 1, 2) * self.size * 0.6 + [0, self.size * 0.4]
            self.bolts.append(bolt(main[i], end, 0.25, 5))

    def update(self, dt: float) -> None:
        super().update(dt)
        if self.t < 0.6 and RNG.random() < 0.5:  # flicker: new bolt shapes
            self._new_bolts()
        self.sparks.update(dt, gravity=600, drag=1.5)

    def draw(self, fx: FX) -> None:
        L = fx.layers
        k = max(0.0, 1 - self.t / 0.7)
        if k > 0:
            L.used = True
            for i, b in enumerate(self.bolts):
                main = i % 2 == 0
                cv2.polylines(L.soft, [(b * 0.125).astype(np.int32)], False, _dim((255, 200, 150), k), 3 if main else 2)
                cv2.polylines(L.sharp, [(b * 0.5).astype(np.int32)], False, _dim((255, 235, 200), k), 2 if main else 1, cv2.LINE_AA)
                cv2.polylines(L.sharp, [(b * 0.5).astype(np.int32)], False, _dim((255, 255, 255), k), 1, cv2.LINE_AA)
            cv2.circle(L.soft, _pt(self.c, 0.125), int(self.size * 0.08), _dim((255, 220, 180), k), -1)
        self.sparks.draw(L, [(255, 255, 255), (255, 230, 180), (255, 160, 80)])
        fx.flash, fx.flash_color = max(fx.flash, 0.55 * math.exp(-self.t * 9)), (255, 230, 210)
        fx.shake = max(fx.shake, 16 * math.exp(-self.t * 6))
        fx.warp.add("ring", self.c, 30, 20 * k, ring=self.size * (0.3 + 3 * self.t))


class Shield(Spell):
    """Triangle: a glowing hexagon-pattern barrier pops up around where you drew."""
    duration, name = 3.2, "Shield"

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.R = self.size * 0.95

    def draw(self, fx: FX) -> None:
        L = fx.layers
        L.used = True
        grow = 1 - (1 - min(1.0, self.t / 0.3)) ** 3
        k = min(1.0, (self.duration - self.t) / 0.5)
        R = self.R * grow
        rim = (255, 230, 120)
        cv2.circle(L.soft, _pt(self.c, 0.125), int(R * 0.125), _dim(rim, 0.55 * k), max(1, int(R * 0.03)))
        cv2.circle(L.sharp, _pt(self.c, 0.5), int(R * 0.5), _dim(rim, k), 2, cv2.LINE_AA)
        hexr = max(14.0, R / 5)  # hex grid inside the bubble, shimmering in waves
        dx, dy = hexr * 1.5, hexr * math.sqrt(3)
        cx, cy = self.c
        for i in range(-6, 7):
            for j in range(-6, 7):
                hx = cx + i * dx
                hy = cy + j * dy + (dy / 2 if i % 2 else 0)
                d = math.hypot(hx - cx, hy - cy)
                if d > R - hexr * 0.6:
                    continue
                shimmer = 0.35 + 0.65 * max(0.0, math.sin(self.t * 6 - d / R * 5))
                corners = [(hx + hexr * 0.9 * math.cos(a), hy + hexr * 0.9 * math.sin(a))
                           for a in np.linspace(0, 2 * math.pi, 7)]
                pts = (np.array(corners) * 0.5).astype(np.int32)
                cv2.polylines(L.sharp, [pts], False, _dim(rim, 0.6 * k * shimmer * (0.4 + 0.6 * d / R)), 1, cv2.LINE_AA)
        if self.t < 0.3:
            fx.warp.add("ring", self.c, 25, 16 * (1 - self.t / 0.3), ring=R)
        fx.tint = ((255, 200, 80), 0.08 * k)


class WindSlash(Spell):
    """Line: a crescent blade flies off along the line you drew."""
    duration, name = 0.9, "Wind slash"

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        d = self.dir / max(float(np.linalg.norm(self.dir)), 1e-3)
        self.dir = d
        self.speed = 1700.0

    def draw(self, fx: FX) -> None:
        L = fx.layers
        L.used = True
        ang = math.degrees(math.atan2(self.dir[1], self.dir[0]))
        k = max(0.0, 1 - self.t / self.duration)
        for trail in range(5):  # the blade plus fading copies behind it
            tt = max(0.0, self.t - trail * 0.025)
            pos = self.c + self.dir * self.speed * tt
            size = self.size * (0.6 + 0.8 * tt)
            fade = k * (1 - trail / 5)
            axes = (int(size * 0.25 * 0.5), int(size * 0.5))
            cv2.ellipse(L.sharp, _pt(pos, 0.5), axes, ang, -70, 70, _dim((255, 255, 235), fade), max(1, 4 - trail), cv2.LINE_AA)
            cv2.ellipse(L.soft, _pt(pos, 0.125), (max(1, axes[0] // 4), max(1, axes[1] // 4)), ang, -70, 70,
                        _dim((255, 230, 180), fade * 0.7), 2)
        pos = self.c + self.dir * self.speed * self.t
        fx.warp.add("push", pos, self.size * 0.6, 0.25 * k)


class Ice(Spell):
    """Square: frost crystals branch out, the screen edges freeze, everything turns cold blue."""
    duration, name = 3.2, "Ice"

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.branches = []  # (start, end, start_time) line segments, grown over time
        for a in np.linspace(0, 2 * math.pi, 9)[:-1] + RNG.uniform(0, 0.4):
            self._grow(self.c, a, self.size * 0.9, 0.0, 3)
        # Finished branches are drawn once into these and reused every frame; only the ones still
        # growing are drawn fresh (thousands of tiny lines per frame was too slow).
        self.baked_sharp = self.baked_soft = None
        self.baked = np.zeros(len(self.branches), bool)

    def _grow(self, p, angle, length, t0, depth) -> None:
        end = p + np.array([math.cos(angle), math.sin(angle)], np.float32) * length
        self.branches.append((p, end, t0))
        if depth > 0:
            for side in (-1, 1):
                for frac in (0.4, 0.75):
                    q = p + (end - p) * frac
                    self._grow(q, angle + side * RNG.uniform(0.6, 0.9), length * 0.42, t0 + frac * 0.25, depth - 1)

    def draw(self, fx: FX) -> None:
        L = fx.layers
        L.used = True
        k = min(1.0, (self.duration - self.t) / 0.7)
        ice, glow = (255, 235, 190), (255, 200, 120)
        if self.baked_sharp is None:
            self.baked_sharp, self.baked_soft = np.zeros_like(L.sharp), np.zeros_like(L.soft)
        for i, (p, end, t0) in enumerate(self.branches):
            if self.baked[i]:
                continue
            g = min(1.0, max(0.0, (self.t - t0) / 0.3))
            if g <= 0:
                continue
            if g >= 1:  # fully grown: draw it into the baked layers, once
                cv2.line(self.baked_sharp, _pt(p, 0.5), _pt(end, 0.5), ice, 1, cv2.LINE_AA)
                cv2.line(self.baked_soft, _pt(p, 0.125), _pt(end, 0.125), _dim(glow, 0.6), 1)
                self.baked[i] = True
                continue
            q = p + (end - p) * g
            cv2.line(L.sharp, _pt(p, 0.5), _pt(q, 0.5), _dim(ice, k), 1, cv2.LINE_AA)
            cv2.line(L.soft, _pt(p, 0.125), _pt(q, 0.125), _dim(glow, 0.6 * k), 1)
        sharp = self.baked_sharp if k >= 1 else cv2.convertScaleAbs(self.baked_sharp, alpha=k)
        soft = self.baked_soft if k >= 1 else cv2.convertScaleAbs(self.baked_soft, alpha=k)
        cv2.add(L.sharp, sharp, L.sharp)
        cv2.add(L.soft, soft, L.soft)
        fx.frost = max(fx.frost, min(1.0, self.t / 0.6) * k)
        fx.tint = ((255, 170, 90), 0.22 * k)


class Fizzle(Spell):
    """Not a shape I know: a sad grey puff."""
    duration, name = 1.0, "Fizzle"

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.sparks = Sparks()
        n = 60
        a = RNG.uniform(0, 2 * math.pi, n)
        self.sparks.emit(self.c + np.stack([np.cos(a), np.sin(a)], 1) * RNG.uniform(0, 30, (n, 1)),
                         np.stack([np.cos(a) * 60, np.sin(a) * 30 - 60], 1), RNG.uniform(0.5, 1.0, n), RNG.uniform(4, 10, n))

    def update(self, dt: float) -> None:
        super().update(dt)
        self.sparks.update(dt, gravity=-40, drag=1.2)

    def draw(self, fx: FX) -> None:
        self.sparks.draw(fx.layers, [(170, 170, 170), (120, 120, 120), (80, 80, 80)])


SPELLS = {"circle": FireRing, "zigzag": Lightning, "triangle": Shield, "line": WindSlash, "square": Ice, None: Fizzle}


def finish(frame: np.ndarray, fx: FX) -> np.ndarray:
    """Turn this frame's spell layers into the final picture."""
    out = fx.warp.apply(frame)
    if fx.tint:
        color, amount = fx.tint
        out = cv2.addWeighted(out, 1 - amount, np.full_like(out, color), amount, 0)
    if fx.frost > 0.01:
        out = _frost(out, fx.frost)
    out = fx.layers.compose(out)
    if fx.flash > 0.01:
        out = cv2.addWeighted(out, 1 - fx.flash, np.full_like(out, fx.flash_color), fx.flash, 0)
    if fx.shake > 0.5:
        dx, dy = RNG.uniform(-fx.shake, fx.shake, 2)
        out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (out.shape[1], out.shape[0]),
                             borderMode=cv2.BORDER_REFLECT)
    return out


_frost_cache: dict = {}


def _frost(img: np.ndarray, amount: float) -> np.ndarray:
    """Icy white edges, thicker in the corners, with a crystal-noise texture."""
    h, w = img.shape[:2]
    if (w, h) not in _frost_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        edge = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]) / (0.18 * min(w, h))
        noise = cv2.resize(RNG.random((h // 8, w // 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        alpha = np.clip(1.15 - edge - 0.5 * noise, 0, 1).astype(np.float32)
        _frost_cache[(w, h)] = (alpha, np.full((h, w, 3), (255, 245, 225), np.uint8))
    alpha, white = _frost_cache[(w, h)]
    a = alpha * amount
    return cv2.blendLinear(img, white, 1 - a, a)  # per-pixel mix, done by OpenCV in one pass


# --- sounds -----------------------------------------------------------------------------------------

def make_sounds() -> dict:
    rng = np.random.default_rng(1)

    def norm(x, peak=0.9):
        return (x / max(np.abs(x).max(), 1e-6) * peak).astype(np.float32)

    def t_(sec):
        return np.arange(int(SR * sec)) / SR

    t = t_(2.2)  # fire: a roar of low noise with crackles
    roar = _lowpass(rng.normal(0, 1, len(t)), 30) * 5 * np.minimum(1, t * 6) * np.exp(-np.maximum(0, t - 1.6) * 5)
    crackle = (rng.random(len(t)) < 0.003) * rng.uniform(-1, 1, len(t)) * np.exp(-t * 0.8)
    fire = norm(roar + 0.8 * _lowpass(crackle, 2), 0.8)

    t = t_(2.0)  # thunder: a sharp crack then a long rumble
    noise = rng.normal(0, 1, len(t))
    crack = (noise - _lowpass(noise, 3)) * np.exp(-t * 18)
    rumble = _lowpass(rng.normal(0, 1, len(t)), 90) * 6 * np.exp(-t * 1.4) * (0.6 + 0.4 * np.sin(2 * math.pi * 3 * t))
    thunder = norm(crack + rumble + 0.5 * np.sin(_sweep(90, 35, 2.0)) * np.exp(-t * 2))

    t = t_(1.4)  # shield: a deep "bwong" with a shimmer
    bwong = (np.sin(_sweep(180, 260, 1.4)) + 0.6 * np.sin(_sweep(271, 390, 1.4))) * np.exp(-t * 2.5)
    shimmer = sum(np.sin(2 * math.pi * f * t) for f in (1320, 1760, 2210)) * 0.06 * np.exp(-t * 3)
    shield = norm(bwong + shimmer, 0.8)

    t = t_(0.7)  # wind slash: a sharp whoosh, high to low
    noise = rng.normal(0, 1, len(t))
    hiss = (noise - _lowpass(noise, 3)) * np.sin(math.pi * np.minimum(1, t / 0.5)) ** 2
    wind = norm(hiss + 0.4 * np.sin(_sweep(900, 200, 0.7)) * np.exp(-t * 5), 0.75)

    t = t_(2.0)  # ice: crystal chimes + crackling frost
    chimes = sum(np.sin(2 * math.pi * f * t) * np.exp(-t * d) for f, d in ((1568, 2.5), (2093, 3), (2637, 3.5), (3136, 4)))
    crackle = (rng.random(len(t)) < 0.01) * rng.uniform(-1, 1, len(t)) * np.exp(-t * 2)
    ice = norm(0.5 * chimes + 0.6 * (crackle - _lowpass(crackle, 4)), 0.7)

    t = t_(0.6)  # fizzle: a sad little "pfff"
    pff = _lowpass(rng.normal(0, 1, len(t)), 6) * np.exp(-t * 6)
    fizzle = norm(pff + 0.3 * np.sin(_sweep(400, 150, 0.6)) * np.exp(-t * 5), 0.5)

    t = t_(0.35)  # cast: a bright sparkle when you let go of the pen
    cast = norm(sum(np.sin(2 * math.pi * f * t) for f in (880, 1320, 1760)) * np.exp(-t * 9), 0.45)

    return {"circle": fire, "zigzag": thunder, "triangle": shield, "line": wind, "square": ice,
            None: fizzle, "cast": cast}
