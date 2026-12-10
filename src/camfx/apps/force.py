"""Force push and pull: glowing balls you push away with an open palm, pull in with a fist,
and throw by opening your fist while moving your hand.

  touch       your fingertips and palm are solid: poke, nudge, roll and flick the balls
  pinch       pinch a ball to pick it up and carry it; let go while moving to throw it
  open palm   PUSH: a force field blows nearby balls away (swat to hit harder)
  fist        PULL: balls are sucked toward your fist, then caught and orbit it
  open it     THROW: the caught balls fly off in the direction your hand is moving

Run:
  uv run force                   pick a camera in a window
  uv run force 10                phone camera directly

Keys:  Space more balls   c reset balls   g gravity   b bounce off your body   Tab settings
       s save picture   q quit   v switch camera   f fullscreen   r / e rotate   m mirror
       k clean-up   l phone lens   h hand skeleton   d pose debug   Esc
"""

import argparse
import math
import time
from collections import deque

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camapp import CameraFeed, Toast, set_fullscreen
from camfx.core.camera import quiet_native_logs
from camfx.effects.gojo_fx import Layers, _dim, _pt, draw_ring
from camfx.core.hands import CONNECTIONS, HandTracker, Hold, Pinch
from camfx.effects.neon import draw_skeleton
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.core.sound import SR, Synth, _sweep
from camfx.core.ui import GREY, Panel, text
from camfx.paths import snapshot_name

SECTION = "force"
DEFAULTS = {"balls": "12", "gravity": "Off", "bounce": "Normal", "body": False, "sound": "70%",
            "skeleton": False, "debug": False, "hud": True}
BALL_COUNTS = ["6", "12", "20", "30"]
GRAVITY = {"Off": 0.0, "Low": 250.0, "Normal": 900.0}           # px / s^2
BOUNCE = {"Low": 0.45, "Normal": 0.8, "High": 0.97}              # energy kept per bounce
SOUND_LEVELS = {"Off": 0.0, "30%": 0.3, "50%": 0.5, "70%": 0.7, "100%": 1.0}
COLORS = [(255, 220, 60), (255, 80, 220), (60, 230, 255), (90, 255, 120), (60, 150, 255), (255, 120, 140)]

PUSH_RANGE, PUSH_FORCE = 3.4, 2600.0   # range in hand sizes, acceleration in px/s^2 at the palm
PULL_RANGE, PULL_FORCE = 4.5, 2200.0
CATCH = 1.1                            # caught when this close to the fist (hand sizes)
MAX_HELD = 8
TIPS = (4, 8, 12, 16, 20)              # thumb .. pinky fingertips: solid when touching balls
TIP_SIZE, PALM_SIZE = 0.14, 0.45       # their radius, in hand sizes
PINCH_REACH = 0.7                      # a pinch picks up a ball this close (hand sizes, beyond its edge)
HAND_BOUNCE = 0.5                      # hands are soft: balls bounce off them less than off walls


class Balls:
    """All balls as arrays: position, velocity, radius, colour index, held-by (hand label or "")."""

    def __init__(self) -> None:
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.r = np.zeros(0, np.float32)
        self.color = np.zeros(0, np.int32)
        self.held = np.zeros(0, object)
        self.last_hit = np.zeros(0, np.float32)  # to avoid a machine-gun of thump sounds

    def spawn(self, n: int, w: int, h: int, rng) -> None:
        r = rng.uniform(16, 38, n).astype(np.float32) * (h / 720)
        p = np.stack([rng.uniform(r, w - r), rng.uniform(r, h * 0.6)], 1).astype(np.float32)
        v = rng.normal(0, 60, (n, 2)).astype(np.float32)
        self.p, self.v, self.r = np.concatenate([self.p, p]), np.concatenate([self.v, v]), np.concatenate([self.r, r])
        self.color = np.concatenate([self.color, rng.integers(0, len(COLORS), n)])
        self.held = np.concatenate([self.held, np.full(n, "", object)])
        self.last_hit = np.concatenate([self.last_hit, np.zeros(n, np.float32)])

    def clear(self) -> None:
        self.__init__()

    def __len__(self) -> int:
        return len(self.r)


class HandForce:
    """One hand's pose + motion, debounced."""

    def __init__(self) -> None:
        self.palm = Hold(on=2, off=3)
        self.fist = Hold(on=2, off=3)
        self.center = None
        self.vel = np.zeros(2, np.float32)
        self.prev = None  # (center, t) at the last new detection
        self.size = 90.0
        self.last_seen = 0.0
        self.mode = "none"  # "push" / "pull" / "pinch" / "none"
        self.pts = None                         # the 21 landmarks now
        self.pvel = np.zeros((21, 2), np.float32)  # and how fast each one moves
        self.prev_pts = None
        self.pinch = Pinch()
        self.pinch_point = None
        self.grab = None                        # index of the ball held by a pinch
        self.ratio = 1.0                        # thumb-index gap / hand size (small = pinching)
        self.carry_vel = np.zeros(2, np.float32)  # hand speed while carrying
        self.carry_hist = deque(maxlen=4)       # recent carry speeds: the throw uses the oldest,
                                                # from before your fingers started opening


def palm_center(hand) -> np.ndarray:
    return hand.points[[0, 5, 9, 13, 17]].mean(0).astype(np.float32)


class Physics:
    def __init__(self) -> None:
        self.balls = Balls()
        self.hands: dict[str, HandForce] = {}
        self.rng = np.random.default_rng()
        self.events: list = []   # ("hit", ball, speed) / ("wall", ball, speed) / ("throw", n) / ("catch", n)
        self.last_result = -1

    def reset(self, n: int, w: int, h: int) -> None:
        for hf in self.hands.values():
            hf.grab = None
        self.balls.clear()
        self.balls.spawn(n, w, h, self.rng)

    # --- hands -------------------------------------------------------------------------------------

    def update_hands(self, hands, t: float, result_ts: int) -> None:
        new = result_ts != self.last_result
        self.last_result = result_ts
        seen = set()
        for hand in hands:
            seen.add(hand.label)
            hf = self.hands.setdefault(hand.label, HandForce())
            hf.last_seen = t
            hf.size = 0.8 * hf.size + 0.2 * hand.size
            pts = hand.points.astype(np.float32)
            if new:  # speeds of every landmark, from real detections only
                if hf.prev_pts is not None:
                    p0, t0 = hf.prev_pts
                    v = (pts - p0) / max(result_ts / 1000 - t0, 1e-3)
                    hf.pvel = 0.5 * hf.pvel + 0.5 * v
                hf.prev_pts = (pts, result_ts / 1000)
            hf.pts = pts
            hf.center = palm_center(hand)
            hf.vel = hf.pvel[[0, 5, 9, 13, 17]].mean(0)
            hf.pinch_point = hand.pinch_point.astype(np.float32)
            hf.ratio = hand.pinch_ratio

            pinching = hf.pinch.update(hand.pinch_ratio)
            fist = not any(hand.extended(f) for f in ("index", "middle", "ring", "pinky"))
            was_pull = hf.mode == "pull"
            is_fist = hf.fist.update(fist and not pinching)
            is_palm = hf.palm.update(hand.open_palm)
            if pinching and hf.grab is None and hf.mode != "pinch":  # a new pinch: pick up a ball?
                hf.grab = self._ball_near(hf.pinch_point, PINCH_REACH * hf.size)
                if hf.grab is not None:
                    self.balls.held[hf.grab] = hand.label + ":pinch"
                    self.events.append(("catch", 1))
            if not pinching and hf.grab is not None:
                self._drop(hf)
            if pinching:
                hf.mode = "pinch"
            else:
                hf.mode = "pull" if is_fist else ("push" if is_palm else "none")
            if was_pull and hf.mode != "pull":
                self._throw(hand.label, hf)
        for label, hf in list(self.hands.items()):
            if label not in seen:
                if t - hf.last_seen > 0.3:  # hand left while holding: let go
                    self._release(label)
                    if hf.grab is not None:
                        self._drop(hf)
                if t - hf.last_seen > 0.3:
                    hf.mode = "none"
                if t - hf.last_seen > 2:
                    del self.hands[label]

    def _throw(self, label: str, hf: HandForce) -> None:
        held = self.balls.held == label
        n = int(held.sum())
        if not n:
            return
        b = self.balls
        out = b.p[held] - hf.center
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-3)
        b.v[held] = hf.vel * 1.5 + out * 180      # the hand's motion, plus a little burst outward
        b.held[held] = ""
        self.events.append(("throw", n))

    def _release(self, label: str) -> None:
        self.balls.held[self.balls.held == label] = ""

    def _ball_near(self, point, reach: float):
        b = self.balls
        if not len(b):
            return None
        free = b.held == ""
        dist = np.linalg.norm(b.p - point, axis=1) - b.r
        dist[~free] = np.inf
        i = int(np.argmin(dist))
        return i if dist[i] < reach else None

    def _drop(self, hf: HandForce) -> None:
        """Let go of a pinched ball: it keeps the speed your fingers had."""
        i, hf.grab = hf.grab, None
        if i is None or i >= len(self.balls):
            return
        self.balls.held[i] = ""
        # the speed your hand had while carrying: not the fingertips, which jump when you open them
        v = (hf.carry_hist[0] if hf.carry_hist else hf.carry_vel) * 1.3
        hf.carry_hist.clear()
        self.balls.v[i] = v
        if float(np.linalg.norm(v)) > 300:
            self.events.append(("throw", 1))

    # --- physics -----------------------------------------------------------------------------------

    def step(self, dt: float, t: float, w: int, h: int, prefs, body_mask=None) -> None:
        b = self.balls
        if not len(b):
            return
        gravity = GRAVITY.get(prefs["gravity"], 0.0)
        bounce = BOUNCE.get(prefs["bounce"], 0.8)
        body = None
        if body_mask is not None:  # a small, softened copy: only sampled under the balls
            body = cv2.blur(cv2.resize(body_mask, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (5, 5))
        for _ in range(2):  # two half-steps per frame: steadier collisions
            self._substep(dt / 2, t, w, h, gravity, bounce, body)

    def _substep(self, dt, t, w, h, gravity, bounce, body_mask) -> None:
        b = self.balls
        free = b.held == ""
        acc = np.zeros_like(b.v)
        acc[:, 1] += gravity
        for label, hf in self.hands.items():
            if hf.center is None or hf.mode == "none":
                continue
            d = b.p - hf.center
            dist = np.linalg.norm(d, axis=1) + 1e-3
            unit = d / dist[:, None]
            if hf.mode == "push":
                reach = PUSH_RANGE * hf.size
                k = np.clip(1 - dist / reach, 0, 1)
                toward = np.maximum(0, (hf.vel * unit).sum(1))  # swatting at a ball hits it harder
                acc += unit * (PUSH_FORCE * k + 4 * toward * k)[:, None] * free[:, None]
            else:  # pull, then catch
                reach = PULL_RANGE * hf.size
                k = np.clip(1 - dist / reach, 0, 1)
                acc -= unit * (PULL_FORCE * (0.3 + k))[:, None] * (k > 0)[:, None] * free[:, None]
                catch = free & (dist < CATCH * hf.size + b.r)
                room = MAX_HELD - int((b.held == label).sum())
                if catch.any() and room > 0:
                    idx = np.flatnonzero(catch)[:room]
                    b.held[idx] = label
                    self.events.append(("catch", len(idx)))
        drag = np.where(free, 0.35, 0.0)[:, None]  # air: balls drift to a slow float, not forever
        b.v += acc * dt
        b.v -= b.v * drag * dt

        for label, hf in self.hands.items():  # caught balls orbit the fist on springs
            held = np.flatnonzero(b.held == label)
            if not len(held) or hf.center is None:
                continue
            ang = t * 3.0 + np.arange(len(held)) * 2 * math.pi / len(held)
            target = hf.center + np.stack([np.cos(ang), np.sin(ang)], 1) * hf.size * 0.95
            b.v[held] = (target - b.p[held]) * 14 + hf.vel * 0.6

        for hf in self.hands.values():  # a pinched ball sits right in your fingers
            if hf.grab is not None and hf.grab < len(b) and hf.pinch_point is not None:
                i = hf.grab
                hf.carry_vel = 0.7 * hf.carry_vel + 0.3 * hf.vel
                hf.carry_hist.append(hf.carry_vel.copy())
                b.p[i] = hf.pinch_point
                b.v[i] = hf.carry_vel

        b.p += b.v * dt
        self._hands_solid(t)
        self._walls(w, h, bounce, t)
        self._collide(bounce, t)
        if body_mask is not None:
            self._body(body_mask, bounce, t)

    def _hands_solid(self, t) -> None:
        """Fingertips and palm are solid, moving surfaces: a ball touching one is pushed out of it
        and takes on its speed (so you can poke, nudge, roll and flick balls)."""
        b = self.balls
        free = b.held == ""
        if not free.any():
            return
        for hf in self.hands.values():
            if hf.pts is None or hf.mode == "pull":  # a pulling fist catches instead
                continue
            # thumb + index closing in for a pinch go "soft", so they don't knock away what they grab
            tips = TIPS if hf.ratio > 0.6 else (12, 16, 20)
            parts = [(hf.pts[i], hf.pvel[i], TIP_SIZE * hf.size) for i in tips]
            parts.append((hf.center, hf.vel, PALM_SIZE * hf.size))
            for pos, vel, radius in parts:
                d = b.p - pos
                dist = np.linalg.norm(d, axis=1) + 1e-3
                overlap = b.r + radius - dist
                touching = free & (overlap > 0)
                if not touching.any():
                    continue
                n = d[touching] / dist[touching, None]
                b.p[touching] += n * overlap[touching, None]
                rel = ((b.v[touching] - vel) * n).sum(1)
                hit = rel < 0  # moving into the finger (or the finger into the ball)
                if hit.any():
                    idx = np.flatnonzero(touching)[hit]
                    b.v[idx] -= (1 + HAND_BOUNCE) * rel[hit, None] * n[hit]
                    for i, speed in zip(idx, -rel[hit]):
                        self._hit_sound(int(i), float(speed), t, "hit")

    def _walls(self, w, h, bounce, t) -> None:
        b = self.balls
        for axis, hi in ((0, w), (1, h)):
            low = b.p[:, axis] < b.r
            high = b.p[:, axis] > hi - b.r
            for mask, edge in ((low, b.r), (high, hi - b.r)):
                if mask.any():
                    speed = np.abs(b.v[mask, axis])
                    b.p[mask, axis] = edge[mask] if isinstance(edge, np.ndarray) else edge
                    b.v[mask, axis] *= -bounce
                    for i, s in zip(np.flatnonzero(mask), speed):
                        self._hit_sound(i, s, t, "wall")

    def _collide(self, bounce, t) -> None:
        b = self.balls
        n = len(b)
        if n < 2:
            return
        d = b.p[None, :, :] - b.p[:, None, :]          # every pair at once
        dist = np.linalg.norm(d, axis=2) + 1e-6
        overlap = b.r[None, :] + b.r[:, None] - dist
        ii, jj = np.nonzero(np.triu(overlap > 0, 1))
        mass = b.r ** 2
        for i, j in zip(ii, jj):
            normal = d[i, j] / dist[i, j]
            mi, mj = mass[i], mass[j]
            push = overlap[i, j] / 2
            b.p[i] -= normal * push
            b.p[j] += normal * push
            rel = float(np.dot(b.v[j] - b.v[i], normal))
            if rel < 0:  # moving into each other: bounce
                impulse = -(1 + bounce) * rel / (1 / mi + 1 / mj)
                b.v[i] -= normal * impulse / mi
                b.v[j] += normal * impulse / mj
                self._hit_sound(i, -rel, t, "hit")

    def _body(self, small, bounce, t) -> None:
        """Bounce off your silhouette. small = the body mask at 1/4 size, softened: inside a ball
        is pushed out along the slope of the mask (out of the body), and its inward speed bounces."""
        b = self.balls
        sh, sw = small.shape
        x = np.clip((b.p[:, 0] / 4).astype(int), 1, sw - 2)
        y = np.clip((b.p[:, 1] / 4).astype(int), 1, sh - 2)
        inside = (small[y, x] > 0.5) & (b.held == "")
        for i in np.flatnonzero(inside):
            gx = small[y[i], x[i] + 1] - small[y[i], x[i] - 1]
            gy = small[y[i] + 1, x[i]] - small[y[i] - 1, x[i]]
            n = -np.array([gx, gy], np.float32)  # downhill = out of the body
            norm = float(np.linalg.norm(n))
            n = n / norm if norm > 1e-4 else np.array([0, -1], np.float32)  # deep inside: pop upward
            vn = float(np.dot(b.v[i], n))
            if vn < 0:
                b.v[i] -= (1 + bounce) * vn * n
                self._hit_sound(i, -vn, t, "wall")
            b.p[i] += n * max(6.0, float(b.r[i]) * 0.5)

    def _hit_sound(self, i: int, speed: float, t: float, kind: str) -> None:
        if speed > 60 and t - self.balls.last_hit[i] > 0.06:
            self.balls.last_hit[i] = t
            self.events.append((kind, int(i), float(speed)))


# --- drawing -----------------------------------------------------------------------------------------

def render(frame, phys: Physics, layers: Layers, t: float) -> np.ndarray:
    b = phys.balls
    layers.clear()
    layers.used = True
    for label, hf in phys.hands.items():  # push ripples / pull swirl
        if hf.center is None:
            continue
        if hf.mode == "push":
            for k in range(3):
                phase = (t * 1.8 + k / 3) % 1
                draw_ring(layers, hf.center, hf.size * (0.6 + PUSH_RANGE * phase), 8, "blue", (1 - phase) * 0.7)
        elif hf.mode == "pull":
            for k in range(4):
                phase = 1 - (t * 1.5 + k / 4) % 1
                draw_ring(layers, hf.center, hf.size * (0.6 + PULL_RANGE * 0.7 * phase), 5, "purple", (1 - phase) * 0.6)
            for i in np.flatnonzero(b.held == label):  # tethers to the caught balls
                col = COLORS[b.color[i]]
                cv2.line(layers.sharp, _pt(hf.center, 0.5), _pt(b.p[i], 0.5), _dim(col, 0.8), 1, cv2.LINE_AA)
    for hf in phys.hands.values():  # touch points on the fingertips
        if hf.pts is None or hf.mode == "pull":
            continue
        for i in TIPS:
            cv2.circle(layers.sharp, _pt(hf.pts[i], 0.5), max(2, int(TIP_SIZE * hf.size * 0.5)), (170, 170, 170), 1, cv2.LINE_AA)
        if hf.grab is not None and hf.grab < len(b):
            g = hf.grab
            cv2.circle(layers.sharp, _pt(b.p[g], 0.5), int(b.r[g] * 0.5 + 5), (255, 255, 255), 2, cv2.LINE_AA)
    for i in range(len(b)):  # glow + motion streak
        col = COLORS[b.color[i]]
        cv2.circle(layers.soft, _pt(b.p[i], 0.125), max(1, int(b.r[i] * 2.2 * 0.125)), _dim(col, 0.8), -1)
        speed = float(np.linalg.norm(b.v[i]))
        if speed > 300:
            tail = b.p[i] - b.v[i] * 0.05
            cv2.line(layers.sharp, _pt(tail, 0.5), _pt(b.p[i], 0.5), _dim(col, 0.6), max(1, int(b.r[i] * 0.5)), cv2.LINE_AA)
    out = layers.compose(frame)
    for i in range(len(b)):  # the balls themselves: glassy, lit from the top-left
        col = COLORS[b.color[i]]
        p, r = b.p[i], float(b.r[i])
        cv2.circle(out, _pt(p), int(r), _dim(col, 0.75), -1, cv2.LINE_AA)
        cv2.circle(out, _pt(p + np.array([-r * 0.15, -r * 0.15])), int(r * 0.72), col, -1, cv2.LINE_AA)
        cv2.circle(out, _pt(p + np.array([-r * 0.35, -r * 0.38])), max(2, int(r * 0.22)), (255, 255, 255), -1, cv2.LINE_AA)
    return out


# --- sound ---------------------------------------------------------------------------------------------

def make_thumps() -> list:
    """Short knocks, from deep (big balls) to high (small balls)."""
    rng = np.random.default_rng(3)
    out = []
    for f in (95, 130, 175, 235, 310):
        t = np.arange(int(SR * 0.22)) / SR
        body = np.sin(_sweep(f, f * 0.6, 0.22)) * np.exp(-t * 22)
        click = rng.normal(0, 1, len(t)) * np.exp(-t * 300) * 0.4
        x = body + click
        out.append((x / np.abs(x).max() * 0.9).astype(np.float32))
    return out


class Audio:
    def __init__(self, synth) -> None:
        self.synth = synth
        self.thumps = make_thumps() if synth else []

    def update(self, phys: Physics, prefs) -> None:
        s = self.synth
        if s is None:
            phys.events.clear()
            return
        s.volume = SOUND_LEVELS.get(prefs["sound"], 0.7)
        s.enabled = s.volume > 0
        pushing = any(hf.mode == "push" for hf in phys.hands.values())
        s.levels["motion"] = 0.35 if pushing else 0.0
        held = int((phys.balls.held != "").sum()) if len(phys.balls) else 0
        s.levels["blue"] = min(0.5, 0.08 * held)
        played = 0
        for ev in phys.events:
            if ev[0] in ("hit", "wall") and played < 4:
                i, speed = ev[1], ev[2]
                r = float(phys.balls.r[i]) if i < len(phys.balls) else 25
                pitch = int(np.clip((38 - r) / 22 * 4, 0, 4))       # bigger ball = deeper
                vol = min(1.0, speed / 900) * (0.6 if ev[0] == "wall" else 1.0)
                s.play(self.thumps[pitch] * vol)
                played += 1
            elif ev[0] == "throw":
                s.play(s.whoosh)
        phys.events.clear()


# --- app ---------------------------------------------------------------------------------------------

class Prefs:
    def __init__(self) -> None:
        self.v = {k: settings.app_get(k, d, SECTION) for k, d in DEFAULTS.items()}

    def __getitem__(self, k):
        return self.v[k]

    def set(self, k, value) -> None:
        self.v[k] = value
        settings.app_put(k, value, SECTION)

    def reset(self) -> None:
        settings.reset_app(SECTION)
        self.v = dict(DEFAULTS)


def _cycle(options: list, current, step: int):
    i = options.index(current) if current in options else 0
    return options[(i + step) % len(options)]


def draw_panel(panel: Panel, img, feed: CameraFeed, prefs: Prefs, toast: Toast, state: dict) -> str | None:
    result = None
    panel.begin(img, "Settings", "Tab / Esc to close")
    feed.panel_section(panel, toast)
    panel.section("Physics")
    for key, options, label in (("balls", BALL_COUNTS, "Balls"), ("gravity", list(GRAVITY), "Gravity"),
                                ("bounce", list(BOUNCE), "Bounciness"), ("sound", list(SOUND_LEVELS), "Sound")):
        step = panel.choice(label, prefs[key])
        if step:
            prefs.set(key, _cycle(options, prefs[key], step))
            if key == "balls":
                result = "respawn"
    if panel.toggle("Bounce off your body", prefs["body"]):
        prefs.set("body", not prefs["body"])
    panel.section("Show")
    for key, label in (("skeleton", "Hand skeleton"), ("debug", "Pose debug"), ("hud", "Help text + fps")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    if panel.toggle("Fullscreen", state["fullscreen"]):
        state["fullscreen"] = not state["fullscreen"]
        set_fullscreen(state["fullscreen"])
    panel.section("Actions")
    pressed = panel.buttons(["Reset balls", "Save picture", "Reset settings"])
    if pressed == "Reset balls":
        result = "respawn"
    elif pressed == "Save picture":
        result = "save"
    elif pressed == "Reset settings":
        prefs.reset()
        feed.reset()
        toast.show("Settings back to defaults")
    pressed = panel.buttons(["Switch camera", "Quit"] if feed.cam and not feed.is_file else ["Quit"])
    if pressed == "Switch camera":
        result = "switch"
    elif pressed == "Quit":
        result = "quit"
    panel.end()
    return result


def run(source: str, cam, args, synth) -> str:
    try:
        feed = CameraFeed(source, cam, args, headless=args.headless)
    except RuntimeError as e:
        print(e)
        if cam and cam.kind == "phone":
            print("The phone camera only works while ./phone_cam.sh is running.")
        return "switch" if args.source is None else "quit"
    print("source:", feed.describe())
    prefs, phys, audio = Prefs(), Physics(), Audio(synth)
    live = not feed.is_file
    tracker = HandTracker(live=live)
    segmenter = None
    panel, toast = Panel(), Toast()
    state = {"fullscreen": False}
    layers, writer, sized_for, result = None, None, None, "quit"
    fps, last, prev_t = 0.0, time.perf_counter(), None
    started = time.monotonic()
    if not args.headless:
        ensure_window()
        cv2.setMouseCallback(WINDOW, panel.on_mouse)

    try:
        while args.seconds is None or time.monotonic() - started < args.seconds:
            status, frame, t = feed.read()
            if status != "frame":
                result = status if status in ("quit", "switch") else "quit"
                break
            dt = min(0.05, t - prev_t) if prev_t is not None else 1 / 30
            prev_t = t
            h, w = frame.shape[:2]
            if layers is None or (layers.w, layers.h) != (w, h):
                layers = Layers(w, h)
                phys.reset(int(prefs["balls"]), w, h)

            hands = tracker.detect(frame, t * 1000)
            mask = None
            if prefs["body"]:
                if segmenter is None:
                    from camfx.core.segment import PersonSegmenter
                    segmenter = PersonSegmenter(live=live)
                mask = segmenter.detect(frame, t * 1000)
                if mask is not None and mask.shape != (h, w):
                    mask = None
            phys.update_hands(hands, t, tracker.result_ts)
            phys.step(dt, t, w, h, prefs, mask)
            out = render(frame, phys, layers, t)
            audio.update(phys, prefs)

            for hand in hands:
                if prefs["skeleton"]:
                    draw_skeleton(out, hand.points, CONNECTIONS)
                if prefs["debug"]:
                    hf = phys.hands.get(hand.label)
                    x, y = np.round(palm_center(hand)).astype(int)
                    fingers = "".join(f[0].upper() if hand.extended(f) else "." for f in ("index", "middle", "ring", "pinky"))
                    text(out, f"{fingers} {hf.mode if hf else ''}", (x - 40, y + 50), 0.55)

            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), feed.file_fps or 30.0, (w, h))
                writer.write(out)
            if args.headless:
                continue

            picture = out.copy()
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            if prefs["hud"]:
                text(out, "Touch to poke   Pinch to pick up   Palm = push   Fist = pull + catch   Open fist = throw",
                     (10, h - 34), 0.45, GREY)
                text(out, f"{fps:4.1f} fps   Space more balls   c reset   g gravity   Tab settings   q quit",
                     (10, h - 12), 0.5)

            action = None
            if panel.open:
                action = draw_panel(panel, out, feed, prefs, toast, state)
            elif panel.corner_button(out):
                panel.open = True
            panel.take_click()
            toast.draw(out)

            if sized_for != (w, h) and not state["fullscreen"]:
                fit_window(out)
                sized_for = (w, h)
            cv2.imshow(WINDOW, out)
            k = cv2.waitKey(1) & 0xFF

            if action == "save" or k == ord("s"):
                name = snapshot_name("force", "png")
                cv2.imwrite(name, picture)
                toast.show(f"Saved {name}")
            if action == "respawn" or k == ord("c"):
                phys.reset(int(prefs["balls"]), w, h)
            if action in ("quit", "switch"):
                result = action
                break
            if k == ord("q") or window_closed():
                break
            elif k == 27:
                if state["fullscreen"]:
                    state["fullscreen"] = False
                    set_fullscreen(False)
                    sized_for = None
                elif panel.open:
                    panel.open = False
                else:
                    break
            elif k in (9, ord("o")):
                panel.open = not panel.open
            elif k == ord(" "):
                phys.balls.spawn(6, w, h, phys.rng)
            elif k == ord("g"):
                prefs.set("gravity", _cycle(list(GRAVITY), prefs["gravity"], 1))
                toast.show(f"Gravity: {prefs['gravity']}")
            elif k == ord("b"):
                prefs.set("body", not prefs["body"])
                toast.show(f"Bounce off your body: {'on' if prefs['body'] else 'off'}")
            elif feed.handle_key(k, toast):
                phys.reset(int(prefs["balls"]), w, h)
            elif k == ord("v") and args.source is None:
                result = "switch"
                break
            elif k == ord("h"):
                prefs.set("skeleton", not prefs["skeleton"])
            elif k == ord("d"):
                prefs.set("debug", not prefs["debug"])
            elif k == ord("f"):
                state["fullscreen"] = not state["fullscreen"]
                set_fullscreen(state["fullscreen"])
                sized_for = None
    finally:
        feed.release()
        tracker.close()
        if segmenter is not None:
            segmenter.close()
        if writer:
            writer.release()
        if state["fullscreen"]:
            set_fullscreen(False)
        if synth is not None:
            for key in synth.levels:
                synth.levels[key] = 0.0
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Push, pull and throw glowing balls with your hands.")
    ap.add_argument("source", nargs="?", help="camera number, stream URL or video file (default: choose in a window)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="force a rotation for this run")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the picture")
    ap.add_argument("--clean", action="store_true", help="force the haze clean-up on")
    ap.add_argument("--no-sound", action="store_true", help="no sound at all")
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe / OpenCV start-up logs")
    ap.add_argument("--out", help="also write the result to this video file")
    ap.add_argument("--headless", action="store_true", help="no window (for processing a file)")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds (for test runs)")
    args = ap.parse_args()
    if not args.verbose:
        quiet_native_logs()
    synth = None
    if not args.no_sound and not args.headless:
        synth = Synth()
        if synth.error:
            print("no sound:", synth.error)
            synth = None
    try:
        if args.source is not None:
            cam = camera_by_index(int(args.source)) if args.source.isdigit() else None
            run(args.source, cam, args, synth)
            return
        while True:
            cam = choose_camera()
            if cam is None or run(str(cam.index), cam, args, synth) != "switch":
                return
    finally:
        if synth is not None:
            synth.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
