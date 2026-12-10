"""Gojo's Blue, Red and Hollow Purple, with one hand.

  Blue     point your INDEX finger (ring + pinky curled): a small Blue charges on its tip
  Red      raise your MIDDLE finger: a small Red on its tip.  V sign = both at once
  Throw    flick your hand: the orb flies off that way and bursts
  Purple   with both charged, spread the fingers, then SMASH them together: a small Purple forms
  Fire     make a finger gun (fold the middle finger, keep pointing) to shoot it where you point,
           or flick to throw it. It grows into Hollow Purple and swallows the screen.

Run:
  uv run gojo                    pick a camera in a window
  uv run gojo 10                 phone camera directly
  uv run gojo --no-sound
  uv run record-voice            record your own voice for the lines

Keys:  Tab settings   s save picture   q quit   v switch camera   f fullscreen
       r / e rotate   m mirror   k clean-up   l phone lens   x swap fingers (index = Red)
       h hand skeleton   d sign debug   Esc leave fullscreen / close panel / quit
"""

import argparse
import itertools
import math
import time

import cv2
import numpy as np

from camfx.core import settings
from camfx.core import voices
from camfx.core.camapp import CameraFeed, Toast, set_fullscreen
from camfx.core.camera import quiet_native_logs
from camfx.effects.gojo_fx import (Layers, Particles, Warp, darken, draw_cores, draw_orb, draw_ring, draw_trail, flash,
                     shake)
from camfx.core.hands import CONNECTIONS, HandTracker, Hold, OneEuro
from camfx.effects.neon import draw_skeleton
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.core.sound import Synth
from camfx.core.ui import ACCENT, GREY, Panel, text
from camfx.paths import snapshot_name

SECTION = "gojo"  # settings.json section for this app
DEFAULTS = {
    "warp": True, "shake": True, "sound": "70%", "voice": True, "darken": True, "swap": False,
    "size": "Normal", "skeleton": False, "debug": False, "hud": True,
}
SOUND_LEVELS = {"Off": 0.0, "30%": 0.3, "50%": 0.5, "70%": 0.7, "100%": 1.0}
SIZES = {"Small": 0.75, "Normal": 1.0, "Big": 1.4}

ORB = 0.24             # orb radius as a fraction of hand size: small, on the fingertip
CHARGE_UP = 0.35       # seconds for an orb to charge
FIZZLE = 0.25          # seconds to die out when the finger folds
THROW_SPEED = 7.0      # fingertip speed (hand sizes per second) that counts as a throw
THROW_MIN_CHARGE = 0.6
SHOT_LIFE = 1.3        # a thrown Blue / Red bursts after this long (if still on screen)
SPREAD, TOUCH = 0.55, 0.25  # fingertip gap (x hand size): "spread apart" and "smashed together"
MERGE_TIME = 0.35      # smash -> Purple ready
PURPLE_TIME = 2.0      # a fired Purple lasts this long
BURST_TIME = 0.45
ids = itertools.count(1)


def ease_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


class FingerOrb:
    def __init__(self, finger: str) -> None:
        self.finger = finger
        self.id = next(ids)
        self.charge = 0.0
        self.cooldown_until = 0.0
        self.announced = False
        self.pos = np.zeros(2, np.float32)


class HandFX:
    """One hand's techniques: an orb per finger, the Purple it can form, and fingertip speed."""

    def __init__(self) -> None:
        self.orbs = {"index": FingerOrb("index"), "middle": FingerOrb("middle")}
        self.up = {"index": Hold(on=2, off=3), "middle": Hold(on=2, off=3)}
        self.filters = {"index": OneEuro(1.5, 0.03), "middle": OneEuro(1.5, 0.03)}
        self.vel = {"index": np.zeros(2), "middle": np.zeros(2)}
        self.prev = {}                 # finger: (pos, t) at the last NEW detection
        self.last_result = -1
        self.size = 90.0
        self.purple = 0.0              # 0 = none, 0..1 forming, 1 = ready
        self.purple_id = next(ids)
        self.purple_pos = np.zeros(2, np.float32)
        self.spread_seen = False
        self.last_seen = 0.0
        self.pointing = np.array([0.0, -1.0])

    def speed(self, finger: str) -> float:
        return float(np.linalg.norm(self.vel[finger])) / max(self.size, 1.0)


class Shot:
    """A thrown / fired orb flying across the screen."""

    def __init__(self, kind: str, pos, vel, R: float, t: float) -> None:
        self.kind, self.id = kind, next(ids)
        self.pos = np.array(pos, np.float32)
        self.vel = np.array(vel, np.float32)
        self.R0 = self.R = R
        self.t0 = t
        self.trail: list = []
        self.boomed = False


class Technique:
    """Turns hands into orbs, throws, Purple and blasts. update() returns events for sound/voice:
    ("charged", kind), ("throw", kind), ("burst", kind), ("smash", None), ("purple", None),
    ("fire", None), ("boom", None)."""

    def __init__(self) -> None:
        self.hands: dict[str, HandFX] = {}
        self.shots: list[Shot] = []
        self.bursts: list = []  # (t0, pos, R, kind)

    def kinds(self, swap: bool) -> dict:
        return {"index": "red", "middle": "blue"} if swap else {"index": "blue", "middle": "red"}

    def update(self, hands, t: float, dt: float, result_ts: int, size_wh, swap: bool, scale: float) -> list:
        events = []
        w, h = size_wh
        kinds = self.kinds(swap)
        seen = set()
        for hand in hands:
            seen.add(hand.label)
            fx = self.hands.setdefault(hand.label, HandFX())
            fx.last_seen = t
            fx.size = 0.8 * fx.size + 0.2 * hand.size
            new = result_ts != fx.last_result
            fx.last_result = result_ts
            for f in ("index", "middle"):
                tip = hand.tip(f).astype(np.float32)
                if new:  # fingertip speed, from real detections only (not repeated frames)
                    if f in fx.prev:
                        p0, t0 = fx.prev[f]
                        v = (tip - p0) / max(result_ts / 1000 - t0, 1e-3)
                        fx.vel[f] = 0.4 * fx.vel[f] + 0.6 * v
                    fx.prev[f] = (tip, result_ts / 1000)
                filt = fx.filters[f](tip, t)
                R = fx.size * ORB * scale
                fx.orbs[f].pos = filt + hand.direction(f) * R * 0.9  # sits just past the fingertip
            fx.pointing = hand.direction("index")
            up = {f: fx.up[f].update(hand.extended(f) and hand.others_curled) for f in ("index", "middle")}
            gap = float(np.linalg.norm(hand.tip("index") - hand.tip("middle"))) / max(hand.size, 1.0)
            self._hand(fx, up, gap, t, dt, kinds, scale, events, new)

        for label, fx in list(self.hands.items()):  # hands that left the picture: everything fizzles
            if label not in seen:
                up = {f: fx.up[f].update(False) for f in ("index", "middle")}
                self._hand(fx, up, 1.0, t, dt, kinds, scale, events, False)
                if t - fx.last_seen > 2 and fx.purple <= 0 and all(o.charge <= 0 for o in fx.orbs.values()):
                    del self.hands[label]

        self._shots(t, dt, w, h, events)
        self.bursts = [b for b in self.bursts if t - b[0] < BURST_TIME]
        return events

    def _hand(self, fx: HandFX, up: dict, gap: float, t, dt, kinds, scale, events, new: bool) -> None:
        R = fx.size * ORB * scale
        if fx.purple > 0:  # --- holding a Purple ---
            ix, md = fx.orbs["index"].pos, fx.orbs["middle"].pos
            fx.purple_pos = (ix + md) / 2 if up["middle"] else ix
            if fx.purple < 1:
                fx.purple = min(1.0, fx.purple + dt / MERGE_TIME)
                if fx.purple >= 1:
                    events.append(("purple", None))
                return
            if new and fx.speed("index") > THROW_SPEED:  # flicked: throw it
                self._fire(fx, fx.vel["index"] * 1.2, R, t, events)
            elif up["index"] and not up["middle"]:  # finger gun: shoot where you point
                self._fire(fx, fx.pointing * 12 * fx.size, R, t, events)
            elif not up["index"] and not up["middle"]:  # hand closed: it fizzles
                fx.purple = 0.0
            return

        for f, orb in fx.orbs.items():  # --- the two finger orbs ---
            kind = kinds[f]
            if up[f] and t >= orb.cooldown_until:
                orb.charge = min(1.0, orb.charge + dt / CHARGE_UP)
            else:
                orb.charge = max(0.0, orb.charge - dt / FIZZLE)
            if orb.charge >= 1 and not orb.announced:
                orb.announced = True
                events.append(("charged", kind))
            if orb.charge <= 0:
                orb.announced = False
            if new and orb.charge >= THROW_MIN_CHARGE and fx.speed(f) > THROW_SPEED:
                self.shots.append(Shot(kind, orb.pos, fx.vel[f] * 1.3, R * (0.4 + 0.6 * orb.charge), t))
                orb.charge, orb.cooldown_until = 0.0, t + 0.5
                events.append(("throw", kind))

        both = all(o.charge >= 0.9 for o in fx.orbs.values())
        if both and gap > SPREAD:
            fx.spread_seen = True
        if both and fx.spread_seen and gap < TOUCH:  # smashed together: Purple
            ix, md = fx.orbs["index"].pos, fx.orbs["middle"].pos
            fx.purple_pos = (ix + md) / 2
            fx.purple = 0.01
            fx.spread_seen = False
            for o in fx.orbs.values():
                o.charge, o.announced = 0.0, False
            events.append(("smash", None))
        if not both:
            fx.spread_seen = False

    def _fire(self, fx: HandFX, vel, R: float, t: float, events: list) -> None:
        speed = float(np.linalg.norm(vel))
        if speed < 8 * fx.size:  # always leaves with some punch
            vel = (vel / speed) * 8 * fx.size if speed > 1e-3 else fx.pointing * 8 * fx.size
        self.shots.append(Shot("purple", fx.purple_pos, vel, R * 1.6, t))
        fx.purple = 0.0
        for o in fx.orbs.values():
            o.cooldown_until = t + 1.0
        events.append(("fire", None))

    def _shots(self, t, dt, w, h, events) -> None:
        diag = math.hypot(w, h)
        keep = []
        for s in self.shots:
            age = t - s.t0
            s.pos = s.pos + s.vel * dt
            s.trail = (s.trail + [s.pos.copy()])[-14:]
            if s.kind == "purple":
                s.R = s.R0 + diag * 1.1 * ease_out((age - 0.15) / 0.8) * (age > 0.15)
                s.vel = s.vel * (0.82 ** (dt * 30))  # brakes hard: grows big on screen, doesn't fly off
                if age > 0.25 and not s.boomed:
                    s.boomed = True
                    events.append(("boom", None))
                if age < PURPLE_TIME:
                    keep.append(s)
                continue
            off = not (-2 * s.R < s.pos[0] < w + 2 * s.R and -2 * s.R < s.pos[1] < h + 2 * s.R)
            if off:
                continue  # flew out of the picture
            if age > SHOT_LIFE:
                self.bursts.append((t, s.pos.copy(), s.R, s.kind))
                events.append(("burst", s.kind))
                continue
            keep.append(s)
        self.shots = keep

    # --- what's on screen, for the renderer / sound / status line ---
    def max_charge(self, kind: str, swap: bool) -> float:
        kinds = self.kinds(swap)
        vals = [o.charge for fx in self.hands.values() for f, o in fx.orbs.items() if kinds[f] == kind]
        vals += [1.0 for s in self.shots if s.kind == kind]
        return max(vals, default=0.0)

    def max_purple(self) -> float:
        return max((fx.purple for fx in self.hands.values()), default=0.0)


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


class Renderer:
    """Turns the technique state into a picture."""

    def __init__(self) -> None:
        self.size = None
        self.particles = Particles()
        self.rng = np.random.default_rng()

    def _ensure(self, w: int, h: int) -> None:
        if self.size != (w, h):
            self.size = (w, h)
            self.layers = Layers(w, h)
            self.warp = Warp(w, h)

    def render(self, frame, tech: Technique, prefs: Prefs, t: float, dt: float) -> np.ndarray:
        h, w = frame.shape[:2]
        self._ensure(w, h)
        scale = SIZES.get(prefs["size"], 1.0)
        L, warp, P = self.layers, self.warp, self.particles
        L.clear()
        kinds = tech.kinds(prefs["swap"])
        centers = {}
        dark, flash_amt, shake_amt = 0.0, 0.0, 0.0

        for fx in tech.hands.values():
            R = fx.size * ORB * scale
            if fx.purple > 0:  # Blue + Red spiralling into Purple, then the small Purple
                m = fx.purple
                if m < 1:
                    for f, orb in fx.orbs.items():
                        ang = m * 2.5 * math.pi
                        v = orb.pos - fx.purple_pos
                        v = np.array([v[0] * math.cos(ang) - v[1] * math.sin(ang),
                                      v[0] * math.sin(ang) + v[1] * math.cos(ang)])
                        draw_orb(L, kinds[f], fx.purple_pos + v * (1 - m), R, t, alpha=1 - m)
                Rp = R * 1.5 * (0.5 + 0.5 * m) * (1 + 0.08 * math.sin(t * 14) * (m >= 1))
                draw_orb(L, "purple", fx.purple_pos, Rp, t, spin=2.0, alpha=min(1.0, 0.3 + m))
                centers[fx.purple_id] = (fx.purple_pos, Rp)
                P.emit(fx.purple_id, "purple", self.rng.poisson(60 * m * dt), "in")
                warp.add("swirl", fx.purple_pos, Rp * 4, 1.1 * m)
                dark = max(dark, 0.55 * m)
                continue
            for f, orb in fx.orbs.items():
                if orb.charge <= 0:
                    continue
                kind = kinds[f]
                Ro = R * (0.3 + 0.7 * orb.charge)
                draw_orb(L, kind, orb.pos, Ro, t, spin=1 if kind == "blue" else -1.4)
                centers[orb.id] = (orb.pos, Ro)
                P.emit(orb.id, kind, self.rng.poisson((45 if kind == "blue" else 35) * orb.charge * dt),
                       "in" if kind == "blue" else "out")
                warp.add("pull" if kind == "blue" else "push", orb.pos, Ro * 3.5,
                         (0.45 if kind == "blue" else 0.3) * orb.charge)
                dark = max(dark, 0.3 * orb.charge)

        for s in tech.shots:
            age = t - s.t0
            if s.kind == "purple":
                k = age / PURPLE_TIME
                fade = 1 - min(1.0, max(0.0, (k - 0.25) / 0.6))
                big = s.R > s.R0 * 3
                draw_trail(L, s.trail, "purple", s.R0)
                draw_orb(L, "purple", s.pos, s.R, t, spin=3.0, alpha=fade, body=0.35 if big else 1.0,
                         core=max(0.0, 1 - age / 0.5) * min(1.0, 3 * s.R0 / s.R))
                if big:
                    draw_ring(L, s.pos, s.R, s.R * 0.12, "purple", fade)
                centers[s.id] = (s.pos, max(s.R0, 1.0))
                if s.boomed and age - 0.25 < dt * 1.5:
                    P.emit(s.id, "purple", 400, "blast")
                warp.add("swirl", s.pos, max(s.R, s.R0 * 4) * 0.9, 2.0 * fade)
                if age > 0.25:
                    tau = age - 0.25
                    flash_amt = max(flash_amt, 0.85 * math.exp(-tau * 10))
                    shake_amt = max(shake_amt, 30 * math.exp(-tau * 3))
                dark = max(dark, 0.85 * fade)
                continue
            draw_trail(L, s.trail, s.kind, s.R)
            draw_orb(L, s.kind, s.pos, s.R, t, spin=2.5)
            centers[s.id] = (s.pos, s.R)
            P.emit(s.id, s.kind, self.rng.poisson(40 * dt), "in" if s.kind == "blue" else "out")
            warp.add("pull" if s.kind == "blue" else "push", s.pos, s.R * 4, 0.5 if s.kind == "blue" else 0.35)

        for t0, pos, R, kind in tech.bursts:  # a thrown orb bursting
            k = (t - t0) / BURST_TIME
            ring = R * (1.2 + 7 * ease_out(k))
            draw_ring(L, pos, ring, R * 0.6, kind, 1 - k)
            warp.add("ring", pos, R * 0.9, 16 * (1 - k), ring=ring)
            shake_amt = max(shake_amt, 8 * (1 - k))
            flash_amt = max(flash_amt, 0.12 * (1 - k * 4))

        P.update(dt, set(centers))
        P.draw(L, centers)

        base = darken(frame, dark) if prefs["darken"] else frame
        if prefs["warp"]:
            base = warp.apply(base)
        else:
            warp.effects.clear()
        out = L.compose(base)
        draw_cores(out, L)
        if prefs["shake"]:
            out = flash(out, flash_amt)
            out = shake(out, shake_amt)
        return out


def status_line(tech: Technique, swap: bool) -> str:
    if any(s.kind == "purple" for s in tech.shots):
        return "HOLLOW PURPLE"
    p = tech.max_purple()
    if p >= 1:
        return "Purple ready: finger gun (fold middle finger) or flick to fire"
    if p > 0:
        return "Purple..."
    ready = [k.capitalize() for k in ("blue", "red") if tech.max_charge(k, swap) >= 1]
    if len(ready) == 2:
        return "Blue + Red: spread the fingers, then smash them together"
    return "   ".join(ready)


def draw_panel(panel: Panel, img, feed: CameraFeed, prefs: Prefs, toast: Toast, state: dict) -> str | None:
    result = None
    panel.begin(img, "Settings", "Tab / Esc to close")
    feed.panel_section(panel, toast)

    panel.section("Effects")
    for key, label in (("warp", "Bend the video"), ("shake", "Shake + flash")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    step = panel.choice("Sound", prefs["sound"])
    if step:
        prefs.set("sound", _cycle(list(SOUND_LEVELS), prefs["sound"], step))
    if panel.toggle("Voice lines", prefs["voice"]):
        prefs.set("voice", not prefs["voice"])
    if panel.toggle("Darken the room", prefs["darken"]):
        prefs.set("darken", not prefs["darken"])
    if panel.choice("Index finger", "Red" if prefs["swap"] else "Blue"):
        prefs.set("swap", not prefs["swap"])
    step = panel.choice("Orb size", prefs["size"])
    if step:
        prefs.set("size", _cycle(list(SIZES), prefs["size"], step))

    panel.section("Show")
    for key, label in (("skeleton", "Hand skeleton"), ("debug", "Sign debug"), ("hud", "Help text + fps")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    if panel.toggle("Fullscreen", state["fullscreen"]):
        state["fullscreen"] = not state["fullscreen"]
        set_fullscreen(state["fullscreen"])

    panel.section("Actions")
    pressed = panel.buttons(["Save picture", "Reset camera", "Reset effects"])
    if pressed == "Save picture":
        result = "save"
    elif pressed == "Reset camera":
        feed.reset()
        toast.show("Camera settings back to defaults")
    elif pressed == "Reset effects":
        prefs.reset()
        toast.show("Effects back to defaults")
    pressed = panel.buttons(["Switch camera", "Quit"] if feed.cam and not feed.is_file else ["Quit"])
    if pressed == "Switch camera":
        result = "switch"
    elif pressed == "Quit":
        result = "quit"
    panel.end()
    return result


def _cycle(options: list, current, step: int):
    i = options.index(current) if current in options else 0
    return options[(i + step) % len(options)]


def save_picture(img, toast: Toast) -> None:
    name = snapshot_name("gojo", "png")
    cv2.imwrite(name, img)
    toast.show(f"Saved {name}")


class Audio:
    """Sound effects + voice lines, driven by the technique's events."""

    def __init__(self, synth: Synth | None) -> None:
        self.synth = synth
        self.lines = voices.load_all() if synth else {}
        self.last_said: dict = {}

    def update(self, tech: Technique, events: list, prefs: Prefs, t: float) -> None:
        s = self.synth
        if s is None:
            return
        s.volume = SOUND_LEVELS.get(prefs["sound"], 0.7)
        s.enabled = s.volume > 0
        swap = prefs["swap"]
        s.levels["blue"] = 0.6 * tech.max_charge("blue", swap)
        s.levels["red"] = 0.6 * tech.max_charge("red", swap)
        s.levels["purple"] = tech.max_purple()
        for name, kind in events:
            if name in ("throw", "smash", "fire", "burst"):
                s.play(s.whoosh)
            elif name == "boom":
                s.play(s.boom)
            line = kind if name == "charged" else ("purple" if name == "purple" else None)
            if line and prefs["voice"] and line in self.lines and t - self.last_said.get(line, -9) > 3:
                self.last_said[line] = t  # don't repeat the same line more than every 3 s
                s.play(self.lines[line] * 1.6)


def run(source: str, cam, args, synth: Synth | None) -> str:
    try:
        feed = CameraFeed(source, cam, args, headless=args.headless)
    except RuntimeError as e:
        print(e)
        if cam and cam.kind == "phone":
            print("The phone camera only works while ./phone_cam.sh is running.")
        return "switch" if args.source is None else "quit"
    print("source:", feed.describe())
    prefs, tech, renderer, audio = Prefs(), Technique(), Renderer(), Audio(synth)
    tracker = HandTracker(live=not feed.is_file)
    panel, toast = Panel(), Toast()
    state = {"fullscreen": False}
    writer, sized_for, result = None, None, "quit"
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
            dt = min(0.1, t - prev_t) if prev_t is not None else 1 / 30
            prev_t = t
            h, w = frame.shape[:2]

            hands = tracker.detect(frame, t * 1000)
            events = tech.update(hands, t, dt, tracker.result_ts, (w, h), prefs["swap"],
                                 SIZES.get(prefs["size"], 1.0))
            out = renderer.render(frame, tech, prefs, t, dt)
            audio.update(tech, events, prefs, t)

            for hand in hands:
                if prefs["skeleton"]:
                    draw_skeleton(out, hand.points, CONNECTIONS)
                if prefs["debug"]:
                    x, y = np.round(hand.points[0]).astype(int)
                    fingers = "".join(f[0].upper() if hand.extended(f) else "." for f in ("index", "middle", "ring", "pinky"))
                    gap = float(np.linalg.norm(hand.tip("index") - hand.tip("middle"))) / max(hand.size, 1)
                    fx = tech.hands.get(hand.label)
                    spd = fx.speed("index") if fx else 0
                    text(out, f"{fingers}  gap {gap:.2f}  speed {spd:.1f}", (x - 60, y + 25), 0.5)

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
            line = status_line(tech, prefs["swap"])
            if line:
                tw = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0][0]
                purple = "urple" in line or "PURPLE" in line
                text(out, line, ((w - tw) // 2, 70), 0.7, (255, 200, 255) if purple else ACCENT)
            if prefs["hud"]:
                text(out, "Index = Blue, middle = Red. Flick = throw. Spread + smash = Purple. Finger gun = fire",
                     (10, h - 34), 0.45, GREY)
                text(out, f"{fps:4.1f} fps   Tab settings   s save   q quit", (10, h - 12), 0.5)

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
                save_picture(picture, toast)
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
            elif feed.handle_key(k, toast):
                pass
            elif k == ord("v") and args.source is None:
                result = "switch"
                break
            elif k == ord("x"):
                prefs.set("swap", not prefs["swap"])
                toast.show(f"Index finger is now {'Red' if prefs['swap'] else 'Blue'}")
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
        if writer:
            writer.release()
        if state["fullscreen"]:
            set_fullscreen(False)
        if synth is not None:
            for key in synth.levels:
                synth.levels[key] = 0.0
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Gojo's Blue, Red and Hollow Purple with your hand.")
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
