"""Gestures as spells: draw a shape in the air with the pinch pen, let go, and it casts.

  circle    -> Fire ring        zigzag   -> Lightning       triangle -> Shield
  line      -> Wind slash       square   -> Ice             anything else -> fizzle

Run:
  uv run spells                  pick a camera in a window
  uv run spells 10               phone camera directly
  uv run spells --demo           no hands needed: it draws and casts every spell by itself

Keys:  1-5 cast a spell at the centre (fire, lightning, shield, wind, ice)   Tab settings
       s save picture   q quit   v switch camera   f fullscreen   r / e rotate   m mirror
       k clean-up   l phone lens   h hand skeleton   d shape info   Esc
"""

import argparse
import math
import time

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camapp import CameraFeed, Toast, set_fullscreen
from camfx.core.camera import quiet_native_logs
from camfx.core.hands import CONNECTIONS, HandTracker, OneEuro, Pinch
from camfx.effects.neon import Stroke, chaikin, draw_cursor, draw_skeleton, render_strokes
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.effects.shapes import example, recognise
from camfx.core.sound import Synth
from camfx.effects.spells_fx import FX, SPELLS, Sparks, finish, make_sounds
from camfx.core.ui import ACCENT, GREY, Panel, text
from camfx.paths import snapshot_name

SECTION = "spells"
DEFAULTS = {"sound": "70%", "skeleton": False, "debug": False, "hud": True}
SOUND_LEVELS = {"Off": 0.0, "30%": 0.3, "50%": 0.5, "70%": 0.7, "100%": 1.0}
GOLD = (60, 205, 255)
HOTKEYS = {ord("1"): "circle", ord("2"): "zigzag", ord("3"): "triangle", ord("4"): "line", ord("5"): "square"}


class Pen:
    """Pinch to draw, per hand. When a stroke ends, it's handed back to be recognised."""

    def __init__(self) -> None:
        self.pinch: dict = {}
        self.filters: dict = {}
        self.strokes: dict = {}  # hand label -> points
        self.last_seen: dict = {}

    def update(self, hands, t: float) -> list:
        finished = []
        for hand in hands:
            label = hand.label
            p = self.pinch.setdefault(label, Pinch())
            down = p.update(hand.pinch_ratio)
            f = self.filters.setdefault(label, OneEuro(1.5, 0.02))
            if t - self.last_seen.get(label, -1) > 0.25:
                f.reset()
            self.last_seen[label] = t
            if down:
                if label not in self.strokes:
                    f.reset()
                    self.strokes[label] = []
                pt = f(hand.pinch_point.astype(np.float32), t)
                s = self.strokes[label]
                if not s or np.linalg.norm(pt - s[-1]) > 2:
                    s.append(pt)
            elif label in self.strokes:
                finished.append(np.array(self.strokes.pop(label)))
        for label in list(self.strokes):  # hand vanished mid-stroke: end it
            if t - self.last_seen.get(label, -1) > 0.25:
                finished.append(np.array(self.strokes.pop(label)))
        return finished

    def drawing(self) -> list:
        return [np.array(s, np.float32) for s in self.strokes.values() if len(s) > 1]


class CastSparkle:
    """The drawn line bursting into gold sparkles when you let go."""

    def __init__(self, points: np.ndarray) -> None:
        self.sparks = Sparks()
        pts = points[:: max(1, len(points) // 60)]
        n = len(pts)
        a = np.random.uniform(0, 2 * math.pi, n)
        self.sparks.emit(pts, np.stack([np.cos(a), np.sin(a)], 1) * np.random.uniform(20, 120, (n, 1)),
                         np.random.uniform(0.3, 0.7, n), np.random.uniform(2, 4, n))
        self.t = 0.0
        self.done = False

    def update(self, dt: float) -> None:
        self.t += dt
        self.sparks.update(dt, gravity=80, drag=2)
        self.done = self.t > 0.8

    def draw(self, fx: FX) -> None:
        self.sparks.draw(fx.layers, [(200, 250, 255), GOLD, (30, 120, 220)])


def cast(points: np.ndarray, spells: list, audio, toast: Toast, debug: bool) -> None:
    name, info = recognise(points)
    x0, y0 = points.min(0)
    x1, y1 = points.max(0)
    center = points.mean(0) if name in ("zigzag", "line") else np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    size = max(x1 - x0, y1 - y0)
    direction = points[-1] - points[0]
    spell = SPELLS[name](center, size, direction)
    spells.append(CastSparkle(points))
    spells.append(spell)
    audio.play("cast")
    audio.play(name)
    toast.show(spell.name.upper() if name else "...fizzle", 1.2)
    if debug:
        print("shape:", name, {k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()})


class Audio:
    def __init__(self, synth: Synth | None) -> None:
        self.synth = synth
        self.sounds = make_sounds() if synth else {}

    def play(self, key) -> None:
        if self.synth is not None and key in self.sounds:
            self.synth.play(self.sounds[key])


class Prefs:
    def __init__(self) -> None:
        self.v = {k: settings.app_get(k, d, SECTION) for k, d in DEFAULTS.items()}

    def __getitem__(self, k):
        return self.v[k]

    def set(self, k, value) -> None:
        self.v[k] = value
        settings.app_put(k, value, SECTION)


def draw_panel(panel: Panel, img, feed: CameraFeed, prefs: Prefs, toast: Toast, state: dict) -> str | None:
    result = None
    panel.begin(img, "Settings", "Tab / Esc to close")
    feed.panel_section(panel, toast)
    panel.section("Spells")
    step = panel.choice("Sound", prefs["sound"])
    if step:
        keys = list(SOUND_LEVELS)
        prefs.set("sound", keys[(keys.index(prefs["sound"]) + step) % len(keys)])
    for key, label in (("skeleton", "Hand skeleton"), ("debug", "Shape info"), ("hud", "Help text + fps")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    if panel.toggle("Fullscreen", state["fullscreen"]):
        state["fullscreen"] = not state["fullscreen"]
        set_fullscreen(state["fullscreen"])
    panel.section("Actions")
    pressed = panel.buttons(["Save picture", "Reset camera"])
    if pressed == "Save picture":
        result = "save"
    elif pressed == "Reset camera":
        feed.reset()
        toast.show("Camera settings back to defaults")
    pressed = panel.buttons(["Switch camera", "Quit"] if feed.cam and not feed.is_file else ["Quit"])
    if pressed == "Switch camera":
        result = "switch"
    elif pressed == "Quit":
        result = "quit"
    panel.end()
    return result


class Demo:
    """--demo: draws each shape by itself (no hands needed), so you can see every spell."""

    ORDER = ["circle", "zigzag", "triangle", "line", "square", None]

    def __init__(self) -> None:
        self.i, self.t0, self.points, self.cast = 0, 0.0, None, False

    def update(self, t: float, w: int, h: int, pen_strokes: list) -> list:
        name = self.ORDER[self.i % len(self.ORDER)]
        if self.points is None:
            self.t0, self.cast = t, False
            size = 0.35 * h if name != "line" else 0.5 * w
            center = (w * 0.5, h * (0.5 if name not in ("zigzag", "line") else 0.6))
            self.points = example(name or "scribble", center, size, noise=2.0, seed=self.i)
            if name is None:
                self.points = self.points - self.points.mean(0) + center
        k = (t - self.t0) / 0.9  # draw it over 0.9 s, then cast, then wait for the spell
        n = int(min(1.0, k) * len(self.points))
        if k < 1:
            pen_strokes.append(self.points[:max(n, 2)])
            return []
        if t - self.t0 > 0.9 + 3.2:
            self.i, self.points = self.i + 1, None
        if not self.cast:
            self.cast = True
            return [self.points]
        return []


def run(source: str, cam, args, synth: Synth | None) -> str:
    try:
        feed = CameraFeed(source, cam, args, headless=args.headless)
    except RuntimeError as e:
        print(e)
        if cam and cam.kind == "phone":
            print("The phone camera only works while ./phone_cam.sh is running.")
        return "switch" if args.source is None else "quit"
    print("source:", feed.describe())
    prefs, pen, spells, audio = Prefs(), Pen(), [], Audio(synth)
    tracker = HandTracker(live=not feed.is_file)
    panel, toast = Panel(), Toast()
    demo = Demo() if args.demo else None
    state = {"fullscreen": False}
    fx, writer, sized_for, result = None, None, None, "quit"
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
            if fx is None or (fx.w, fx.h) != (w, h):
                fx = FX(w, h)
            if synth is not None:
                synth.volume = SOUND_LEVELS.get(prefs["sound"], 0.7)
                synth.enabled = synth.volume > 0

            hands = tracker.detect(frame, t * 1000)
            finished = pen.update(hands, t)
            drawing = pen.drawing()
            if demo:
                finished += demo.update(t, w, h, drawing)
            for pts in finished:
                if len(pts) > 5:
                    cast(pts, spells, audio, toast, prefs["debug"])

            fx.reset()
            for s in spells:
                s.update(dt)
                s.draw(fx)
            spells = [s for s in spells if not s.done]
            out = finish(frame, fx)
            if drawing:
                out = render_strokes(out, [Stroke(chaikin(p), GOLD, 7) for p in drawing], glow=1.2)
            for hand in hands:
                if prefs["skeleton"]:
                    draw_skeleton(out, hand.points, CONNECTIONS)
                st = pen.pinch.get(hand.label)
                draw_cursor(out, hand.points[4], hand.points[8], hand.pinch_point, bool(st and st.down))

            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), feed.file_fps or 30.0, (w, h))
                frame_out = out.copy()
                toast.draw(frame_out)
                writer.write(frame_out)
            if args.headless:
                continue

            picture = out.copy()
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            if toast.msg and time.monotonic() < toast.until:  # spell name, big, in the middle
                tw = cv2.getTextSize(toast.msg, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 2)[0][0]
                text(out, toast.msg, ((w - tw) // 2, 90), 1.3, ACCENT)
            if prefs["hud"]:
                text(out, "Pinch to draw, let go to cast:  circle = fire   zigzag = lightning   triangle = shield"
                          "   line = wind   square = ice", (10, h - 34), 0.45, GREY)
                text(out, f"{fps:4.1f} fps   1-5 test spells   Tab settings   s save   q quit", (10, h - 12), 0.5)

            action = None
            if panel.open:
                action = draw_panel(panel, out, feed, prefs, toast, state)
            elif panel.corner_button(out):
                panel.open = True
            panel.take_click()

            if sized_for != (w, h) and not state["fullscreen"]:
                fit_window(out)
                sized_for = (w, h)
            cv2.imshow(WINDOW, out)
            k = cv2.waitKey(1) & 0xFF

            if action == "save" or k == ord("s"):
                name = snapshot_name("spells", "png")
                cv2.imwrite(name, picture)
                print("saved", name)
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
            elif k in HOTKEYS:  # test a spell without drawing
                pts = example(HOTKEYS[k], (w / 2, h / 2), 0.35 * h if HOTKEYS[k] != "line" else 0.5 * w, noise=1.0)
                cast(pts, spells, audio, toast, prefs["debug"])
            elif k in (9, ord("o")):
                panel.open = not panel.open
            elif feed.handle_key(k, toast):
                pass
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
        if writer:
            writer.release()
        if state["fullscreen"]:
            set_fullscreen(False)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw a shape in the air to cast a spell.")
    ap.add_argument("source", nargs="?", help="camera number, stream URL or video file (default: choose in a window)")
    ap.add_argument("--demo", action="store_true", help="draw and cast every spell automatically")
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
