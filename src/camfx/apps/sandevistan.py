"""Sandevistan: stop time around you, and leave a trail of coloured afterimages when you move.

  1. Pinch with BOTH hands and pull them apart: a box appears between your fingers
  2. Let go: time stops. Outside the box the picture freezes; inside, you stay live and every
     move leaves coloured copies of you behind (cyan -> blue -> purple -> red -> pink ...)
  3. Pinch with both hands again to resize the box; make it small and let go to close it
  Space: the effect on the whole screen, no box (press again to stop)

Run:
  uv run sandevistan             pick a camera in a window
  uv run sandevistan 10          phone camera directly

Keys:  Space whole-screen on/off   c close   Tab settings   s save picture   q quit
       v switch camera   f fullscreen   r / e rotate   m mirror   k clean-up   l phone lens
       h hand skeleton   d show the body cut-out   Esc leave fullscreen / close panel / quit
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camapp import CameraFeed, Toast, set_fullscreen
from camfx.core.camera import quiet_native_logs
from camfx.core.hands import CONNECTIONS, HandTracker, OneEuro, Pinch
from camfx.effects.neon import draw_skeleton
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.core.segment import PersonSegmenter
from camfx.core.sound import Synth
from camfx.core.ui import GREY, Panel, text
from camfx.paths import snapshot_name

SECTION = "sandevistan"
DEFAULTS = {
    "background": "Green", "length": "Normal", "spacing": "Normal", "freeze": True,
    "sound": "70%", "skeleton": False, "debug": False, "hud": True,
}
BACKGROUNDS = ["Green", "Room", "Dark"]
LENGTHS = {"Short": 6, "Normal": 12, "Long": 20}    # how many afterimages
SPACINGS = {"Tight": 2, "Normal": 3, "Wide": 5}     # frames between afterimages
SOUND_LEVELS = {"Off": 0.0, "30%": 0.3, "50%": 0.5, "70%": 0.7, "100%": 1.0}

BOX = (90, 255, 90)  # box outline colour (BGR)
MIN_BOX = 0.15       # a box smaller than this (x frame height) closes / doesn't open
LOCK_BLACK = 0.12    # seconds of black inside the box when time stops
FADE_IN = 0.35       # then the background fades in


class Ghost:
    """One afterimage: a tinted, posterized copy of your body at one moment."""

    def __init__(self, x: int, y: int, img: np.ndarray, mask: np.ndarray) -> None:
        self.x, self.y, self.img, self.mask = x, y, img, mask


def make_ghost(frame: np.ndarray, mask: np.ndarray, hue: int):
    m = (mask > 0.5).astype(np.uint8)
    if m.sum() < 800:
        return None
    x, y, w, h = cv2.boundingRect(m)
    crop, mc = frame[y:y + h, x:x + w], m[y:y + h, x:x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    poster = (gray // 52) * 52 + 26                       # 5 flat shades: a cel-shaded look
    value = (90 + poster.astype(np.float32) * 0.65).clip(0, 255).astype(np.uint8)
    edge = mc - cv2.erode(mc, np.ones((3, 3), np.uint8), iterations=2)
    value[edge > 0] = (value[edge > 0] * 0.4).astype(np.uint8)  # dark outline around each copy
    hsv = cv2.merge([np.full_like(value, hue % 180), np.full_like(value, 210), value])
    return Ghost(x, y, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), mc)


def paste(dst: np.ndarray, ox: int, oy: int, ghost: Ghost) -> None:
    """Copy a ghost into dst, where dst's top-left corner is frame position (ox, oy)."""
    h, w = dst.shape[:2]
    gx0, gy0 = ghost.x - ox, ghost.y - oy
    gh, gw = ghost.mask.shape
    x0, y0 = max(0, gx0), max(0, gy0)
    x1, y1 = min(w, gx0 + gw), min(h, gy0 + gh)
    if x1 <= x0 or y1 <= y0:
        return
    src = (slice(y0 - gy0, y1 - gy0), slice(x0 - gx0, x1 - gx0))
    cv2.copyTo(ghost.img[src], ghost.mask[src], dst[y0:y1, x0:x1])


_green_cache: dict = {}


def green_screen(w: int, h: int) -> np.ndarray:
    """A bright green backdrop, lighter in the middle (like a lit studio wall)."""
    if (w, h) not in _green_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h * 0.45) / (h / 2)) ** 2)
        k = np.clip(1 - 0.45 * r, 0.35, 1)[..., None]
        _green_cache[(w, h)] = (np.array([70, 215, 60], np.float32) * k).astype(np.uint8)
    return _green_cache[(w, h)]


class Sandevistan:
    """The box, the frozen world, the afterimages. update() returns events: "lock", "close"."""

    def __init__(self) -> None:
        self.state = "idle"     # idle -> drawing -> active (-> resizing -> active / idle)
        self.box = None         # (x0, y0, x1, y1)
        self.frozen = None      # the world outside the box, at the moment time stopped
        self.ghosts: deque = deque()
        self.t_lock = 0.0
        self.frame_no = 0
        self.full = False       # Space mode: whole screen, nothing frozen
        self.pinch: dict = {}
        self.filters: dict = {}
        self.centroid = None
        self.motion = 0.0       # 0..1, how fast you're moving (for the swish sound)

    @property
    def active(self) -> bool:
        return self.state in ("active", "resizing")

    def _pinch_points(self, hands, t) -> list:
        points = []
        for hand in hands:
            p = self.pinch.setdefault(hand.label, Pinch())
            if p.update(hand.pinch_ratio):
                f = self.filters.setdefault(hand.label, OneEuro(1.0, 0.02))
                points.append(f(hand.pinch_point.astype(np.float32), t))
        return points

    @staticmethod
    def _box_from(a, b, w, h):
        x0, x1 = sorted((int(a[0]), int(b[0])))
        y0, y1 = sorted((int(a[1]), int(b[1])))
        return max(0, x0), max(0, y0), min(w, x1), min(h, y1)

    def _big_enough(self, h: int) -> bool:
        x0, y0, x1, y1 = self.box
        return min(x1 - x0, y1 - y0) >= MIN_BOX * h

    def start(self, frame, box, t, freeze: bool) -> None:
        self.state, self.box, self.t_lock = "active", box, t
        self.frozen = frozen_look(frame) if freeze else None
        self.ghosts.clear()

    def stop(self) -> None:
        self.state, self.box, self.frozen, self.full = "idle", None, None, False
        self.ghosts.clear()

    def update(self, hands, frame, mask, t, dt, prefs) -> list:
        h, w = frame.shape[:2]
        events = []
        pins = self._pinch_points(hands, t)
        two = len(pins) >= 2

        if self.full:
            pass  # Space mode ignores pinches
        elif self.state == "idle" and two:
            self.state = "drawing"
        elif self.state == "drawing":
            if two:
                self.box = self._box_from(pins[0], pins[1], w, h)
            elif self.box and self._big_enough(h):
                self.start(frame, self.box, t, prefs["freeze"])
                events.append("lock")
            else:
                self.state, self.box = "idle", None
        elif self.state == "active" and two:
            self.state = "resizing"
        elif self.state == "resizing":
            if two:
                self.box = self._box_from(pins[0], pins[1], w, h)
            elif self._big_enough(h):
                self.state = "active"
            else:
                self.stop()
                events.append("close")

        # afterimages + how fast you move
        if self.active and mask is not None:
            self.frame_no += 1
            if self.frame_no % SPACINGS.get(prefs["spacing"], 3) == 0:
                hue = int(95 + 40 * (t - self.t_lock))  # cyan -> blue -> purple -> red -> pink -> ...
                g = make_ghost(frame, mask, hue)
                if g is not None:
                    self.ghosts.append(g)
                    while len(self.ghosts) > LENGTHS.get(prefs["length"], 12):
                        self.ghosts.popleft()
            m = cv2.moments((mask[::4, ::4] > 0.5).astype(np.uint8), binaryImage=True)
            if m["m00"] > 50:
                c = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) * 4
                if self.centroid is not None:
                    speed = float(np.linalg.norm(c - self.centroid)) / max(dt, 1e-3) / h
                    self.motion = 0.7 * self.motion + 0.3 * min(1.0, max(0.0, (speed - 0.15) * 1.5))
                self.centroid = c
        else:
            self.motion *= 0.8
            self.centroid = None
        return events


def frozen_look(frame: np.ndarray) -> np.ndarray:
    """The stopped world: a little faded and cold."""
    gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(frame, 0.55, gray, 0.45, 0)
    return cv2.addWeighted(out, 0.9, np.full_like(out, (60, 25, 0)), 0.1, 0)  # slight blue tint


def render(frame, mask, sv: Sandevistan, prefs, t) -> np.ndarray:
    h, w = frame.shape[:2]
    if not sv.active:
        out = frame.copy()
        if sv.state == "drawing" and sv.box:
            x0, y0, x1, y1 = sv.box
            color = BOX if sv._big_enough(h) else (90, 90, 255)  # red-ish: too small to open
            cv2.rectangle(out, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
        return out

    base = sv.frozen.copy() if sv.frozen is not None else frame.copy()
    x0, y0, x1, y1 = sv.box
    if x1 - x0 < 2 or y1 - y0 < 2:
        return base
    age = t - sv.t_lock
    inside = frame[y0:y1, x0:x1]
    if age < LOCK_BLACK:
        base[y0:y1, x0:x1] = 0
    else:
        bw, bh = x1 - x0, y1 - y0
        bg = prefs["background"]
        if bg == "Green":
            room = green_screen(bw, bh).copy()
        elif bg == "Dark":
            room = np.full_like(inside, 12)
        else:
            room = cv2.convertScaleAbs(inside, alpha=0.6)
        fade = min(1.0, (age - LOCK_BLACK) / FADE_IN)
        if fade < 1:
            room = cv2.convertScaleAbs(room, alpha=fade)
        for g in sv.ghosts:  # oldest first, so newer copies end up on top
            paste(room, x0, y0, g)
        if mask is not None:  # the live you, on top of everything
            person = (mask[y0:y1, x0:x1] > 0.5).astype(np.uint8)
            cv2.copyTo(inside, person, room)
        else:
            room = inside.copy()
        base[y0:y1, x0:x1] = room
    if not sv.full:
        cv2.rectangle(base, (x0, y0), (x1 - 1, y1 - 1), BOX, 2, cv2.LINE_AA)
    return base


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

    panel.section("Effect")
    for key, options in (("background", BACKGROUNDS), ("length", list(LENGTHS)), ("spacing", list(SPACINGS))):
        label = {"background": "Background", "length": "Trail length", "spacing": "Trail spacing"}[key]
        step = panel.choice(label, prefs[key])
        if step:
            prefs.set(key, _cycle(options, prefs[key], step))
    if panel.toggle("Freeze outside the box", prefs["freeze"]):
        prefs.set("freeze", not prefs["freeze"])
    step = panel.choice("Sound", prefs["sound"])
    if step:
        prefs.set("sound", _cycle(list(SOUND_LEVELS), prefs["sound"], step))

    panel.section("Show")
    for key, label in (("skeleton", "Hand skeleton"), ("debug", "Body cut-out"), ("hud", "Help text + fps")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    if panel.toggle("Fullscreen", state["fullscreen"]):
        state["fullscreen"] = not state["fullscreen"]
        set_fullscreen(state["fullscreen"])

    panel.section("Actions")
    pressed = panel.buttons(["Save picture", "Reset camera", "Reset effect"])
    if pressed == "Save picture":
        result = "save"
    elif pressed == "Reset camera":
        feed.reset()
        toast.show("Camera settings back to defaults")
    elif pressed == "Reset effect":
        prefs.reset()
        toast.show("Effect back to defaults")
    pressed = panel.buttons(["Switch camera", "Quit"] if feed.cam and not feed.is_file else ["Quit"])
    if pressed == "Switch camera":
        result = "switch"
    elif pressed == "Quit":
        result = "quit"
    panel.end()
    return result


def save_picture(img, toast: Toast) -> None:
    name = snapshot_name("sandevistan", "png")
    cv2.imwrite(name, img)
    toast.show(f"Saved {name}")


def run(source: str, cam, args, synth: Synth | None) -> str:
    try:
        feed = CameraFeed(source, cam, args, headless=args.headless)
    except RuntimeError as e:
        print(e)
        if cam and cam.kind == "phone":
            print("The phone camera only works while ./phone_cam.sh is running.")
        return "switch" if args.source is None else "quit"
    print("source:", feed.describe())
    prefs, sv = Prefs(), Sandevistan()
    live = not feed.is_file
    tracker, segmenter = HandTracker(live=live), PersonSegmenter(live=live)
    panel, toast = Panel(), Toast()
    state = {"fullscreen": False}
    writer, sized_for, result = None, None, "quit"
    fps, last, prev_t = 0.0, time.perf_counter(), None
    started = time.monotonic()
    if args.full:
        sv.full = True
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
            if sv.full and not sv.active:
                sv.start(frame, (0, 0, w, h), t, freeze=False)
                if synth:
                    synth.play(synth.slow_in)

            hands = tracker.detect(frame, t * 1000)
            mask = segmenter.detect(frame, t * 1000)
            if mask is not None and mask.shape[:2] != (h, w):  # just rotated: wait for a fresh mask
                mask = None
            events = sv.update(hands, frame, mask, t, dt, prefs)
            out = render(frame, mask, sv, prefs, t)

            if synth is not None:
                synth.volume = SOUND_LEVELS.get(prefs["sound"], 0.7)
                synth.enabled = synth.volume > 0
                synth.levels["drone"] = 0.8 if sv.active else 0.0
                synth.levels["motion"] = 0.7 * sv.motion if sv.active else 0.0
                if "lock" in events:
                    synth.play(synth.slow_in)
                if "close" in events:
                    synth.play(synth.slow_out)

            if prefs["skeleton"]:
                for hand in hands:
                    draw_skeleton(out, hand.points, CONNECTIONS)
            if prefs["debug"] and mask is not None:
                small = cv2.resize((mask * 255).astype(np.uint8), (w // 4, h // 4))
                out[10:10 + h // 4, 10:10 + w // 4] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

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
                if sv.state == "idle":
                    tip = "Pinch with both hands and pull apart to draw a box. Space = whole screen"
                elif sv.state == "drawing":
                    tip = "Let go to stop time" if sv.box and sv._big_enough(h) else "Pull your hands further apart"
                elif sv.state == "resizing":
                    tip = "Let go: keep this size. Make it small to close"
                else:
                    tip = "Move! Pinch both hands again to resize or close. c = close"
                text(out, tip, (10, h - 34), 0.45, GREY)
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
            elif k == ord(" "):
                if sv.active:
                    sv.stop()
                    if synth:
                        synth.play(synth.slow_out)
                else:
                    sv.full = True  # starts on the next frame
            elif k == ord("c") and sv.active:
                sv.stop()
                if synth:
                    synth.play(synth.slow_out)
            elif feed.handle_key(k, toast):
                sv.stop()  # the picture turned: the box and frozen world no longer fit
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
    ap = argparse.ArgumentParser(description="Sandevistan: stop time, leave a trail of afterimages.")
    ap.add_argument("source", nargs="?", help="camera number, stream URL or video file (default: choose in a window)")
    ap.add_argument("--full", action="store_true", help="start with the effect on the whole screen")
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
