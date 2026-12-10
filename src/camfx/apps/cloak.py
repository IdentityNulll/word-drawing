"""Invisibility cloak: hold up a peace sign and fade out of the picture.

It learns your room on its own (wherever you aren't standing), and paints it over you. For a
perfect cloak press c, step out of the picture for 3 seconds, and it captures the empty room.

  hold ✌ (or Space)   vanish / reappear, with a shimmering outline
  floating hands       setting: your body disappears but your hands stay visible

Run:
  uv run cloak                   pick a camera in a window
  uv run cloak 10                phone camera directly
  uv run cloak clip.mp4 --invisible --out result.mp4 --headless     try it on a video

Keys:  Space vanish / reappear   c capture the empty room   x forget the room   Tab settings
       s save picture   q quit   v switch camera   f fullscreen   r / e rotate   m mirror
       k clean-up   l phone lens   d show the body cut-out   Esc
"""

import argparse
import time

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camapp import CameraFeed, Toast, set_fullscreen
from camfx.core.camera import quiet_native_logs
from camfx.effects.cloak_fx import Room, cloak, hands_mask, make_sounds
from camfx.effects.gesture_ctl import classify
from camfx.core.hands import HandTracker
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.core.segment import PersonSegmenter
from camfx.core.sound import Synth
from camfx.core.ui import ACCENT, GREY, Panel, text
from camfx.paths import snapshot_name

SECTION = "cloak"
DEFAULTS = {"mode": "Full body", "shimmer": True, "sound": "70%", "debug": False, "hud": True}
MODES = ["Full body", "Floating hands"]
SOUND_LEVELS = {"Off": 0.0, "30%": 0.3, "50%": 0.5, "70%": 0.7, "100%": 1.0}
SIGN_HOLD = 0.7   # seconds of ✌ to toggle
FADE = 0.8        # seconds to fade out / in
COUNTDOWN = 3.0   # seconds to step out before capturing the empty room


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


class Cloak:
    """Visible <-> invisible, with a fade, toggled by a held peace sign."""

    def __init__(self, invisible: bool = False) -> None:
        self.target = 1.0 if invisible else 0.0
        self.amount = self.target
        self.sign_since = None
        self.sign_fired = False

    def toggle(self) -> str:
        self.target = 0.0 if self.target > 0.5 else 1.0
        return "vanish" if self.target > 0.5 else "appear"

    def update(self, hands, t: float, dt: float) -> str | None:
        event = None
        sign = any(classify(h) == "two" for h in hands)
        if sign:
            if self.sign_since is None:
                self.sign_since = t
            if not self.sign_fired and t - self.sign_since >= SIGN_HOLD:
                self.sign_fired = True
                event = self.toggle()
        else:
            self.sign_since, self.sign_fired = None, False
        step = dt / FADE
        self.amount = min(self.target, self.amount + step) if self.target > self.amount else max(self.target, self.amount - step)
        return event


def draw_panel(panel: Panel, img, feed: CameraFeed, prefs: Prefs, toast: Toast, state: dict) -> str | None:
    result = None
    panel.begin(img, "Settings", "Tab / Esc to close")
    feed.panel_section(panel, toast)
    panel.section("Cloak")
    step = panel.choice("Invisible", prefs["mode"])
    if step:
        prefs.set("mode", MODES[(MODES.index(prefs["mode"]) + step) % len(MODES)] if prefs["mode"] in MODES else MODES[0])
    if panel.toggle("Shimmering outline", prefs["shimmer"]):
        prefs.set("shimmer", not prefs["shimmer"])
    step = panel.choice("Sound", prefs["sound"])
    if step:
        keys = list(SOUND_LEVELS)
        prefs.set("sound", keys[(keys.index(prefs["sound"]) + step) % len(keys)])
    panel.section("Show")
    for key, label in (("debug", "Body cut-out"), ("hud", "Help text + fps")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    if panel.toggle("Fullscreen", state["fullscreen"]):
        state["fullscreen"] = not state["fullscreen"]
        set_fullscreen(state["fullscreen"])
    panel.section("Actions")
    pressed = panel.buttons(["Capture empty room", "Forget room"])
    if pressed == "Capture empty room":
        result = "capture"
    elif pressed == "Forget room":
        result = "forget"
    pressed = panel.buttons(["Save picture", "Reset settings"])
    if pressed == "Save picture":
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
    prefs, clk = Prefs(), Cloak(invisible=args.invisible)
    sounds = make_sounds() if synth else {}
    live = not feed.is_file
    tracker, segmenter = HandTracker(live=live), PersonSegmenter(live=live)
    panel, toast = Panel(), Toast()
    state = {"fullscreen": False}
    room, writer, sized_for, result = None, None, None, "quit"
    capture_at, capture_frames = None, []
    fps, last, prev_t = 0.0, time.perf_counter(), None
    started = time.monotonic()
    if not args.headless:
        ensure_window()
        cv2.setMouseCallback(WINDOW, panel.on_mouse)

    def play(name):
        if synth is not None and name in sounds:
            synth.play(sounds[name])

    try:
        while args.seconds is None or time.monotonic() - started < args.seconds:
            status, frame, t = feed.read()
            if status != "frame":
                result = status if status in ("quit", "switch") else "quit"
                break
            dt = min(0.1, t - prev_t) if prev_t is not None else 1 / 30
            prev_t = t
            h, w = frame.shape[:2]
            if room is None or (room.w, room.h) != (w, h):
                room = Room(w, h)  # new camera / rotation: start learning again
            if synth is not None:
                synth.volume = SOUND_LEVELS.get(prefs["sound"], 0.7)
                synth.enabled = synth.volume > 0

            hands = tracker.detect(frame, t * 1000)
            mask = segmenter.detect(frame, t * 1000)
            if mask is not None and mask.shape != (h, w):
                mask = None

            # capturing the empty room: count down, then grab a dozen frames
            if capture_at is not None:
                if t >= capture_at:
                    capture_frames.append(frame.copy())
                    if len(capture_frames) >= 12:
                        room.capture(capture_frames)
                        capture_at, capture_frames = None, []
                        toast.show("Room captured: come back in!", 2)
            else:
                room.learn(frame, mask)

            event = clk.update(hands, t, dt)
            if event:
                play(event)
                toast.show("Now you see me..." if event == "vanish" else "...now you don't? Back again!", 1.5)
            bg = room.picture()
            hm = hands_mask(hands, w, h) if prefs["mode"] == "Floating hands" else None
            out = cloak(frame, bg, mask, clk.amount, hm, prefs["shimmer"], t)

            if prefs["debug"] and mask is not None:
                small = cv2.resize((mask * 255).astype(np.uint8), (w // 4, h // 4))
                out[40:40 + h // 4, 10:10 + w // 4] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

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
            if capture_at is not None:  # big countdown
                left = capture_at - t
                msg = f"Step out of the picture!  {int(left) + 1}" if left > 0 else "Capturing..."
                tw = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0][0]
                text(out, msg, ((w - tw) // 2, h // 2), 1.2, (80, 220, 255))
            if prefs["hud"]:
                state_txt = "INVISIBLE" if clk.target > 0.5 else "VISIBLE"
                text(out, f"{state_txt}   hold a peace sign (or Space) to {'reappear' if clk.target > 0.5 else 'vanish'}",
                     (10, 28), 0.6, ACCENT)
                cov = room.coverage()
                hint = "" if cov > 0.97 else "  -  press c and step out for a perfect cloak"
                text(out, f"room learned {cov * 100:.0f}%{hint}", (10, h - 34), 0.45, GREY)
                text(out, f"{fps:4.1f} fps   Space vanish   c capture room   Tab settings   q quit", (10, h - 12), 0.5)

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
                name = snapshot_name("cloak", "png")
                cv2.imwrite(name, picture)
                toast.show(f"Saved {name}")
            if action == "capture" or k == ord("c"):
                capture_at, capture_frames = t + COUNTDOWN, []
                panel.open = False
            if action == "forget" or k == ord("x"):
                room.forget()
                toast.show("Forgot the room: learning it again")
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
                play(clk.toggle())
            elif feed.handle_key(k, toast):
                room = None  # the picture turned: learn the room again
            elif k == ord("v") and args.source is None:
                result = "switch"
                break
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
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Invisibility cloak: fade out of the picture.")
    ap.add_argument("source", nargs="?", help="camera number, stream URL or video file (default: choose in a window)")
    ap.add_argument("--invisible", action="store_true", help="start invisible")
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
