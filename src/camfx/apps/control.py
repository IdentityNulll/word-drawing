"""Control your PC with hand gestures (GNOME on Wayland): workspaces, apps, media, volume, zoom,
screenshots and an air mouse. A small preview window shows what it sees.

Always on: every gesture works as soon as it starts. p pauses everything. Prefer a safety catch?
Press a for "arm with palm" mode: hold up an OPEN PALM for 1 second to arm it; it stays armed for
6 seconds after your last gesture, then sleeps again (while asleep, your hands do nothing).

  3 fingers  swipe left / right     next / previous workspace     (n flips the direction)
  3 fingers  swipe up / down        open / close the overview
  2 fingers  swipe left / right     switch app (Alt+Tab)
  fist held still                   play / pause media
  pinch like OK, move up / down     volume up / down
  thumbs up / down held             maximize / minimize the window
  both hands pinch, spread/squeeze  zoom in / out (Ctrl + / Ctrl -)
  both hands "L" frame              screenshot
  rock sign held                    air mouse on/off: your index knuckle moves the pointer,
                                    pinch = click (hold the pinch to drag)

Run:
  uv run control                 pick a camera, then control
  uv run control 10              phone camera directly
  uv run control --dry-run       show what it would do, without pressing anything

Keys (in the preview window): p pause   a always on / arm with palm   n flip swipe direction
                              b bigger / smaller preview   d hand skeleton   q quit
"""

import argparse
import time

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camapp import CameraFeed
from camfx.core.camera import quiet_native_logs
from camfx.effects.gesture_ctl import COMBOS, LABELS, GestureControl
from camfx.core.hands import CONNECTIONS, HandTracker
from camfx.effects.neon import draw_skeleton
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, window_closed
from camfx.core.sound import SR, Synth
from camfx.core.ui import ACCENT, GREY, text
from camfx.core.vinput import DryRun, VirtualInput

SECTION = "control"
SIZES = [480, 720]  # preview width


def blip(freqs, seconds=0.12, gain=0.35) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * f * t) for f in freqs) * np.exp(-t * 18)
    return (x / max(np.abs(x).max(), 1e-6) * gain).astype(np.float32)


SOUNDS = {"armed": blip((660, 990), 0.25), "action": blip((880,), 0.08, 0.25),
          "mouse_on": blip((520, 780, 1040), 0.3), "mouse_off": blip((780, 520), 0.25)}
STATUS_COLORS = {"asleep": (170, 170, 170), "armed": (120, 255, 140), "on": (120, 255, 140),
                 "mouse": (60, 190, 255), "paused": (90, 90, 255)}


def draw_status(img, gc: GestureControl, t: float, paused: bool, natural: bool) -> None:
    h, w = img.shape[:2]
    if paused:
        state, line = "paused", "PAUSED   (p to resume)"
    elif gc.mouse:
        state, line = "mouse", "AIR MOUSE   pinch = click   rock = exit"
    elif gc.always_on:
        state, line = "on", "ON   (p pause, a arm-mode)"
    elif gc.armed(t):
        state, line = "armed", f"ARMED   {gc.armed_until - t:3.1f}s"
    else:
        state, line = "asleep", "ASLEEP   hold up an open palm"
    color = STATUS_COLORS[state]
    cv2.rectangle(img, (0, 0), (w, 34), (20, 20, 20), -1)
    text(img, line, (10, 23), 0.6, color)
    if state == "asleep" and gc.arm_progress > 0:  # arming bar
        cv2.rectangle(img, (0, 30), (int(w * gc.arm_progress), 34), (120, 255, 140), -1)
    if state == "armed":
        left = (gc.armed_until - t) / 6.0
        cv2.rectangle(img, (0, 30), (int(w * left), 34), color, -1)
    text(img, f"swipe: {'natural' if natural else 'classic'}", (w - 135, 23), 0.45, GREY)


def main() -> None:
    ap = argparse.ArgumentParser(description="Control your PC with hand gestures.")
    ap.add_argument("source", nargs="?", help="camera number or stream URL (default: choose in a window)")
    ap.add_argument("--dry-run", action="store_true", help="only show what it would do; press nothing")
    ap.add_argument("--no-sound", action="store_true", help="no beeps")
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe / OpenCV start-up logs")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="force a rotation for this run")
    ap.add_argument("--no-mirror", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--clean", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.verbose:
        quiet_native_logs()

    if args.source is not None:
        cam = camera_by_index(int(args.source)) if args.source.isdigit() else None
        source = args.source
    else:
        cam = choose_camera()
        if cam is None:
            return
        source = str(cam.index)
    try:
        feed = CameraFeed(source, cam, args)
    except RuntimeError as e:
        print(e)
        return
    print("source:", feed.describe())

    try:
        out = DryRun() if args.dry_run else VirtualInput()
    except OSError as e:
        print(f"Can't create the virtual keyboard ({e}). Is /dev/uinput writable? Running as --dry-run.")
        out = DryRun()
    synth = None
    if not args.no_sound:
        synth = Synth()
        if synth.error:
            synth = None

    natural = settings.app_get("natural", True, SECTION)
    always_on = settings.app_get("always_on", True, SECTION)
    width = settings.app_get("preview", SIZES[0], SECTION)
    gc = GestureControl(natural=natural, always_on=always_on)
    tracker = HandTracker(live=True)
    paused, skeleton = False, False
    toast, toast_until = "", 0.0
    ensure_window()
    sized = None
    print(__doc__.split("Run:")[0])
    print("dry run: nothing will be pressed\n" if args.dry_run else "")

    try:
        while True:
            status, frame, t = feed.read()
            if status != "frame":
                break
            hands = tracker.detect(frame, t * 1000)
            if not paused:
                actions, move = gc.update(hands, t, tracker.result_ts)
            else:
                actions, move = [], None
            for a in actions:
                if a in COMBOS:
                    out.combo(*COMBOS[a])
                elif a == "mouse_down":
                    out.button(True)
                elif a == "mouse_up":
                    out.button(False)
                if LABELS.get(a):
                    toast, toast_until = LABELS[a], t + 1.2
                    print(f"{time.strftime('%H:%M:%S')}  {LABELS[a]}" + (f"   ({'+'.join(COMBOS[a])})" if a in COMBOS else ""))
                if synth and a in SOUNDS:
                    synth.play(SOUNDS[a])
                elif synth and a in COMBOS:
                    synth.play(SOUNDS["action"])
            if move is not None:
                out.move(*move)

            # --- small preview ---
            h, w = frame.shape[:2]
            pw = width if w >= h else int(width * 0.6)
            ph = int(h * pw / w)
            view = cv2.resize(frame, (pw, ph))
            s = pw / w
            for hand in hands:
                pts = hand.points * s
                if skeleton:
                    draw_skeleton(view, pts, CONNECTIONS)
                ht = gc.hands.get(hand.label)
                if ht:
                    x, y = np.round(pts[0]).astype(int)
                    text(view, ht.pose, (x - 20, min(ph - 8, y + 22)), 0.55, ACCENT)
            draw_status(view, gc, t, paused, gc.natural)
            if toast and t < toast_until:
                tw = cv2.getTextSize(toast, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
                text(view, toast, ((pw - tw) // 2, ph // 2), 0.9, (255, 255, 255))
            text(view, "p pause  a mode  n flip  b size  q quit", (8, ph - 8), 0.42, GREY)
            if sized != (pw, ph):
                cv2.resizeWindow(WINDOW, pw, ph)
                sized = (pw, ph)
            cv2.imshow(WINDOW, view)

            # Only keys the gestures never press (no Esc / Tab / h / arrows), so it can't react to itself.
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q") or window_closed():
                break
            elif k == ord("p"):
                paused = not paused
                if paused:
                    gc.armed_until, gc.mouse = 0.0, False
                    out.button(False)
            elif k == ord("a"):
                gc.always_on = not gc.always_on
                gc.armed_until = 0.0
                settings.app_put("always_on", gc.always_on, SECTION)
                toast, toast_until = ("Always on" if gc.always_on else "Arm with palm"), t + 1.2
                print("mode:", "always on" if gc.always_on else "arm with an open palm")
            elif k == ord("n"):
                gc.natural = not gc.natural
                settings.app_put("natural", gc.natural, SECTION)
            elif k == ord("b"):
                width = SIZES[(SIZES.index(width) + 1) % len(SIZES)] if width in SIZES else SIZES[0]
                settings.app_put("preview", width, SECTION)
            elif k == ord("d"):
                skeleton = not skeleton
    finally:
        out.close()  # releases any key / button still held, removes the virtual devices
        feed.release()
        tracker.close()
        if synth is not None:
            synth.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
