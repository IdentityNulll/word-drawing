"""Pinch to draw glowing neon lines in the air.

Pinch thumb + index together = pen down, open them = pen up. Both hands can draw.

Run:
  uv run draw                    pick a camera in a window (laptop / phone / external webcam)
  uv run draw 0                  skip the picker: use /dev/video0 directly
  uv run draw --rotate 0         force a rotation for this run
  uv run draw clip.mp4 --out result.mp4 --headless     run on a recorded video

Settings: press Tab (or click "Settings" top-right) for the settings panel. Everything you change
there is saved: camera things (rotation, mirror, clean-up) per camera, the drawing look for all.

Keys:  Tab settings   z undo   c clear   s save picture   q quit
       r / e rotate right / left   m mirror   k clean-up   l phone lens   v switch camera
       n next colour   [ ] thinner / thicker   g glow   h hand skeleton   d pinch numbers
       f fullscreen   Esc leave fullscreen / close panel / quit
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camera import Cleaner, describe, open_camera, quiet_native_logs
from camfx.core.hands import CONNECTIONS, INDEX_TIP, THUMB_TIP, HandTracker, OneEuro, Pinch
from camfx.effects.neon import PALETTE, TUBE_WIDTH, Stroke, chaikin, draw_cursor, draw_skeleton, render_strokes
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.core.ui import ACCENT, Panel, text
from camfx.paths import snapshot_name

ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
LOST_GRACE = 0.25  # seconds a hand may vanish (tracking blip) before its stroke is ended
MIN_STEP = 2.0     # pixels the pen must move before a new point is stored

# Levels for the settings panel.
PINCH_LEVELS = {  # name: (start drawing below, stop drawing above) thumb-index distance / hand size
    "Low": (0.22, 0.35),     # fingers must really touch
    "Normal": (0.30, 0.45),
    "High": (0.38, 0.55),    # a loose pinch already draws
}
SMOOTHING_LEVELS = {  # name: One Euro (min_cutoff, beta): lower cutoff = smoother but laggier
    "Low": (3.0, 0.03),
    "Normal": (1.5, 0.02),
    "High": (0.7, 0.01),
}
GLOW_LEVELS = {"Off": 0.0, "Soft": 0.6, "Normal": 1.0, "Strong": 1.8}
COLORS = list(PALETTE)

# Drawing look, shared by every camera. Saved under "app" in settings.json.
APP_DEFAULTS = {
    "color": "Lime",
    "width": TUBE_WIDTH,
    "glow": "Normal",
    "pinch": "Normal",
    "smoothing": "Normal",
    "skeleton": False,
    "debug": False,
    "hud": True,
}


def cycle(options: list, current, step: int):
    i = options.index(current) if current in options else 0
    return options[(i + step) % len(options)]


class HandState:
    def __init__(self, pinch: tuple, smoothing: tuple) -> None:
        self.pinch = Pinch()
        self.filter = OneEuro()
        self.apply(pinch, smoothing)
        self.last_seen = 0.0
        self.stroke: list[np.ndarray] | None = None
        self.style = (PALETTE["Lime"], TUBE_WIDTH)  # colour + width the current stroke started with

    def apply(self, pinch: tuple, smoothing: tuple) -> None:
        self.pinch.START, self.pinch.RELEASE = pinch
        self.filter.min_cutoff, self.filter.beta = smoothing


class Canvas:
    def __init__(self) -> None:
        self.strokes: list[Stroke] = []  # finished, already smoothed
        self.hands: dict[str, HandState] = {}
        self.pinch = PINCH_LEVELS["Normal"]
        self.smoothing = SMOOTHING_LEVELS["Normal"]
        self.style = (PALETTE["Lime"], TUBE_WIDTH)

    def configure(self, pinch: tuple, smoothing: tuple, style: tuple) -> None:
        self.pinch, self.smoothing, self.style = pinch, smoothing, style
        for st in self.hands.values():
            st.apply(pinch, smoothing)

    def hand(self, label: str) -> HandState:
        if label not in self.hands:
            self.hands[label] = HandState(self.pinch, self.smoothing)
        return self.hands[label]

    def update(self, label: str, point: np.ndarray, down: bool, t: float) -> None:
        st = self.hand(label)
        if t - st.last_seen > LOST_GRACE:  # hand just (re)appeared: don't smooth from a stale position
            st.filter.reset()
        st.last_seen = t
        if down and st.stroke is None:
            st.filter.reset()  # start the stroke exactly where the fingers are
            st.stroke = []
            st.style = self.style
        p = st.filter(point, t)
        if down:
            if not st.stroke or np.linalg.norm(p - st.stroke[-1]) >= MIN_STEP:
                st.stroke.append(p)
        elif st.stroke is not None:
            self._finish(st)

    def end_lost_hands(self, t: float) -> None:
        for st in self.hands.values():
            if st.stroke is not None and t - st.last_seen > LOST_GRACE:
                self._finish(st)

    def _finish(self, st: HandState) -> None:
        if st.stroke:
            self.strokes.append(Stroke(chaikin(np.array(st.stroke, np.float32)), *st.style))
        st.stroke = None

    def paths(self) -> list[Stroke]:
        live = [Stroke(chaikin(np.array(st.stroke, np.float32)), *st.style)
                for st in self.hands.values() if st.stroke]
        return self.strokes + live

    def undo(self) -> None:
        if self.strokes:
            self.strokes.pop()

    def clear(self) -> None:
        self.strokes.clear()
        for st in self.hands.values():
            st.stroke = None


class Session:
    """Everything the app can change while running, with saving.

    Camera settings (rotation / mirror / clean-up) are saved per camera (cam.key; each phone lens
    separately). Files and stream URLs don't save anything."""

    def __init__(self, cam, is_file: bool, args) -> None:
        self.cam, self.is_file = cam, is_file
        self.app = {k: settings.app_get(k, v) for k, v in APP_DEFAULTS.items()}
        self.fullscreen = False
        self.load_camera(args)

    def load_camera(self, args=None) -> None:
        cam = self.cam
        rotate = args.rotate if args is not None and args.rotate is not None else None
        self.rotate = rotate if rotate is not None else (cam.rotate() if cam else 0)
        no_mirror = args is not None and args.no_mirror
        self.mirror = False if (no_mirror or self.is_file) else (cam.mirror() if cam else True)
        self.clean = (args is not None and args.clean) or (cam.clean() if cam else False)

    def set_camera(self, key: str, value) -> None:
        setattr(self, key, value)
        if self.cam and not self.is_file:
            settings.put(self.cam.key, key, value)

    def set_app(self, key: str, value) -> None:
        self.app[key] = value
        settings.app_put(key, value)

    def reset_camera(self) -> None:
        if self.cam:
            settings.reset_camera(self.cam.key)
        self.load_camera()

    def reset_app(self) -> None:
        settings.reset_app()
        self.app = dict(APP_DEFAULTS)

    @property
    def style(self) -> tuple:
        return PALETTE.get(self.app["color"], PALETTE["Lime"]), int(self.app["width"])


class Toast:
    """A short message at the top of the picture ("Rotation 90", "Saved picture", ...)."""

    def __init__(self) -> None:
        self.msg, self.until = "", 0.0

    def show(self, msg: str, seconds: float = 1.6) -> None:
        self.msg, self.until = msg, time.monotonic() + seconds
        print(msg)

    def draw(self, img) -> None:
        if self.msg and time.monotonic() < self.until:
            text(img, self.msg, (14, 32), 0.7, ACCENT)


def draw_panel(panel: Panel, img, s: Session, canvas: Canvas, toast: Toast) -> str | None:
    """Lay out the settings panel; apply what was clicked. Returns "switch" / "quit" / None."""
    result = None
    panel.begin(img, "Settings", "Tab / Esc to close")

    panel.section("Camera")
    panel.note(f"Using: {s.cam.label if s.cam else 'video file / stream'}", ACCENT)
    if s.cam and s.cam.kind == "phone":
        lens = settings.phone_lens()
        if panel.choice("Phone lens", lens.capitalize()):
            switch_lens(s, canvas, toast)
    step = panel.choice("Rotation", f"{s.rotate} deg")
    if step:
        rotate(s, canvas, toast, step)
    if panel.toggle("Mirror", s.mirror):
        s.set_camera("mirror", not s.mirror)
        canvas.clear()
        toast.show(f"Mirror {'on' if s.mirror else 'off'}")
    if panel.toggle("Haze clean-up", s.clean):
        s.set_camera("clean", not s.clean)
        toast.show(f"Clean-up {'on' if s.clean else 'off'}")

    panel.section("Drawing")
    step = panel.choice("Colour", s.app["color"], swatch=s.style[0])
    if step:
        s.set_app("color", cycle(COLORS, s.app["color"], step))
    step = panel.choice("Thickness", str(s.app["width"]))
    if step:
        s.set_app("width", int(np.clip(s.app["width"] + 2 * step, 3, 25)))
    step = panel.choice("Glow", s.app["glow"])
    if step:
        s.set_app("glow", cycle(list(GLOW_LEVELS), s.app["glow"], step))
    step = panel.choice("Pinch sensitivity", s.app["pinch"])
    if step:
        s.set_app("pinch", cycle(list(PINCH_LEVELS), s.app["pinch"], step))
    step = panel.choice("Smoothing", s.app["smoothing"])
    if step:
        s.set_app("smoothing", cycle(list(SMOOTHING_LEVELS), s.app["smoothing"], step))

    panel.section("Show")
    for key, label in (("skeleton", "Hand skeleton"), ("debug", "Pinch numbers"), ("hud", "Help text + fps")):
        if panel.toggle(label, s.app[key]):
            s.set_app(key, not s.app[key])
    if panel.toggle("Fullscreen", s.fullscreen):
        set_fullscreen(s, not s.fullscreen)

    panel.section("Actions")
    pressed = panel.buttons(["Undo", "Clear drawing", "Save picture"])
    if pressed == "Undo":
        canvas.undo()
    elif pressed == "Clear drawing":
        canvas.clear()
        toast.show("Drawing cleared")
    elif pressed == "Save picture":
        result = "save"
    pressed = panel.buttons(["Reset camera", "Reset drawing look"])
    if pressed == "Reset camera":
        s.reset_camera()
        canvas.clear()
        toast.show("Camera settings back to defaults")
    elif pressed == "Reset drawing look":
        s.reset_app()
        toast.show("Drawing look back to defaults")
    pressed = panel.buttons(["Switch camera", "Quit"] if s.cam and not s.is_file else ["Quit"])
    if pressed == "Switch camera":
        result = "switch"
    elif pressed == "Quit":
        result = "quit"
    panel.end()
    return result


def rotate(s: Session, canvas: Canvas, toast: Toast, step: int) -> None:
    s.set_camera("rotate", (s.rotate + 90 * step) % 360)
    canvas.clear()  # old strokes were drawn for the other orientation
    toast.show(f"Rotation {s.rotate} deg")


def switch_lens(s: Session, canvas: Canvas, toast: Toast) -> None:
    new = "back" if settings.phone_lens() == "front" else "front"
    settings.set_phone_lens(new)
    s.load_camera()  # each lens has its own rotation etc.
    canvas.clear()
    toast.show(f"Switching to the {new} lens...", 4)


def set_fullscreen(s: Session, on: bool) -> None:
    s.fullscreen = on
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    except cv2.error:
        pass


def save_picture(img, toast: Toast) -> None:
    name = snapshot_name("draw", "png")
    cv2.imwrite(name, img)
    toast.show(f"Saved {name}")


def run(source: str, cam, args) -> str:
    """Draw with one camera / file. Returns "quit" or "switch" (back to the camera picker)."""
    is_file = Path(source).is_file()
    try:
        cap = cv2.VideoCapture(source) if is_file else open_camera(source)
    except RuntimeError as e:
        print(e)
        if cam and cam.kind == "phone":
            print("The phone camera only works while ./phone_cam.sh is running.")
        return "switch" if args.source is None else "quit"
    print("source:", f"{cam.label} ({cam.name})" if cam else source, "| file" if is_file else "| " + describe(cap))

    s = Session(cam, is_file, args)
    print(f"rotation: {s.rotate} | mirror: {'on' if s.mirror else 'off'} | clean-up: {'on' if s.clean else 'off'}")
    file_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else None
    cleaner = Cleaner()
    tracker = HandTracker(live=not is_file)
    canvas = Canvas()
    panel, toast = Panel(), Toast()
    writer = None
    fps, last, frame_no = 0.0, time.perf_counter(), 0
    started = time.monotonic()
    sized_for = None
    result = "quit"
    if not args.headless:
        ensure_window()
        cv2.setMouseCallback(WINDOW, panel.on_mouse)

    try:
        while args.seconds is None or time.monotonic() - started < args.seconds:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    break
                # Live camera dropped (phone stream restarting, lens switch): keep retrying.
                cap.release()
                if not args.headless:
                    blank = np.zeros((360, 640, 3), np.uint8)
                    text(blank, "waiting for camera...", (180, 170), 0.8)
                    if cam and cam.kind == "phone":
                        text(blank, "is ./phone_cam.sh running?", (190, 205), 0.55)
                    text(blank, "Q quit   V switch camera", (210, 330), 0.5)
                    cv2.imshow(WINDOW, blank)
                    sized_for = None
                    k = cv2.waitKey(700) & 0xFF
                    if k in (ord("q"), 27) or window_closed():
                        break
                    if k == ord("v"):
                        result = "switch"
                        break
                else:
                    time.sleep(0.7)
                try:
                    cap = open_camera(source)
                except RuntimeError:
                    pass
                continue

            frame_no += 1
            t = frame_no / file_fps if is_file else time.monotonic()
            if ROTATIONS.get(s.rotate) is not None:
                frame = cv2.rotate(frame, ROTATIONS[s.rotate])
            if s.mirror:
                frame = cv2.flip(frame, 1)
            if s.clean:
                frame = cleaner(frame)

            canvas.configure(PINCH_LEVELS[s.app["pinch"]], SMOOTHING_LEVELS[s.app["smoothing"]], s.style)
            hands = tracker.detect(frame, t * 1000)
            for hand in hands:
                down = canvas.hand(hand.label).pinch.update(hand.pinch_ratio)
                canvas.update(hand.label, hand.pinch_point, down, t)
            canvas.end_lost_hands(t)

            out = render_strokes(frame, canvas.paths(), glow=GLOW_LEVELS.get(s.app["glow"], 1.0))
            for hand in hands:
                if s.app["skeleton"]:
                    draw_skeleton(out, hand.points, CONNECTIONS)
                st = canvas.hand(hand.label)
                draw_cursor(out, hand.points[THUMB_TIP], hand.points[INDEX_TIP], hand.pinch_point, st.pinch.down)
                if s.app["debug"]:
                    x, y = np.round(hand.points[INDEX_TIP]).astype(int)
                    text(out, f"{hand.label} pinch {hand.pinch_ratio:.2f}", (x + 12, y - 12), 0.5)

            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), file_fps or 30.0,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if args.headless:
                continue

            picture = out.copy()  # what "Save picture" saves: drawing + video, no buttons or text
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            h, w = out.shape[:2]
            if s.app["hud"]:
                text(out, f"{fps:4.1f} fps   Tab settings   z undo   c clear   s save   q quit", (10, h - 12), 0.5)

            action = None
            if panel.open:
                action = draw_panel(panel, out, s, canvas, toast)
            elif panel.corner_button(out):
                panel.open = True
            panel.take_click()  # a click on the video itself does nothing
            toast.draw(out)

            if sized_for != (w, h) and not s.fullscreen:  # fit on screen (a rotated phone picture is tall)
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
            elif k == 27:  # Esc: leave fullscreen, else close the panel, else quit
                if s.fullscreen:
                    set_fullscreen(s, False)
                    sized_for = None
                elif panel.open:
                    panel.open = False
                else:
                    break
            elif k in (9, ord("o")):  # Tab
                panel.open = not panel.open
            elif k == ord("z"):
                canvas.undo()
            elif k == ord("c"):
                canvas.clear()
                toast.show("Drawing cleared")
            elif k in (ord("r"), ord("e")):
                rotate(s, canvas, toast, 1 if k == ord("r") else -1)
            elif k == ord("m"):
                s.set_camera("mirror", not s.mirror)
                canvas.clear()
                toast.show(f"Mirror {'on' if s.mirror else 'off'}")
            elif k == ord("k"):
                s.set_camera("clean", not s.clean)
                toast.show(f"Clean-up {'on' if s.clean else 'off'}")
            elif k == ord("l") and cam and cam.kind == "phone":
                switch_lens(s, canvas, toast)
            elif k == ord("v") and args.source is None:
                result = "switch"
                break
            elif k == ord("n"):
                s.set_app("color", cycle(COLORS, s.app["color"], 1))
                toast.show(f"Colour: {s.app['color']}")
            elif k in (ord("["), ord("]")):
                s.set_app("width", int(np.clip(s.app["width"] + (2 if k == ord("]") else -2), 3, 25)))
                toast.show(f"Thickness {s.app['width']}")
            elif k == ord("g"):
                s.set_app("glow", cycle(list(GLOW_LEVELS), s.app["glow"], 1))
                toast.show(f"Glow: {s.app['glow']}")
            elif k == ord("h"):
                s.set_app("skeleton", not s.app["skeleton"])
            elif k == ord("d"):
                s.set_app("debug", not s.app["debug"])
            elif k == ord("f"):
                set_fullscreen(s, not s.fullscreen)
                sized_for = None
    finally:
        cap.release()
        tracker.close()
        if writer:
            writer.release()
        if s.fullscreen:
            set_fullscreen(s, False)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Pinch to draw neon lines in the air.")
    ap.add_argument("source", nargs="?", help="camera number, stream URL or video file (default: choose in a window)")
    ap.add_argument("--rotate", type=int, choices=sorted(ROTATIONS), help="force a rotation for this run")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the picture (default: mirror cameras, not files)")
    ap.add_argument("--clean", action="store_true", help="force the haze clean-up on (default: on for the laptop camera)")
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe / OpenCV start-up logs")
    ap.add_argument("--out", help="also write the result to this video file")
    ap.add_argument("--headless", action="store_true", help="no window (for processing a file)")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds (for test runs)")
    args = ap.parse_args()
    if not args.verbose:
        quiet_native_logs()

    try:
        if args.source is not None:  # camera number / file / URL given: no picker
            cam = camera_by_index(int(args.source)) if args.source.isdigit() else None
            run(args.source, cam, args)
            return
        while True:  # picker -> draw -> (V / "Camera" in settings) -> picker -> ...
            cam = choose_camera()
            if cam is None or run(str(cam.index), cam, args) != "switch":
                return
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
