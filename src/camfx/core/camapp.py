"""Camera plumbing shared by the effect apps (gojo.py, ...): open the chosen camera, turn / mirror /
clean each frame, reconnect when the phone stream drops, and the "Camera" part of the settings panel.

    feed = CameraFeed(source, cam, args)       # args: rotate / no_mirror / clean (may be None)
    status, frame, t = feed.read()             # "frame" | "end" | "quit" | "switch"
    feed.panel_section(panel, toast)           # lens / rotation / mirror / clean-up rows

Camera settings are saved per camera (cam.key; each phone lens separately), like in draw.py.
"""

import time
from pathlib import Path

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camera import Cleaner, describe, open_camera, set_smooth
from camfx.core.picker import WINDOW, window_closed
from camfx.core.ui import ACCENT, text

ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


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


class CameraFeed:
    def __init__(self, source: str, cam, args=None, headless: bool = False) -> None:
        self.source, self.cam, self.headless = source, cam, headless
        self.is_file = Path(source).is_file()
        self.cap = cv2.VideoCapture(source) if self.is_file else open_camera(source, smooth=cam.smooth() if cam else True)  # RuntimeError if not
        self.file_fps = (self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.is_file else None
        self.frame_no = 0
        self.cleaner = Cleaner()
        self._args = args
        self.load()

    def describe(self) -> str:
        who = f"{self.cam.label} ({self.cam.name})" if self.cam else self.source
        return f"{who} | " + ("file" if self.is_file else describe(self.cap))

    # --- settings -------------------------------------------------------------------------------

    def load(self) -> None:
        a, cam = self._args, self.cam
        forced = getattr(a, "rotate", None)
        self.rotate = forced if forced is not None else (cam.rotate() if cam else 0)
        no_mirror = bool(getattr(a, "no_mirror", False))
        self.mirror = False if (no_mirror or self.is_file) else (cam.mirror() if cam else True)
        self.clean = bool(getattr(a, "clean", False)) or (cam.clean() if cam else False)
        self.smooth = cam.smooth() if cam else True

    def set(self, key: str, value) -> None:
        setattr(self, key, value)
        if self.cam and not self.is_file:
            settings.put(self.cam.key, key, value)

    def reset(self) -> None:
        if self.cam:
            settings.reset_camera(self.cam.key)
        self._args = None
        self.load()

    def rotate_step(self, step: int, toast: Toast) -> None:
        self.set("rotate", (self.rotate + 90 * step) % 360)
        toast.show(f"Rotation {self.rotate} deg")

    def switch_lens(self, toast: Toast) -> None:
        new = "back" if settings.phone_lens() == "front" else "front"
        settings.set_phone_lens(new)
        self.load()  # each lens has its own rotation etc.
        toast.show(f"Switching to the {new} lens...", 4)

    @property
    def is_phone(self) -> bool:
        return bool(self.cam and self.cam.kind == "phone")

    # --- frames ---------------------------------------------------------------------------------

    def read(self):
        """Returns (status, frame, t). status: "frame", "end" (file finished), "quit" or "switch"
        (pressed while waiting for a dropped camera)."""
        while True:
            ok, frame = self.cap.read()
            if ok:
                self.frame_no += 1
                t = self.frame_no / self.file_fps if self.is_file else time.monotonic()
                return "frame", self.process(frame), t
            if self.is_file:
                return "end", None, None
            # Live camera dropped (phone stream restarting, lens switch): keep retrying.
            self.cap.release()
            if not self.headless:
                blank = np.zeros((360, 640, 3), np.uint8)
                text(blank, "waiting for camera...", (180, 170), 0.8)
                if self.is_phone:
                    text(blank, "is ./phone_cam.sh running?", (190, 205), 0.55)
                text(blank, "Q quit   V switch camera", (210, 330), 0.5)
                cv2.imshow(WINDOW, blank)
                k = cv2.waitKey(700) & 0xFF
                if k in (ord("q"), 27) or window_closed():
                    return "quit", None, None
                if k == ord("v"):
                    return "switch", None, None
            else:
                time.sleep(0.7)
            try:
                self.cap = open_camera(self.source, smooth=self.smooth)
            except RuntimeError:
                pass

    def process(self, frame):
        if ROTATIONS.get(self.rotate) is not None:
            frame = cv2.rotate(frame, ROTATIONS[self.rotate])
        if self.mirror:
            frame = cv2.flip(frame, 1)
        if self.clean:
            frame = self.cleaner(frame)
        return frame

    def release(self) -> None:
        self.cap.release()

    # --- settings panel -------------------------------------------------------------------------

    def panel_section(self, panel, toast: Toast) -> bool:
        """The Camera rows of a settings panel. Returns True if the picture's shape/orientation
        changed (apps may want to clear what they drew)."""
        changed = False
        panel.section("Camera")
        panel.note(f"Using: {self.cam.label if self.cam else 'video file / stream'}", ACCENT)
        if self.is_phone and panel.choice("Phone lens", settings.phone_lens().capitalize()):
            self.switch_lens(toast)
            changed = True
        step = panel.choice("Rotation", f"{self.rotate} deg")
        if step:
            self.rotate_step(step, toast)
            changed = True
        if panel.toggle("Mirror", self.mirror):
            self.set("mirror", not self.mirror)
            toast.show(f"Mirror {'on' if self.mirror else 'off'}")
            changed = True
        if panel.toggle("Haze clean-up", self.clean):
            self.set("clean", not self.clean)
            toast.show(f"Clean-up {'on' if self.clean else 'off'}")
        if not self.is_phone and not self.is_file and panel.toggle("Smooth in low light", self.smooth):
            self.set("smooth", not self.smooth)
            set_smooth(int(self.source), self.smooth)
            toast.show("Full 30 fps, darker picture" if self.smooth else "Brighter picture, may drop to ~10 fps")
        return changed

    def handle_key(self, k: int, toast: Toast) -> bool:
        """Camera keys: r / e rotate, m mirror, k clean-up, l phone lens. True if handled."""
        if k in (ord("r"), ord("e")):
            self.rotate_step(1 if k == ord("r") else -1, toast)
        elif k == ord("m"):
            self.set("mirror", not self.mirror)
            toast.show(f"Mirror {'on' if self.mirror else 'off'}")
        elif k == ord("k"):
            self.set("clean", not self.clean)
            toast.show(f"Clean-up {'on' if self.clean else 'off'}")
        elif k == ord("l") and self.is_phone:
            self.switch_lens(toast)
        else:
            return False
        return True


def set_fullscreen(on: bool) -> None:
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    except cv2.error:
        pass
