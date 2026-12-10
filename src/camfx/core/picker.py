"""Find the cameras on this machine and choose one in a window with live previews.

    cam = choose_camera()      # None if you quit

Everything runs in ONE window (WINDOW) that is created once and never closed and reopened:
OpenCV's Qt windows can break ("NULL guiReceiver") when a window is destroyed and another created.

Each camera is recognised from what Linux reports about it:
  laptop  - built-in USB camera (marked "fixed")
  phone   - the virtual camera that ./phone_cam.sh feeds (v4l2loopback)
  usb     - anything plugged in: an external webcam
"""

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camera import Cleaner, open_camera

WINDOW = "camera-control"
# GUI_NORMAL: no toolbar / status bar, just the picture. KEEPRATIO: resizing doesn't squash it.
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
TILE_W, TILE_H = 480, 270
KIND_LABEL = {"laptop": "Laptop camera", "phone": "Phone", "usb": "External webcam"}
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


@dataclass
class CameraInfo:
    index: int  # /dev/videoN
    name: str   # what the device calls itself; settings are saved under this
    kind: str   # "laptop" | "phone" | "usb"

    @property
    def label(self) -> str:
        if self.kind == "phone":
            return f"Phone ({settings.phone_lens()} lens)"
        return KIND_LABEL[self.kind]

    @property
    def key(self) -> str:
        """What this camera's settings are saved under. Each phone lens is its own 'camera'."""
        return f"{self.name}:{settings.phone_lens()}" if self.kind == "phone" else self.name

    # Sensible defaults per kind, used until you change them in the app (then they're saved).
    @property
    def default_rotate(self) -> int:
        if self.kind == "phone":
            # Phone standing upright: the sensors are landscape, and the two lenses face opposite ways.
            return 90 if settings.phone_lens() == "back" else 270
        return 0

    @property
    def default_clean(self) -> bool:
        return self.kind == "laptop"  # the laptop lens is hazy; phone / external cams look fine as they are

    def rotate(self) -> int:
        return settings.get(self.key, "rotate", self.default_rotate)

    def clean(self) -> bool:
        return settings.get(self.key, "clean", self.default_clean)

    def mirror(self) -> bool:
        return settings.get(self.key, "mirror", True)

    def smooth(self) -> bool:
        """Keep 30 fps in low light (vs. a brighter but ~10 fps picture)."""
        return settings.get(self.key, "smooth", True)


def list_cameras() -> list[CameraInfo]:
    cams = []
    nodes = sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:]))
    for node in nodes:
        try:
            if (node / "index").read_text().strip() != "0":
                continue  # a camera's 2nd node carries metadata, not pictures
            name = (node / "name").read_text().strip()
        except OSError:
            continue
        device = (node / "device").resolve()
        if "/virtual/" in str(device):
            kind = "phone"
        else:
            removable = device.parent / "removable"
            fixed = removable.exists() and removable.read_text().strip() == "fixed"
            kind = "laptop" if fixed else "usb"
        cams.append(CameraInfo(int(node.name[5:]), name, kind))
    return cams


def camera_by_index(index: int) -> CameraInfo:
    for cam in list_cameras():
        if cam.index == index:
            return cam
    return CameraInfo(index, f"camera {index}", "usb")


def ensure_window(window: str = WINDOW) -> None:
    cv2.namedWindow(window, WINDOW_FLAGS)  # does nothing if it already exists


def window_closed(window: str = WINDOW) -> bool:
    """True once the user closed the window with its X button. Never raises."""
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return False  # can't tell: carry on (q / Esc still quit)


def fit_window(img: np.ndarray, window: str = WINDOW, max_w: int = 1600, max_h: int = 900) -> None:
    h, w = img.shape[:2]
    s = min(1.0, max_h / h, max_w / w)
    cv2.resizeWindow(window, int(w * s), int(h * s))


def _open_preview(cam: CameraInfo, timeout: float = 3.0):
    """Open a camera and read one frame, in a thread so a stuck device can't freeze the picker."""
    box: dict = {}

    def run():
        try:
            cap = open_camera(cam.index, 640, 360)
            if cap.read()[0] and not box.get("gave_up"):
                box["cap"] = cap
            else:
                cap.release()
        except RuntimeError:
            pass

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    box["gave_up"] = True
    return box.get("cap")


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale img to fit inside w x h without squashing it; pad the rest black."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    small = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))))
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def _text(img, s, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, s, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _phone_hint(cams: list[CameraInfo]) -> str:
    phone = [c for c in cams if c.kind == "phone"]
    if not phone:
        return "No phone camera: run  sudo modprobe v4l2loopback video_nr=10 card_label=\"Phone Cam\" exclusive_caps=1"
    return "Phone not streaming? Plug it in, run ./phone_cam.sh, then press R"


def choose_camera(window: str = WINDOW) -> CameraInfo | None:
    ensure_window(window)
    while True:  # loops when you press R to rescan
        cams = list_cameras()
        print("scanning cameras...")
        caps = [_open_preview(c) for c in cams]
        working = [c for c, cap in zip(cams, caps) if cap]

        if len(cams) == 1 and working:  # nothing to choose between
            caps[0].release()
            print(f"using the only camera: {cams[0].label} ({cams[0].name})")
            return cams[0]

        last = settings.last_camera()
        selected = next((i for i, c in enumerate(cams) if c.name == last and caps[i]), None)
        if selected is None:
            selected = next((i for i, cap in enumerate(caps) if cap), 0)
        clicked: dict = {}
        cleaners = [Cleaner() if c.clean() else None for c in cams]  # preview looks like the real thing

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONUP and y < TILE_H + 40:
                clicked["i"] = x // TILE_W

        cv2.setMouseCallback(window, on_mouse)
        choice, rescan, sized = None, False, False
        while choice is None and not rescan:
            tiles = []
            for i, (cam, cap) in enumerate(zip(cams, caps)):
                frame = cap.read()[1] if cap else None
                if frame is not None:
                    if ROTATIONS[cam.rotate()] is not None:
                        frame = cv2.rotate(frame, ROTATIONS[cam.rotate()])
                    if cleaners[i]:
                        frame = cleaners[i](frame)
                    tile = fit(cv2.flip(frame, 1) if cam.mirror() else frame, TILE_W, TILE_H)
                else:
                    tile = np.full((TILE_H, TILE_W, 3), 35, np.uint8)
                    _text(tile, "not available", (150, 130), 0.8, (120, 120, 255))
                    if cam.kind == "phone":
                        _text(tile, "plug in phone + run ./phone_cam.sh", (60, 170), 0.55)
                bar = np.zeros((40, TILE_W, 3), np.uint8)
                _text(bar, f"{i + 1}: {cam.label}", (10, 27), 0.7, (130, 255, 170) if i == selected else (255, 255, 255))
                tile = np.vstack([tile, bar])
                if i == selected:
                    cv2.rectangle(tile, (1, 1), (TILE_W - 2, TILE_H + 38), (130, 255, 170), 3)
                tiles.append(tile)
            view = np.hstack(tiles) if tiles else np.zeros((TILE_H + 40, TILE_W, 3), np.uint8)
            footer = np.zeros((70, view.shape[1], 3), np.uint8)
            _text(footer, "Press 1-9 or click a camera.  Enter = highlighted.  R = rescan.  Q = quit", (10, 25), 0.55)
            if not any(c.kind == "phone" and cap for c, cap in zip(cams, caps)):
                _text(footer, _phone_hint(cams), (10, 55), 0.45, (180, 180, 180))
            screen = np.vstack([view, footer])
            if not sized:  # the window keeps its size between screens: set it for this one
                fit_window(screen, window)
                sized = True
            cv2.imshow(window, screen)

            key = cv2.waitKey(30) & 0xFF
            pick = clicked.pop("i", None)
            if ord("1") <= key <= ord("9"):
                pick = key - ord("1")
            if key in (13, 10, 32):  # Enter / Space
                pick = selected
            if pick is not None and pick < len(cams):
                if caps[pick]:
                    choice = cams[pick]
                else:
                    selected = pick  # not working: just highlight it, the tile says why
            elif key in (ord("r"), ord("R")):
                rescan = True
            elif key in (ord("q"), 27) or window_closed(window):
                break  # quit without choosing

        for cap in caps:
            if cap:
                cap.release()
        cv2.setMouseCallback(window, lambda *a: None)  # the app installs its own
        if rescan:
            continue
        if choice:
            settings.set_last_camera(choice.name)
            print(f"camera: {choice.label} ({choice.name}, /dev/video{choice.index})")
        return choice
