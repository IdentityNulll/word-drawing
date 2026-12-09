"""Webcam helpers shared by every effect: open the camera fast, and clean up the picture."""

import fcntl
import os
import struct
import sys

# Don't set QT_QPA_PLATFORM here: forcing "xcb" stops OpenCV's bundled Qt from creating windows at
# all ("NULL guiReceiver" crash). Qt's harmless Wayland warning is hidden by quiet_native_logs().
import cv2
import numpy as np


def quiet_native_logs() -> None:
    """Hide the C++ start-up chatter (MediaPipe / TensorFlow Lite / OpenCV warnings) in the terminal.

    Those libraries write straight to stderr (file 2). We point file 2 at /dev/null and give Python
    its own copy of the real terminal, so Python errors and tracebacks still show as normal.
    Run with --verbose to keep everything.
    """
    sys.stderr.flush()
    terminal = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    os.close(devnull)
    sys.stderr = os.fdopen(terminal, "w", buffering=1)


_VIDIOC_S_CTRL = 0xC008561C              # Linux camera control ioctl
_EXPOSURE_AUTO_PRIORITY = 0x009A0903     # "may the camera slow down to expose longer?"


def set_smooth(index: int, smooth: bool) -> bool:
    """smooth=True: keep the full frame rate in low light (darker picture, but steady 30 fps).
    smooth=False: let the camera drop to ~10 fps in the dark to get a brighter picture.
    Measured on the laptop camera in a dim room: 10 fps -> 30 fps. Ignored by cameras without it
    (like the phone's virtual camera)."""
    try:
        fd = os.open(f"/dev/video{index}", os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, struct.pack("Ii", _EXPOSURE_AUTO_PRIORITY, 0 if smooth else 1))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def open_camera(source: int | str = 0, width: int = 1280, height: int = 720, fps: int = 30,
                smooth: bool = True) -> cv2.VideoCapture:
    """Open a camera.

    source can be:
      0, 1, 2 ...            a camera device (/dev/video0 ...): the laptop webcam, or a phone shown
                             as a virtual camera (scrcpy / DroidCam)
      "http://..." URL       a phone streaming over Wi-Fi (e.g. the IP Webcam app: http://PHONE_IP:8080/video)

    For a real device we ask for MJPEG: this laptop webcam's default raw mode (YUYV) only manages
    ~8 fps at 720p, MJPEG gives a full 30. The format has to be requested before the size.
    """
    if isinstance(source, str) and not source.isdigit():
        cap = cv2.VideoCapture(source)  # network stream: the phone decides size and fps
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {source}. Is the phone app running and on the same Wi-Fi?")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    index = int(source)
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}. Is another app (browser, OBS, Zoom) using it?")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # 2 buffers: the camera fills one while we read the other. With only 1 it has to skip every
    # other frame (measured: 15 fps instead of 30); more than 2 would only add lag.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    set_smooth(index, smooth)
    return cap


def describe(cap: cv2.VideoCapture) -> str:
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return f"{fourcc} {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps"


class Cleaner:
    """Cheap, real-time clean-up for a hazy, washed-out webcam.

    Each step can be switched on/off so you can see what it does:
      levels   - stretch the darkest/brightest pixels back to black/white (removes the grey haze)
      contrast - boost local contrast (CLAHE) so faces and hands have more definition
      color    - bring back the faded colour
      sharpen  - light unsharp mask to counter the softness
    """

    def __init__(self) -> None:
        self.levels = True
        self.contrast = True
        self.color = True
        self.sharpen = True
        self._lo: float | None = None
        self._hi: float | None = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def toggles(self) -> dict[str, bool]:
        return {"levels": self.levels, "contrast": self.contrast, "color": self.color, "sharpen": self.sharpen}

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        out = frame
        if self.levels:
            out = self._auto_levels(out)
        if self.contrast:
            out = self._local_contrast(out)
        if self.color:
            out = self._saturate(out, 1.35)
        if self.sharpen:
            out = self._sharpen(out)
        return out

    def _auto_levels(self, frame: np.ndarray) -> np.ndarray:
        # Measure on a small copy (fast), then smooth over time so the picture doesn't flicker.
        small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(small, (1.0, 99.5))
        if self._lo is None:
            self._lo, self._hi = lo, hi
        else:
            self._lo += 0.1 * (lo - self._lo)
            self._hi += 0.1 * (hi - self._hi)
        span = max(self._hi - self._lo, 32.0)  # don't over-stretch a nearly flat image
        lut = np.clip((np.arange(256) - self._lo) * 255.0 / span, 0, 255).astype(np.uint8)
        return cv2.LUT(frame, lut)

    def _local_contrast(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        return cv2.cvtColor(cv2.merge((self._clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _saturate(frame: np.ndarray, amount: float) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=amount)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    @staticmethod
    def _sharpen(frame: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(frame, (0, 0), 2.0)
        return cv2.addWeighted(frame, 1.6, blur, -0.6, 0)
