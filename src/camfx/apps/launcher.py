"""A menu of all the apps: uv run camfx

Click an app (or press its number). It opens in its own window; quit it (q) to come back here.
Each app is started as its own program, so one app's state never leaks into the next.
"""

import subprocess
import sys

import cv2
import numpy as np

from camfx.core.ui import ACCENT, GREY, text

APPS = [
    ("draw", "Neon drawing", "Pinch to draw glowing lines in the air"),
    ("gojo", "Gojo", "Index = Blue, middle = Red, smash = Purple, flick to throw"),
    ("sandevistan", "Sandevistan", "Pinch a box with both hands: time stops, afterimages trail you"),
    ("spells", "Spells", "Draw a circle, zigzag, triangle, line or square to cast"),
    ("force", "Force", "Touch, pinch, push and pull glowing balls"),
    ("cloak", "Invisibility cloak", "Hold a peace sign to vanish"),
    ("control", "PC control", "Swipe workspaces, switch apps, volume, air mouse"),
    ("handstand", "Handstand timer", "Kick up: it times your hold, and keeps a history"),
    ("cam_check", "Camera check", "Look at a camera: raw vs cleaned, fps", ),
]
MODULE = {"cam_check": "camfx.tools.cam_check"}  # the rest live in camfx.apps
WINDOW = "camfx"
W, ROW, TOP = 760, 64, 90


def draw_menu(hover: int) -> np.ndarray:
    img = np.full((TOP + ROW * len(APPS) + 60, W, 3), 22, np.uint8)
    text(img, "camfx", (28, 50), 1.2, ACCENT)
    text(img, "hand-gesture camera effects", (150, 48), 0.6, GREY)
    for i, (_, name, desc) in enumerate(APPS):
        y = TOP + i * ROW
        fill = (60, 60, 60) if i == hover else (36, 36, 36)
        cv2.rectangle(img, (20, y), (W - 20, y + ROW - 10), fill, -1, cv2.LINE_AA)
        text(img, str(i + 1), (36, y + 36), 0.8, ACCENT)
        text(img, name, (72, y + 26), 0.65)
        text(img, desc, (72, y + 46), 0.45, GREY)
    text(img, "click an app or press its number   q quit", (28, img.shape[0] - 22), 0.5, GREY)
    return img


def launch(key: str) -> None:
    module = MODULE.get(key, f"camfx.apps.{key}")
    print(f"\n--- starting {key} (quit it with q to come back to the menu) ---")
    subprocess.run([sys.executable, "-m", module])


def main() -> None:
    state = {"hover": -1, "click": None}

    def on_mouse(event, x, y, _flags, _param):
        i = (y - TOP) // ROW if y >= TOP else -1
        i = i if 0 <= i < len(APPS) and 20 <= x <= W - 20 else -1
        state["hover"] = i
        if event == cv2.EVENT_LBUTTONUP and i >= 0:
            state["click"] = i

    def open_window():
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(WINDOW, on_mouse)

    open_window()
    while True:
        cv2.imshow(WINDOW, draw_menu(state["hover"]))
        k = cv2.waitKey(30) & 0xFF
        pick = state.pop("click", None)
        state["click"] = None
        if ord("1") <= k <= ord("9") and k - ord("1") < len(APPS):
            pick = k - ord("1")
        if pick is not None:
            cv2.destroyWindow(WINDOW)  # the app opens its own window
            cv2.waitKey(1)
            launch(APPS[pick][0])
            open_window()
            continue
        try:
            closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            closed = False
        if k in (ord("q"), 27) or closed:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
