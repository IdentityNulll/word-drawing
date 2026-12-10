"""A small clickable settings panel, drawn straight onto the video with OpenCV (no extra GUI library).

It works "immediate mode": every frame you describe the panel row by row, and each control returns
whether it was clicked this frame:

    panel.begin(img, "Settings")
    panel.section("Camera")
    step = panel.choice("Rotation", "90 deg")      # -1 / 0 / +1 from the < > arrows
    if panel.toggle("Mirror", mirror): ...
    pressed = panel.buttons(["Undo", "Clear"])     # the label that was clicked, or None
    panel.end()

Clicks arrive through on_mouse (set it with cv2.setMouseCallback). OpenCV's Qt window reports them
in picture coordinates, so the panel works the same however the window is resized.
"""

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
ACCENT = (130, 255, 170)
BUTTON = (60, 60, 60)
BUTTON_HOVER = (95, 95, 95)
ON = (70, 150, 60)


def text(img, s, org, scale=0.5, color=WHITE):
    """Text with a small drop shadow, readable on any background."""
    x, y = int(org[0]), int(org[1])
    cv2.putText(img, s, (x + 1, y + 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def text_width(s, scale=0.5) -> int:
    return cv2.getTextSize(s, FONT, scale, 1)[0][0]


class Panel:
    WIDTH = 340
    ROW = 30
    SECTION = 26
    PAD = 12

    def __init__(self) -> None:
        self.open = False
        self._click = None  # last click (x, y); handled by whichever control is under it next frame
        self._mouse = (-1, -1)
        self._img = None
        self._x0 = self._y = 0
        self._bounds = None  # (x0, y0, x1, y1) of the drawn panel, to swallow clicks on its background
        self._last_height = None  # panel height measured last frame (used to dim the right area)

    # --- input ---------------------------------------------------------------------------------

    def on_mouse(self, event, x, y, _flags=None, _param=None) -> None:
        if event == cv2.EVENT_LBUTTONUP:
            self._click = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            self._mouse = (x, y)

    def _hit(self, rect) -> bool:
        x0, y0, x1, y1 = rect
        if self._click and x0 <= self._click[0] <= x1 and y0 <= self._click[1] <= y1:
            self._click = None
            return True
        return False

    def _hover(self, rect) -> bool:
        x0, y0, x1, y1 = rect
        return x0 <= self._mouse[0] <= x1 and y0 <= self._mouse[1] <= y1

    def _button(self, rect, label, active=False, scale=0.45) -> bool:
        img = self._img
        x0, y0, x1, y1 = rect
        fill = ON if active else (BUTTON_HOVER if self._hover(rect) else BUTTON)
        cv2.rectangle(img, (x0, y0), (x1, y1), fill, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x1, y1), (120, 120, 120), 1, cv2.LINE_AA)
        tw = text_width(label, scale)
        text(img, label, ((x0 + x1 - tw) // 2, (y0 + y1) // 2 + 5), scale)
        return self._hit(rect)

    # --- always-visible corner button ------------------------------------------------------------

    def corner_button(self, img, label="Settings  [Tab]") -> bool:
        self._img = img
        w = img.shape[1]
        tw = text_width(label, 0.5)
        rect = (w - tw - 30, 10, w - 10, 38)
        return self._button(rect, label, scale=0.5)

    # --- panel layout ------------------------------------------------------------------------------

    def begin(self, img, title: str, hint: str = "") -> None:
        self._img = img
        h, w = img.shape[:2]
        width = min(self.WIDTH, w - 20)
        self._x0 = w - width - 10
        self._x1 = w - 10
        self._y0 = 10
        self._bounds = (self._x0, self._y0, self._x1, h - 10)
        # Darken the video behind the panel so the text stays readable. The height is only known
        # once all rows are laid out, so use last frame's (the panel rarely changes size).
        bottom = min(h - 10, self._y0 + (self._last_height or h))
        dim(img, (self._x0, self._y0, self._x1, bottom))
        cv2.rectangle(img, (self._x0, self._y0), (self._x1, bottom), (90, 90, 90), 1)
        text(img, title, (self._x0 + self.PAD, self._y0 + 26), 0.65, ACCENT)
        if hint:
            text(img, hint, (self._x1 - self.PAD - text_width(hint, 0.42), self._y0 + 24), 0.42, GREY)
        self._y = self._y0 + 38

    def section(self, title: str) -> None:
        y = self._y + 18
        text(self._img, title.upper(), (self._x0 + self.PAD, y), 0.42, GREY)
        cv2.line(self._img, (self._x0 + self.PAD + text_width(title.upper(), 0.42) + 8, y - 4),
                 (self._x1 - self.PAD, y - 4), (90, 90, 90), 1)
        self._y += self.SECTION

    def _label(self, label: str) -> None:
        text(self._img, label, (self._x0 + self.PAD, self._y + 20), 0.5)

    def choice(self, label: str, value: str, swatch=None) -> int:
        """A setting with < value > arrows. Returns -1, 0 or +1."""
        self._label(label)
        y0, y1 = self._y + 4, self._y + self.ROW - 4
        right = self._x1 - self.PAD
        nxt = (right - 26, y0, right, y1)
        val_w = 104
        prv = (right - 26 - val_w - 30, y0, right - 26 - val_w - 4, y1)
        cx = right - 26 - val_w // 2 - 2
        tw = text_width(value, 0.47)
        if swatch is not None:
            cv2.circle(self._img, (cx - tw // 2 - 10, (y0 + y1) // 2), 7, swatch, -1, cv2.LINE_AA)
            cx += 8
        text(self._img, value, (cx - tw // 2, (y0 + y1) // 2 + 5), 0.47, ACCENT)
        step = -1 if self._button(prv, "<") else (1 if self._button(nxt, ">") else 0)
        self._y += self.ROW
        return step

    def toggle(self, label: str, on: bool) -> bool:
        """An On/Off switch. Returns True when clicked (flip it yourself)."""
        self._label(label)
        right = self._x1 - self.PAD
        rect = (right - 70, self._y + 4, right, self._y + self.ROW - 4)
        clicked = self._button(rect, "On" if on else "Off", active=on)
        self._y += self.ROW
        return clicked

    def buttons(self, labels: list[str], active: str | None = None) -> str | None:
        """A row of equal-width buttons. Returns the clicked label, or None."""
        x0, x1 = self._x0 + self.PAD, self._x1 - self.PAD
        gap = 6
        bw = (x1 - x0 - gap * (len(labels) - 1)) / len(labels)
        pressed = None
        for i, lab in enumerate(labels):
            bx0 = int(x0 + i * (bw + gap))
            rect = (bx0, self._y + 4, int(bx0 + bw), self._y + self.ROW - 4)
            if self._button(rect, lab, active=(lab == active)):
                pressed = lab
        self._y += self.ROW
        return pressed

    def note(self, s: str, color=GREY) -> None:
        text(self._img, s, (self._x0 + self.PAD, self._y + 16), 0.4, color)
        self._y += 20

    def end(self) -> None:
        """Swallow clicks on the panel background, so they don't do anything else."""
        x0, y0, x1, _ = self._bounds
        self._bounds = (x0, y0, x1, self._y + 8)
        self._last_height = self._y + 8 - y0
        if self._click and self.contains(self._click):
            self._click = None

    def contains(self, pt) -> bool:
        if not self.open or not self._bounds:
            return False
        x0, y0, x1, y1 = self._bounds
        return x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1

    def height_needed(self) -> int:
        return self._y - self._y0 + 8

    def take_click(self):
        """The click if no control used it (e.g. a click on the video itself)."""
        c, self._click = self._click, None
        return c


def dim(img: np.ndarray, rect, amount: float = 0.3) -> None:
    """Darken a rectangle of img in place (panel background)."""
    x0, y0, x1, y1 = (max(0, int(v)) for v in rect)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * amount).astype(np.uint8)
