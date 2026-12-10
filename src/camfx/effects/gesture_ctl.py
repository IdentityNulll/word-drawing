"""Turns hand poses and movements into PC actions (the brain of control.py; no camera, no keys here).

Two modes:
  always on (default)  every gesture works all the time; the "hold" gestures need a little longer
                       so resting your chin on a fist doesn't pause your music
  arm with palm        an OPEN PALM held still for 1 s arms it for 6 s (every action refreshes
                       the 6 s); while asleep, nothing you do with your hands does anything

  3 fingers swipe left/right    workspace_next / workspace_prev   (touchpad-style; can be flipped)
  3 fingers swipe up/down       overview / close_overview
  2 fingers swipe left/right    app_next / app_prev
  fist held still               playpause
  pinch (like OK), up / down    volume_up / volume_down
  thumbs up / down held         maximize / minimize
  both hands pinch, spread/squeeze   zoom_in / zoom_out
  both hands "L" frame          screenshot
  rock sign held                mouse on/off  (air mouse: knuckle moves the pointer, pinch = click)
"""

from collections import deque

import numpy as np

from camfx.core.hands import OneEuro

ARM_HOLD = 1.0       # seconds of still open palm to arm
ARMED_FOR = 6.0      # seconds it stays armed after the last action
STILL = 1.2          # "still" = palm moving slower than this many hand sizes per second
SWIPE_DIST = 1.5     # hand sizes
SWIPE_TIME = 0.45    # ... within this many seconds
COOLDOWN = 0.5       # after a swipe, per hand
HOLDS = {"fist": 0.8, "thumb_up": 0.5, "thumb_down": 0.5, "rock": 0.6, "frame": 0.5}
ALWAYS_ON_HOLD = 1.3  # always on: holds take 30% longer (nothing else guards against accidents)
VOLUME_STEP = 0.35   # pinch moved this many hand sizes = one volume step
ZOOM_STEP = 1.25     # two-hand pinch distance changed by this factor = one zoom step
MOUSE_GAIN = 2.2     # screen pixels per camera pixel


def classify(hand) -> str:
    """The hand's pose, from which fingers are straight."""
    up = {f: hand.extended(f) for f in ("index", "middle", "ring", "pinky")}
    size = max(hand.size, 1.0)
    p = hand.points
    thumb_out = (float(np.linalg.norm(p[4] - p[5])) > 0.6 * size
                 or float(np.linalg.norm(p[4] - p[9])) > 1.0 * size)
    # A pinch like an OK sign: thumb on index, some other finger up. (In a closed fist the thumb
    # also ends up near the index tip, so "all fingers curled" is a fist, never a pinch.)
    if hand.pinch_ratio < 0.3 and (up["middle"] or up["ring"] or up["pinky"]):
        return "pinch"
    if all(up.values()):
        return "palm"
    if up["index"] and up["middle"] and up["ring"] and not up["pinky"]:
        return "three"
    if up["index"] and up["middle"] and not up["ring"] and not up["pinky"]:
        return "two"
    if up["index"] and up["pinky"] and not up["middle"] and not up["ring"]:
        return "rock"
    if up["index"] and not (up["middle"] or up["ring"] or up["pinky"]):
        return "L" if thumb_out else "point"
    if not any(up.values()):
        if thumb_out:
            tip_y, base_y = hand.points[4][1], hand.points[2][1]
            if tip_y < base_y - 0.3 * size:
                return "thumb_up"
            if tip_y > base_y + 0.3 * size:
                return "thumb_down"
        return "fist"
    return "other"


class HandTrack:
    def __init__(self) -> None:
        self.raw = "none"
        self.pose = "none"       # debounced: the same raw pose 3 new detections in a row
        self.count = 0
        self.since = 0.0         # when the debounced pose started
        self.fired = False       # a hold gesture fires once per hold
        self.path: deque = deque()  # (t, palm centre) while making a swipe pose
        self.cooldown = 0.0
        self.center = None
        self.speed = 0.0         # hand sizes per second
        self.size = 90.0
        self.prev = None
        self.pinch_y = None
        self.last_seen = 0.0
        self.anchor = None       # knuckle position (air mouse)
        self.pinch = 1.0         # thumb-index gap / hand size (air mouse click)


class GestureControl:
    def __init__(self, natural: bool = True, always_on: bool = True) -> None:
        self.always_on = always_on
        self.hands: dict[str, HandTrack] = {}
        self.armed_until = 0.0
        self.arm_progress = 0.0  # 0..1 while holding the palm to arm
        self.mouse = False
        self.mouse_button = False
        self.natural = natural   # touchpad-style: swipe left = go to the workspace on the right
        self.zoom_d = None
        self.last_result = -1
        self.mouse_filter = OneEuro(1.0, 0.01)
        self.mouse_prev = None

    def armed(self, t: float) -> bool:
        return self.always_on or self.mouse or t < self.armed_until

    def hold(self, pose: str) -> float:
        return HOLDS[pose] * (ALWAYS_ON_HOLD if self.always_on else 1.0)

    def update(self, hands, t: float, result_ts: int) -> tuple:
        """Returns (actions, mouse_move): actions = list of names, mouse_move = (dx, dy) or None."""
        new = result_ts != self.last_result
        self.last_result = result_ts
        actions: list = []
        seen = {}
        for hand in hands:
            ht = self.hands.setdefault(hand.label, HandTrack())
            seen[hand.label] = hand
            ht.last_seen = t
            ht.size = 0.8 * ht.size + 0.2 * hand.size
            c = hand.points[[0, 5, 9, 13, 17]].mean(0)
            if new:
                if ht.prev is not None:
                    p0, t0 = ht.prev
                    ht.speed = float(np.linalg.norm(c - p0)) / max(t - t0, 1e-3) / ht.size
                ht.prev = (c, t)
                raw = classify(hand)
                ht.count = ht.count + 1 if raw == ht.raw else 1
                ht.raw = raw
                if ht.count >= 3 and ht.pose != raw:
                    ht.pose, ht.since, ht.fired = raw, t, False
                    ht.path.clear()
                    ht.pinch_y = None
            ht.center = c
            ht.anchor = hand.points[5].astype(np.float32)
            ht.pinch = hand.pinch_ratio
        for label in list(self.hands):
            if label not in seen and t - self.hands[label].last_seen > 0.4:
                del self.hands[label]
        tracks = {label: self.hands[label] for label in seen}

        # --- arming: open palm held still ---
        palms = [ht for ht in tracks.values() if ht.pose == "palm" and ht.speed < STILL]
        if palms and not self.always_on:
            held = t - max(ht.since for ht in palms)
            self.arm_progress = min(1.0, held / ARM_HOLD)
            if held >= ARM_HOLD:
                if not self.armed(t):
                    actions.append("armed")
                self.armed_until = t + ARMED_FOR
        else:
            self.arm_progress = 0.0

        # --- air mouse: rock sign toggles it; then the knuckle moves the pointer, pinch = click ---
        mouse_move = None
        for ht in tracks.values():
            if ht.pose == "rock" and not ht.fired and t - ht.since >= self.hold("rock") and self.armed(t):
                ht.fired = True
                self.mouse = not self.mouse
                self.mouse_prev = None
                actions.append("mouse_on" if self.mouse else "mouse_off")
                if not self.mouse:
                    self.armed_until = t + ARMED_FOR
        if self.mouse:
            if not tracks:
                if self.mouse_button:
                    self.mouse_button = False
                    actions.append("mouse_up")
                if t - max((h.last_seen for h in self.hands.values()), default=t) > 3:
                    self.mouse = False
                    actions.append("mouse_off")
                return actions, None
            ht = max(tracks.values(), key=lambda h: h.size)  # the nearest hand drives the pointer
            if ht.pose != "rock":  # any other hand shape steers: the knuckle barely moves when you pinch
                p = self.mouse_filter(ht.anchor, t)
                if self.mouse_prev is not None:
                    mouse_move = (p - self.mouse_prev) * MOUSE_GAIN
                self.mouse_prev = p
            else:
                self.mouse_prev = None
            down = ht.pinch < 0.3 if not self.mouse_button else ht.pinch < 0.45  # click (sticky while held)
            if down != self.mouse_button:
                self.mouse_button = down
                actions.append("mouse_down" if down else "mouse_up")
            return actions, mouse_move

        if not self.armed(t):
            return actions, None

        # --- two hands: L frame = screenshot, both pinching = zoom ---
        both = list(tracks.values())
        if len(both) == 2:
            a, b = both
            if a.pose == b.pose == "L" and min(t - a.since, t - b.since) >= self.hold("frame") and not (a.fired or b.fired):
                a.fired = b.fired = True
                actions.append("screenshot")
            if a.pose == b.pose == "pinch":
                d = float(np.linalg.norm(a.center - b.center))
                if self.zoom_d is None:
                    self.zoom_d = d
                elif d > self.zoom_d * ZOOM_STEP:
                    actions.append("zoom_in")
                    self.zoom_d = d
                elif d < self.zoom_d / ZOOM_STEP:
                    actions.append("zoom_out")
                    self.zoom_d = d
                self._refresh(actions, t)
                return actions, None
        self.zoom_d = None

        # --- one hand ---
        for ht in tracks.values():
            if ht.raw != ht.pose:
                continue  # the hand is changing shape: wait until it settles
            if ht.pose in ("three", "two") and t >= ht.cooldown:
                ht.path.append((t, ht.center.copy()))
                while ht.path and t - ht.path[0][0] > SWIPE_TIME:
                    ht.path.popleft()
                d = ht.center - ht.path[0][1]
                dist = float(np.linalg.norm(d)) / ht.size
                if dist > SWIPE_DIST and max(abs(d[0]), abs(d[1])) > 2 * min(abs(d[0]), abs(d[1])):
                    actions.append(self._swipe(ht.pose, d))
                    ht.cooldown = t + COOLDOWN
                    ht.path.clear()
            elif ht.pose == "pinch":
                if ht.pinch_y is None:
                    ht.pinch_y = ht.center[1]
                moved = (ht.pinch_y - ht.center[1]) / ht.size  # up is positive
                if moved > VOLUME_STEP:
                    actions.append("volume_up")
                    ht.pinch_y -= VOLUME_STEP * ht.size
                elif moved < -VOLUME_STEP:
                    actions.append("volume_down")
                    ht.pinch_y += VOLUME_STEP * ht.size
            elif ht.pose in ("fist", "thumb_up", "thumb_down") and not ht.fired:
                if t - ht.since >= self.hold(ht.pose) and ht.speed < STILL * 1.5:
                    ht.fired = True
                    actions.append({"fist": "playpause", "thumb_up": "maximize", "thumb_down": "minimize"}[ht.pose])
        self._refresh(actions, t)
        return actions, None

    def _swipe(self, pose: str, d) -> str:
        if abs(d[1]) > abs(d[0]):  # vertical
            if pose == "three":
                return "overview" if d[1] < 0 else "close_overview"
            return "none"
        left = d[0] < 0
        if pose == "three":
            nxt = left if self.natural else not left
            return "workspace_next" if nxt else "workspace_prev"
        return "app_next" if left == self.natural else "app_prev"

    def _refresh(self, actions: list, t: float) -> None:
        if any(a not in ("none", "armed") for a in actions):
            self.armed_until = t + ARMED_FOR


# what each action presses (key names from vinput.KEYS)
COMBOS = {
    "workspace_next": ("LEFTMETA", "PAGEDOWN"),
    "workspace_prev": ("LEFTMETA", "PAGEUP"),
    "overview": ("LEFTMETA",),
    "close_overview": ("ESC",),
    "app_next": ("LEFTALT", "TAB"),
    "app_prev": ("LEFTALT", "LEFTSHIFT", "TAB"),
    "playpause": ("PLAYPAUSE",),
    "volume_up": ("VOLUMEUP",),
    "volume_down": ("VOLUMEDOWN",),
    "maximize": ("LEFTMETA", "UP"),
    "minimize": ("LEFTMETA", "H"),
    "zoom_in": ("LEFTCTRL", "EQUAL"),
    "zoom_out": ("LEFTCTRL", "MINUS"),
    "screenshot": ("SYSRQ",),
}
LABELS = {
    "armed": "Armed", "workspace_next": "Next workspace", "workspace_prev": "Previous workspace",
    "overview": "Overview", "close_overview": "Close overview", "app_next": "Switch app",
    "app_prev": "Switch app (back)", "playpause": "Play / pause", "volume_up": "Volume +",
    "volume_down": "Volume -", "maximize": "Maximize", "minimize": "Minimize", "zoom_in": "Zoom in",
    "zoom_out": "Zoom out", "screenshot": "Screenshot", "mouse_on": "Air mouse ON",
    "mouse_off": "Air mouse off", "mouse_down": "", "mouse_up": "",
}
