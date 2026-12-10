"""A virtual keyboard and mouse, so gestures can press keys and move the pointer.

Works on Wayland (GNOME), where faking input the X11 way (xdotool) is blocked: we create real
input devices through the kernel's /dev/uinput, and the desktop treats them like a plugged-in
keyboard and mouse. No extra packages: just the kernel's uinput ioctls.

    kb = VirtualInput()
    kb.combo("LEFTMETA", "PAGEDOWN")   # Super+Page Down: next workspace
    kb.move(15, -4)                    # move the pointer
    kb.click()
    kb.close()                         # always: releases anything still held

Needs write access to /dev/uinput (this machine grants it to the logged-in user).
"""

import fcntl
import os
import struct
import time

# from linux/input-event-codes.h
KEYS = {
    "ESC": 1, "MINUS": 12, "EQUAL": 13, "TAB": 15, "H": 35, "LEFTCTRL": 29, "LEFTSHIFT": 42,
    "LEFTALT": 56, "SYSRQ": 99, "UP": 103, "PAGEUP": 104, "PAGEDOWN": 109, "VOLUMEDOWN": 114,
    "VOLUMEUP": 115, "LEFTMETA": 125, "PLAYPAUSE": 164,
}
BTN_LEFT = 0x110
EV_SYN, EV_KEY, EV_REL = 0, 1, 2
REL_X, REL_Y = 0, 1

# from linux/uinput.h
UI_SET_EVBIT, UI_SET_KEYBIT, UI_SET_RELBIT = 0x40045564, 0x40045565, 0x40045566
UI_DEV_SETUP, UI_DEV_CREATE, UI_DEV_DESTROY = 0x405C5503, 0x5501, 0x5502
BUS_VIRTUAL = 0x06


class _Device:
    def __init__(self, name: str, keys: list, rel: bool) -> None:
        self.fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_KEY)
        for k in keys:
            fcntl.ioctl(self.fd, UI_SET_KEYBIT, k)
        if rel:
            fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_REL)
            fcntl.ioctl(self.fd, UI_SET_RELBIT, REL_X)
            fcntl.ioctl(self.fd, UI_SET_RELBIT, REL_Y)
        # struct uinput_setup: input_id (bus, vendor, product, version) + name[80] + ff_effects_max
        setup = struct.pack("HHHH80sI", BUS_VIRTUAL, 0x1209, 0x6E57 if rel else 0x6E56, 1,
                            name.encode()[:79], 0)
        fcntl.ioctl(self.fd, UI_DEV_SETUP, setup)
        fcntl.ioctl(self.fd, UI_DEV_CREATE)

    def emit(self, etype: int, code: int, value: int) -> None:
        t = time.time()
        os.write(self.fd, struct.pack("llHHi", int(t), int((t % 1) * 1e6), etype, code, value))

    def sync(self) -> None:
        self.emit(EV_SYN, 0, 0)

    def close(self) -> None:
        try:
            fcntl.ioctl(self.fd, UI_DEV_DESTROY)
        finally:
            os.close(self.fd)


class VirtualInput:
    def __init__(self) -> None:
        self.keyboard = _Device("camera-control gestures (keyboard)", list(KEYS.values()), rel=False)
        self.mouse = _Device("camera-control gestures (mouse)", [BTN_LEFT], rel=True)
        self.down: set = set()
        self.button_down = False
        time.sleep(0.4)  # give the desktop a moment to notice the new devices

    # --- keyboard -----------------------------------------------------------------------------------

    def press(self, key: str) -> None:
        code = KEYS[key]
        self.keyboard.emit(EV_KEY, code, 1)
        self.keyboard.sync()
        self.down.add(code)

    def release(self, key: str) -> None:
        code = KEYS[key]
        self.keyboard.emit(EV_KEY, code, 0)
        self.keyboard.sync()
        self.down.discard(code)

    def combo(self, *keys: str, hold: float = 0.03) -> None:
        """Press keys in order, then release them in reverse: combo("LEFTMETA", "PAGEDOWN")."""
        try:
            for k in keys:
                self.press(k)
                time.sleep(0.01)
            time.sleep(hold)
        finally:
            for k in reversed(keys):
                self.release(k)
                time.sleep(0.01)

    # --- mouse --------------------------------------------------------------------------------------

    def move(self, dx: float, dy: float) -> None:
        dx, dy = int(round(dx)), int(round(dy))
        if dx:
            self.mouse.emit(EV_REL, REL_X, dx)
        if dy:
            self.mouse.emit(EV_REL, REL_Y, dy)
        if dx or dy:
            self.mouse.sync()

    def button(self, down: bool) -> None:
        if down != self.button_down:
            self.mouse.emit(EV_KEY, BTN_LEFT, 1 if down else 0)
            self.mouse.sync()
            self.button_down = down

    def click(self) -> None:
        self.button(True)
        time.sleep(0.03)
        self.button(False)

    # --- cleanup ------------------------------------------------------------------------------------

    def release_all(self) -> None:
        for code in list(self.down):
            self.keyboard.emit(EV_KEY, code, 0)
        self.keyboard.sync()
        self.down.clear()
        self.button(False)

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.keyboard.close()
            self.mouse.close()


class DryRun:
    """Same interface, but only prints: for testing gestures without touching the desktop."""

    def __init__(self) -> None:
        self.log: list = []

    def combo(self, *keys: str, hold: float = 0.0) -> None:
        self.log.append("+".join(keys))

    def move(self, dx: float, dy: float) -> None:
        pass

    def button(self, down: bool) -> None:
        self.log.append("mouse down" if down else "mouse up")

    def click(self) -> None:
        self.log.append("click")

    def close(self) -> None:
        pass
