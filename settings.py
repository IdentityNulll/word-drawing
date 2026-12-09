"""Small saved settings (settings.json): which camera you used last, per-camera settings
(rotation, mirror, clean-up) and app-wide drawing settings (colour, thickness, ...).

Camera settings are stored per camera *name*, not number: numbers can change when you plug things in.
The phone's two lenses count as two cameras ("Phone Cam:front" / "Phone Cam:back"): they come in
turned different ways, so each keeps its own rotation.

The phone lens itself is chosen in .phone_lens, which ./phone_cam.sh watches and switches to live.
"""

import json
from pathlib import Path

FILE = Path(__file__).parent / "settings.json"
LENS_FILE = Path(__file__).parent / ".phone_lens"


def _load() -> dict:
    try:
        data = json.loads(FILE.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data: dict) -> None:
    FILE.write_text(json.dumps(data, indent=2) + "\n")


# --- per camera ---------------------------------------------------------------------------------

def get(camera: str, key: str, default):
    return _load().get("cameras", {}).get(camera, {}).get(key, default)


def put(camera: str, key: str, value) -> None:
    data = _load()
    data.setdefault("cameras", {}).setdefault(camera, {})[key] = value
    _save(data)


def reset_camera(camera: str) -> None:
    data = _load()
    data.get("cameras", {}).pop(camera, None)
    _save(data)


def last_camera() -> str | None:
    return _load().get("last_camera")


def set_last_camera(camera: str) -> None:
    data = _load()
    data["last_camera"] = camera
    _save(data)


# --- app-wide (drawing look and feel) --------------------------------------------------------------

def app_get(key: str, default, section: str = "app"):
    """section: "app" = the drawing app, "gojo" = the Gojo effects app, ..."""
    return _load().get(section, {}).get(key, default)


def app_put(key: str, value, section: str = "app") -> None:
    data = _load()
    data.setdefault(section, {})[key] = value
    _save(data)


def reset_app(section: str = "app") -> None:
    data = _load()
    data.pop(section, None)
    _save(data)


# --- phone lens ---------------------------------------------------------------------------------

def phone_lens() -> str:
    try:
        lens = LENS_FILE.read_text().strip()
    except OSError:
        return "front"
    return lens if lens in ("front", "back") else "front"


def set_phone_lens(lens: str) -> None:
    LENS_FILE.write_text(lens + "\n")
