"""Where things live, relative to the project folder (the one with README.md and pyproject.toml).

Code is in src/camfx/; everything the apps download, save or remember stays in the project folder:
  models/        MediaPipe models (see README: Setup)
  snapshots/     pictures saved with s
  voices/        voice lines (generated, or recorded with uv run record-voice)
  history/       your handstand times
  clips/         videos of your longer handstands
  settings.json  your saved settings
"""

import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # src/camfx/paths.py -> the project folder
MODELS = ROOT / "models"
SNAPSHOTS = ROOT / "snapshots"
VOICES = ROOT / "voices"
HISTORY = ROOT / "history"
CLIPS = ROOT / "clips"
SETTINGS = ROOT / "settings.json"
PHONE_LENS = ROOT / ".phone_lens"           # written by the apps, read by phone_cam.sh


def snapshot_name(app: str, ext: str = "png") -> str:
    """A new file name in snapshots/ for a saved picture, e.g. snapshots/draw-20261210-153012.png."""
    SNAPSHOTS.mkdir(exist_ok=True)
    return str(SNAPSHOTS / f"{app}-{time.strftime('%Y%m%d-%H%M%S')}.{ext}")
