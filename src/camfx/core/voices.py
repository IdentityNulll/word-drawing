"""Voice lines for gojo.py.

For each line the app uses, in this order:
  voices/my_<line>.wav   your own recording (make them with: uv run record-voice)
  voices/tts_<line>.wav  a generated voice (espeak-ng, made deeper + echo), created on first use

    lines = load_all()          # {"blue": samples, "red": ..., "purple": ...} at 44.1 kHz
"""

import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from camfx.paths import VOICES

SR = 44100
VOICE_DIR = VOICES
LINES = {
    "blue": "Cursed technique lapse. Blue.",
    "red": "Reversal. Red.",
    "purple": "Hollow. Purple.",
}


def read_wav(path: Path) -> np.ndarray:
    """Mono float32 at SR, whatever the file's own rate / channels / sample size."""
    with wave.open(str(path), "rb") as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype).astype(np.float32)
    x = (x - 128) / 128 if width == 1 else x / float(np.iinfo(dtype).max)
    x = x.reshape(-1, ch).mean(axis=1)
    if rate != SR:
        x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)
    return x


def write_wav(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def dramatic(x: np.ndarray) -> np.ndarray:
    """Make a voice sound bigger: a bit deeper and slower, plus a hall-like echo."""
    x = np.interp(np.arange(0, len(x), 0.88), np.arange(len(x)), x)  # 12% lower and slower
    out = np.concatenate([x, np.zeros(int(SR * 0.6))])
    for delay, gain in ((0.045, 0.45), (0.09, 0.3), (0.16, 0.2), (0.27, 0.12)):
        d = int(SR * delay)
        out[d:d + len(x)] += gain * x
    return (out / max(np.abs(out).max(), 1e-6) * 0.9).astype(np.float32)


def generate(line: str) -> Path | None:
    """Speak a line with espeak-ng into voices/tts_<line>.wav. None if espeak-ng isn't installed."""
    target = VOICE_DIR / f"tts_{line}.wav"
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.wav"
        try:
            subprocess.run(["espeak-ng", "-v", "en-us+m3", "-s", "120", "-p", "22", "-a", "190",
                            "-w", str(raw), LINES[line]], check=True, capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        write_wav(target, dramatic(read_wav(raw)))
    return target


def load(line: str) -> np.ndarray | None:
    mine = VOICE_DIR / f"my_{line}.wav"
    if mine.exists():
        return read_wav(mine)
    tts = VOICE_DIR / f"tts_{line}.wav"
    if tts.exists() or generate(line):
        return read_wav(tts)
    return None


def load_all() -> dict:
    return {line: buf for line in LINES if (buf := load(line)) is not None}


def say(words: str) -> np.ndarray | None:
    """Speak any words right now with espeak-ng (plain voice, no echo; takes a moment, so call it from a
    thread). None if espeak-ng isn't installed."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "say.wav"
        try:
            subprocess.run(["espeak-ng", "-v", "en-us", "-s", "150", "-a", "190", "-w", str(raw), words],
                           check=True, capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return read_wav(raw)
