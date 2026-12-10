"""Record your own voice for gojo.py's lines (Blue, Red, Purple).

Run:  uv run record-voice           record all three
      uv run record-voice red       just one
      uv run record-voice --reset   delete your recordings (back to the generated voice)

For each line: a countdown, then it records ~2.5 seconds, trims the silence, plays it back,
and asks whether to keep it. Saved as voices/my_<line>.wav (kept out of git: your voice is yours).
"""

import sys
import time

import numpy as np
import sounddevice as sd

from camfx.core.voices import LINES, SR, VOICE_DIR, dramatic, write_wav

SECONDS = 2.5


def trim(x: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    loud = np.flatnonzero(np.abs(x) > threshold * max(np.abs(x).max(), 1e-6) * 4)
    if not len(loud):
        return x
    pad = int(SR * 0.08)
    return x[max(0, loud[0] - pad): loud[-1] + pad]


def record_line(line: str) -> None:
    while True:
        print(f'\nSay: "{LINES[line]}"   (or anything you like for {line.upper()})')
        for n in (3, 2, 1):
            print(f"  {n}...", end=" ", flush=True)
            time.sleep(0.7)
        print("  RECORDING")
        x = sd.rec(int(SR * SECONDS), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        x = trim(x[:, 0])
        if np.abs(x).max() < 0.01:
            print("  Didn't hear anything. Is the microphone on?")
        x = x / max(np.abs(x).max(), 1e-6) * 0.9
        echo = input("  Add the big echo effect? [Y/n] ").strip().lower() != "n"
        final = dramatic(x) if echo else x
        print("  Playing it back...")
        sd.play(final, SR)
        sd.wait()
        answer = input("  Keep it? [Enter = keep / r = record again / s = skip] ").strip().lower()
        if answer == "r":
            continue
        if answer != "s":
            write_wav(VOICE_DIR / f"my_{line}.wav", final)
            print(f"  Saved voices/my_{line}.wav")
        return


def main() -> None:
    args = sys.argv[1:]
    if args == ["--reset"]:
        for f in VOICE_DIR.glob("my_*.wav"):
            f.unlink()
            print("deleted", f.name)
        return
    lines = [a for a in args if a in LINES] or list(LINES)
    print("Recording voice lines for gojo.py. Speak close to the microphone.")
    for line in lines:
        record_line(line)
    print("\nDone. gojo.py uses your recordings from now on.")


if __name__ == "__main__":
    main()
