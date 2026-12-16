"""Films every hold by itself, and keeps the video only if the hold was long enough.

    rec = ClipRecorder()
    rec.add(frame, t)             # every frame: the last 2 seconds are always remembered
    rec.start()                   # a hold began: the video starts with those 2 seconds (the kick-up)
    rec.finish(name, t)           # it ended: film 1 more second, then save as clips/<name>.mp4
    rec.discard()                 # too short: delete it

Frames are kept as JPEGs (about 20x smaller) and written by ffmpeg from a separate thread, so the
camera picture never waits for it. The video is an even 30 fps whatever the camera does, so it plays
at real speed.
"""

import queue
import subprocess
import threading
from collections import deque

import cv2

from camfx.paths import CLIPS

FPS = 30
BEFORE = 2.0   # seconds before the clock starts
AFTER = 1.0    # seconds after you come down
MAX_GAP = 1.0  # camera was gone longer than this: skip it instead of filling it with a still picture


class _Writer(threading.Thread):
    """One video file. Frames go to a temporary file; close() gives it its real name or deletes it."""

    def __init__(self, number: int) -> None:
        super().__init__(daemon=True)
        CLIPS.mkdir(exist_ok=True)
        self.temp = CLIPS / f".recording-{number}.mp4"
        self.keep_as = None  # not "name": threads already have one
        self.saved = None   # the finished file
        self.error = None
        self._q: queue.Queue = queue.Queue()
        self._ff = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "mjpeg", "-framerate", str(FPS), "-i", "-",
             "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.temp)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            start_new_session=True)  # Ctrl+C in the terminal must not cut the file short
        self.start()

    def put(self, jpeg: bytes) -> None:
        self._q.put(jpeg)

    def close(self, name: str | None) -> None:
        self.keep_as = name
        self._q.put(None)

    def run(self) -> None:
        while (jpeg := self._q.get()) is not None:
            if self.error is None:
                try:
                    self._ff.stdin.write(jpeg)
                except OSError as e:  # ffmpeg died (disk full?): say so at the end
                    self.error = str(e)
        _, err = self._ff.communicate()
        if self._ff.returncode != 0:
            self.error = err.decode(errors="replace").strip() or self.error or "ffmpeg failed"
        if self.keep_as and not self.error:
            target = CLIPS / f"{self.keep_as}.mp4"
            self.temp.replace(target)
            self.saved = target
        else:
            self.temp.unlink(missing_ok=True)


class ClipRecorder:
    def __init__(self) -> None:
        self._before: deque = deque(maxlen=int(BEFORE * FPS))
        self._writer: _Writer | None = None   # the hold being filmed
        self._ending = None                   # (name, time to stop) during the last second
        self._closing: list[_Writer] = []     # finishing in the background
        self._next = None                     # when the next 30 fps frame is due
        self._size = None
        self._count = 0

    @property
    def recording(self) -> bool:
        """Filming a hold (not counting the extra second at the end)."""
        return self._writer is not None and self._ending is None

    @property
    def ending(self) -> bool:
        """Filming the extra second after a hold that will be kept."""
        return self._ending is not None

    def add(self, frame, t: float) -> None:
        if self._ending and t >= self._ending[1]:
            self._close(self._ending[0])
        if frame.shape != self._size:  # the picture was turned: a video can't change shape half-way
            self._size = frame.shape
            self._before.clear()
            self._close(self._ending[0] if self._ending else None)
        if self._next is None or t - self._next > MAX_GAP:
            self._next = t
        copies = 0
        while self._next <= t:  # camera slower than 30 fps: repeat the frame; faster: skip some
            self._next += 1 / FPS
            copies += 1
        if not copies:
            return
        jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        for _ in range(copies):
            self._before.append(jpeg)
            if self._writer:
                self._writer.put(jpeg)

    def start(self) -> None:
        if self._writer:  # kicked up again within a second of the last hold
            self._close(self._ending[0] if self._ending else None)
        self._count += 1
        self._writer = _Writer(self._count)
        for jpeg in self._before:
            self._writer.put(jpeg)

    def finish(self, name: str, t: float) -> None:
        if self._writer:
            self._ending = (name, t + AFTER)

    def discard(self) -> None:
        self._close(None)

    def _close(self, name: str | None) -> None:
        if self._writer:
            self._writer.close(name)
            self._closing.append(self._writer)
        self._writer, self._ending = None, None

    def finished(self) -> list:
        """Videos that were completed since the last call: (path, None) or (None, error)."""
        done = [w for w in self._closing if not w.is_alive()]
        self._closing = [w for w in self._closing if w.is_alive()]
        return [(w.saved, w.error) for w in done if w.saved or w.error]

    def close(self) -> list:
        """Quitting: save what is ending, drop what isn't, wait for the files."""
        self._close(self._ending[0] if self._ending else None)
        for w in self._closing:
            w.join(timeout=30)
        return self.finished()
