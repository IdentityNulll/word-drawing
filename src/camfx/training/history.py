"""Your saved holds: history/handstand.csv, one line per hold (opens in any spreadsheet).

    when,seconds
    2026-12-16 18:04:31,12.4
"""

import csv
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import cv2
import numpy as np

from camfx.core.ui import ACCENT, GREY, WHITE, text, text_width
from camfx.paths import HISTORY

FILE = HISTORY / "handstand.csv"
STAMP = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class Entry:
    when: datetime
    seconds: float


def clock(seconds: float) -> str:
    """12.4s, or 1:03.2 from a minute up."""
    tenths = int(seconds * 10 + 1e-6)  # cut, not rounded: never show more than you held
    m, rest = divmod(tenths, 600)
    return f"{m}:{rest // 10:02d}.{rest % 10}" if m else f"{rest // 10}.{rest % 10}s"


class History:
    def __init__(self, file=FILE) -> None:
        self.file = file
        self.entries: list[Entry] = []
        self._removed: list[Entry] = []
        self._skipped: list[list[str]] = []  # lines we couldn't read (hand-edited?): kept, not deleted
        if file.exists():
            with open(file, newline="") as f:
                for row in csv.reader(f):
                    try:
                        self.entries.append(Entry(datetime.strptime(row[0], STAMP), float(row[1])))
                    except (ValueError, IndexError):
                        if row and row[0] != "when":
                            self._skipped.append(row)
        self.entries.sort(key=lambda e: e.when)

    def _write(self) -> None:
        """Write a new file, then swap it in: a crash half-way can't lose your history."""
        self.file.parent.mkdir(exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["when", "seconds"])
            out.writerows([e.when.strftime(STAMP), f"{e.seconds:.2f}"] for e in self.entries)
            out.writerows(self._skipped)
        os.replace(tmp, self.file)

    def add(self, when: datetime, seconds: float) -> bool:
        """Save a hold. True if it's a new personal best (your very first one isn't announced)."""
        best = self.best()
        self.entries.append(Entry(when.replace(microsecond=0), round(seconds, 2)))
        self.entries.sort(key=lambda e: e.when)
        self._write()
        return best > 0 and seconds > best

    def remove_last(self) -> Entry | None:
        if not self.entries:
            return None
        e = self.entries.pop()
        self._removed.append(e)
        self._write()
        return e

    def restore(self) -> Entry | None:
        if not self._removed:
            return None
        e = self._removed.pop()
        self.entries.append(e)
        self.entries.sort(key=lambda x: x.when)
        self._write()
        return e

    # --- numbers --------------------------------------------------------------------------------

    def best(self, day: date | None = None) -> float:
        return max((e.seconds for e in self.entries if day is None or e.when.date() == day), default=0.0)

    def on(self, day: date) -> list[Entry]:
        return [e for e in self.entries if e.when.date() == day]

    def print_table(self) -> None:
        if not self.entries:
            print("No handstands saved yet. Start with: uv run handstand")
            return
        best = self.best()
        print(f"{len(self.entries)} holds, best {clock(best)}\n")
        day = None
        for e in self.entries:
            if e.when.date() != day:
                day = e.when.date()
                holds = self.on(day)
                print(f"{day:%a %d %b %Y}   best {clock(self.best(day))}   {len(holds)} hold{'s' * (len(holds) != 1)}"
                      f"   total {clock(sum(h.seconds for h in holds))}")
            print(f"   {e.when:%H:%M}   {clock(e.seconds):>8}{'   <- best ever' if e.seconds == best else ''}")


# --- the history screen ----------------------------------------------------------------------------

SURFACE, TILE, GRID = (26, 26, 26), (40, 40, 40), (62, 62, 62)
BAR = (112, 176, 70)


def _nice_step(top: float) -> float:
    for step in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600):
        if top / step <= 4:
            return step
    return 1200


def _big(img, s, org, scale, color=WHITE, thick=2) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def screen(history: History, today: date, days: int = 14, size=(960, 620)) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), SURFACE, np.uint8)
    _big(img, "Handstand history", (30, 46), 0.9)

    holds = history.on(today)
    tiles = [("Best ever", clock(history.best()) if history.entries else "-"),
             ("Best today", clock(history.best(today)) if holds else "-"),
             ("Holds today", str(len(holds))),
             ("Time upside down today", clock(sum(e.seconds for e in holds)) if holds else "-")]
    tw = (w - 60 - 3 * 12) // 4
    for i, (label, value) in enumerate(tiles):
        x = 30 + i * (tw + 12)
        cv2.rectangle(img, (x, 66), (x + tw, 150), TILE, -1)
        text(img, label, (x + 14, 90), 0.47, GREY)
        _big(img, value, (x + 14, 134), 1.05)

    # Best hold of each day, last two weeks
    x0, x1, top, base = 76, 610, 222, h - 78
    text(img, f"Best hold each day, last {days} days", (30, 186), 0.55)
    span = [today - timedelta(days=days - 1 - i) for i in range(days)]
    bests = [history.best(d) for d in span]
    step = _nice_step(max(max(bests), 4))
    ymax = step * max(1, int(np.ceil(max(max(bests), 4) / step)))
    for i in range(int(ymax / step) + 1):
        y = int(base - (base - top) * i * step / ymax)
        cv2.line(img, (x0, y), (x1, y), GRID, 1)
        v = i * step
        label = f"{v}s" if v < 60 else f"{v // 60}:{v % 60:02d}"
        text(img, label, (x0 - 10 - text_width(label, 0.42), y + 5), 0.42, GREY)
    slot = (x1 - x0) / days
    best_i = int(np.argmax(bests))
    for i, (d, b) in enumerate(zip(span, bests)):
        cx = int(x0 + slot * (i + 0.5))
        if b > 0:
            y = int(base - (base - top) * b / ymax)
            half = int(min(12, slot * 0.35))
            r = min(4, max(0, base - y))
            cv2.rectangle(img, (cx - half, y + r), (cx + half, base), BAR, -1)
            cv2.rectangle(img, (cx - half + r, y), (cx + half - r, y + r), BAR, -1)
            for sx in (cx - half + r, cx + half - r):
                cv2.circle(img, (sx, y + r), r, BAR, -1, cv2.LINE_AA)
            if i in (best_i, days - 1):  # name the highest one and today, not every bar
                label = clock(b)
                text(img, label, (cx - text_width(label, 0.45) // 2, y - 8), 0.45)
        if (days - 1 - i) % 3 == 0:
            label = "today" if d == today else f"{d.day} {d:%b}"
            text(img, label, (cx - text_width(label, 0.42) // 2, base + 22), 0.42, WHITE if d == today else GREY)
    if not any(bests):
        msg = "No holds in the last two weeks" if history.entries else "No holds yet: go kick up!"
        text(img, msg, ((x0 + x1 - text_width(msg, 0.6)) // 2, (top + base) // 2), 0.6, GREY)

    # Newest holds
    lx = 660
    text(img, "Latest holds", (lx, 186), 0.55)
    best = history.best()
    for i, e in enumerate(list(reversed(history.entries))[:11]):
        y = 222 + i * 30
        d = e.when.date()
        day = "today" if d == today else "yesterday" if d == today - timedelta(days=1) else f"{e.when.day} {e.when:%b}"
        text(img, f"{day} {e.when:%H:%M}", (lx, y), 0.47, GREY)
        value = clock(e.seconds)
        text(img, value, (lx + 205 - text_width(value, 0.55), y), 0.55)
        if e.seconds == best:
            text(img, "best", (lx + 220, y), 0.47, ACCENT)

    text(img, "h back to the camera    x remove the latest hold    z put it back    q quit", (30, h - 20), 0.48, GREY)
    return img
