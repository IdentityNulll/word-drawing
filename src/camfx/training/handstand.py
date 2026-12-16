"""Is this a handstand, and for how long?

    timer = HoldTimer()
    event = timer.update(is_handstand(body), t)    # "start", a Hold when one ends, or None
    timer.seconds(t)                               # the running clock (0 when not up)
"""

from dataclasses import dataclass

from camfx.core.pose import NOSE, SEEN, Body

MIN_HOLD = 1.0     # shorter than this isn't a hold (failed kick-ups, cartwheels)
START_AFTER = 0.2  # be up this long before the clock shows; it still counts from the first moment
END_AFTER = 0.35   # be down this long before it ends; the time stops at the first moment down
LOST_FOR = 1.0     # tracking may lose you for this long without ending the hold


def is_handstand(body: Body | None) -> bool | None:
    """True / False, or None when the camera can't tell (nobody there, or too little of you visible).

    Up means: hips well above the shoulders, hands below the shoulders, and BOTH feet up above the
    hips' half-way line. The feet rule is what tells it from a downward dog or a half kick-up.
    Legs may be straight, split or tucked, and leaning on a wall is fine."""
    if body is None or not body.seen("shoulder") or not body.seen("hip"):
        return None
    shoulder, hip = body.mid("shoulder"), body.mid("hip")
    torso = max(float(((shoulder - hip) ** 2).sum()) ** 0.5, 1.0)
    if shoulder[1] - hip[1] < 0.5 * torso:     # y grows downwards: hips must be above the shoulders
        return False
    wrists = body.seen("wrist")
    if wrists and max(w[1] for w in wrists) < shoulder[1] + 0.2 * torso:
        return False                           # hands aren't on the floor
    feet = body.seen("ankle") or body.seen("knee")  # feet out of the top of the picture: use the knees
    if not feet:
        return None
    halfway = (shoulder[1] + hip[1]) / 2
    return all(f[1] < halfway for f in feet)


def framing(body: Body | None, height: int) -> tuple[bool, str]:
    """While you stand there: will a handstand fit in the picture? (ok, message)"""
    if body is None:
        return False, "Step into the picture"
    if not body.seen("ankle"):  # one is enough: from the side, one foot hides the other
        return False, "Move back: I can't see your feet"
    feet = max(p[1] for p in body.seen("ankle"))
    standing = feet - body.points[NOSE][1]
    if body.vis[NOSE] < SEEN or standing <= 0:
        return True, "Ready: kick up whenever you like"
    # Hands to toes is about 1.4x nose to ankles, and it stands where your feet are now.
    if feet - 1.4 * standing < 0 or feet > 0.98 * height:
        return False, "Move back a bit, or your feet will leave the picture"
    return True, "Ready: kick up whenever you like"


@dataclass
class Hold:
    start: float
    seconds: float


class HoldTimer:
    """Turns a wobbly per-frame yes / no / don't-know into clean holds. Times are backdated to when
    things really happened, so the waiting above never adds to or cuts from your time."""

    def __init__(self) -> None:
        self.holding = False
        self._up_since = None    # first moment up (of this hold, or of one that may be starting)
        self._last_up = None     # newest moment you were certainly up
        self._down_since = None  # first moment down, while we wait to be sure

    def _finish(self, end: float):
        start, was_holding = self._up_since, self.holding
        self.holding, self._up_since, self._last_up, self._down_since = False, None, None, None
        if was_holding and end - start >= MIN_HOLD:
            return Hold(start, end - start)
        return None

    def update(self, up: bool | None, t: float):
        done = None
        # Lost for too long (walked off, camera dropped): it ended when you were last seen up.
        if self._last_up is not None and up is not False and t - self._last_up > LOST_FOR:
            done = self._finish(self._down_since or self._last_up)
        if up:
            self._down_since = None
            self._last_up = t
            if self._up_since is None:
                self._up_since = t
            if not self.holding and t - self._up_since >= START_AFTER:
                self.holding = True
                return done or "start"
        elif up is False and self._last_up is not None:
            if self._down_since is None:
                # Lost, then seen again already down: you came down somewhere in the gap.
                self._down_since = t if t - self._last_up < 0.25 else self._last_up
            if not self.holding or t - self._down_since >= END_AFTER:
                done = self._finish(self._down_since) or done
        return done

    def stop(self):
        """Quitting in the middle of a hold: keep what you did so far."""
        return self._finish(self._last_up) if self._last_up is not None else None

    def seconds(self, t: float) -> float:
        if not self.holding:
            return 0.0
        return max(0.0, (self._down_since or t) - self._up_since)
