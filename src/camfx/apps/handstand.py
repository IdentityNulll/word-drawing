"""Handstand timer: kick up and the clock starts by itself, come down and your time is saved.

Put the camera low and far enough away that all of you fits, hands to toes. You don't have to look
at the screen: it beeps when the clock starts, counts out loud, chimes when you pass your best,
and says your time when you come down.

Every hold is filmed, from 2 seconds before you kick up. Holds of 5 seconds or more are kept in
clips/; the video of a shorter one is deleted (its time still goes into your history).

Run:
  uv run handstand               pick a camera in a window
  uv run handstand 10            phone camera directly
  uv run handstand --history     print all your holds (no camera)
  uv run handstand clip.mp4      time the handstands in a video you filmed (add --save to keep them)

Keys:  h history   x remove the latest hold   z put it back   p play the last video
       Tab settings   s save picture
       q quit   v switch camera   f fullscreen   r / e rotate   m mirror   k clean-up
       l phone lens   d body lines   Esc
"""

import argparse
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from camfx.core import settings
from camfx.core.camapp import CameraFeed, Toast, set_fullscreen
from camfx.core.camera import quiet_native_logs
from camfx.core.picker import WINDOW, camera_by_index, choose_camera, ensure_window, fit_window, window_closed
from camfx.core.pose import PoseTracker, draw_body
from camfx.core.sound import SR, Synth
from camfx.core.ui import ACCENT, GREY, WHITE, Panel, text, text_width
from camfx.core.voices import say
from camfx.paths import CLIPS, snapshot_name
from camfx.training.handstand import Hold, HoldTimer, framing, is_handstand
from camfx.training.history import History, clock, screen
from camfx.training.recorder import ClipRecorder

SECTION = "handstand"
DEFAULTS = {"count": "Every 5 s", "speak": True, "sound": "100%", "video": "5 s or more", "body": True, "hud": True}
COUNTS = {"Off": 0, "Every 5 s": 5, "Every 10 s": 10}
SOUND_LEVELS = {"Off": 0.0, "30%": 0.3, "50%": 0.5, "70%": 0.7, "100%": 1.0}
VIDEOS = {"Off": None, "5 s or more": 5.0, "10 s or more": 10.0, "20 s or more": 20.0, "Every hold": 0.0}
SHOW_RESULT = 6.0  # seconds your time stays big on the screen after you come down
NOT_READY = (90, 190, 255)


class Prefs:
    def __init__(self) -> None:
        self.v = {k: settings.app_get(k, d, SECTION) for k, d in DEFAULTS.items()}

    def __getitem__(self, k):
        return self.v[k]

    def set(self, k, value) -> None:
        self.v[k] = value
        settings.app_put(k, value, SECTION)

    def reset(self) -> None:
        settings.reset_app(SECTION)
        self.v = dict(DEFAULTS)


def step_through(options, current, step):
    keys = list(options)
    return keys[(keys.index(current) + step) % len(keys)] if current in keys else keys[0]


# --- sound -----------------------------------------------------------------------------------------

def _notes(freqs, each=0.12, ring=0.35) -> np.ndarray:
    out = np.zeros(int(SR * (each * len(freqs) + ring)))
    for i, f in enumerate(freqs):
        a = int(SR * each * i)
        t = np.arange(len(out) - a) / SR
        out[a:] += np.sin(2 * np.pi * f * t) * np.exp(-t * 9) * np.minimum(1, t * 300)
    return (out / np.abs(out).max() * 0.8).astype(np.float32)


class Coach:
    """Everything you hear. Speech is made in a thread so the video never waits for it."""

    def __init__(self, synth) -> None:
        self.synth = synth
        self.beeps = {"start": _notes([880]), "record": _notes([784, 988, 1319]), "down": _notes([660, 440])}

    def beep(self, name: str) -> None:
        if self.synth is not None:
            self.synth.play(self.beeps[name])

    def speak(self, words: str) -> None:
        if self.synth is None:
            return

        def work():
            voice = say(words)
            if voice is not None:
                self.synth.play(voice)

        threading.Thread(target=work, daemon=True).start()


def spoken(seconds: float) -> str:
    """12.4 -> "12 point 4 seconds", 63 -> "1 minute 3 seconds"."""
    tenths = int(seconds * 10 + 1e-6)
    if tenths < 600:
        return f"{tenths // 10} point {tenths % 10} seconds"
    m, s = divmod(tenths // 10, 60)
    return f"{m} minute{'s' * (m > 1)}" + (f" {s} second{'s' * (s > 1)}" if s else "")


# --- one practice session ----------------------------------------------------------------------------

class Session:
    """The timer + what happens when a hold starts, goes on and ends."""

    def __init__(self, history: History, coach: Coach, prefs: Prefs, save: bool, clock_start=None,
                 recorder: ClipRecorder | None = None) -> None:
        self.history, self.coach, self.prefs, self.save = history, coach, prefs, save
        self.clock_start = clock_start  # for video files: the date + time at the start of the video
        self.recorder = recorder
        self.timer = HoldTimer()
        self.holds: list[float] = []
        self.result = None              # (seconds, was it a record) of the hold that just ended
        self.result_until = 0.0
        self._counted = 0
        self._best_before = 0.0
        self._passed_best = False

    def update(self, up, t: float, now: float) -> None:
        """t: when the tracked frame was taken; now: the newest frame's time."""
        event = self.timer.update(up, t)
        if event == "start":
            self.result = None
            self._counted, self._passed_best = 0, False
            self._best_before = self.history.best()
            self.coach.beep("start")
            if self.recorder and VIDEOS.get(self.prefs["video"], 5.0) is not None:
                self.recorder.start()
        elif isinstance(event, Hold):
            self.finish(event, now)
        elif self.recorder and self.recorder.recording and not self.timer.holding:
            self.recorder.discard()  # came straight back down: not a hold
        if self.timer.holding:
            s = self.timer.seconds(now)
            every = COUNTS.get(self.prefs["count"], 5)
            if every and s // every > self._counted:
                self._counted = int(s // every)
                self.coach.speak(str(self._counted * every))
            if not self._passed_best and 0 < self._best_before < s:
                self._passed_best = True
                self.coach.beep("record")

    def finish(self, hold: Hold, now: float) -> None:
        self.holds.append(hold.seconds)
        record = False
        when = (self.clock_start + timedelta(seconds=hold.start) if self.clock_start
                else datetime.now() - timedelta(seconds=now - hold.start))
        if self.save:
            record = self.history.add(when, hold.seconds)
        self.result, self.result_until = (hold.seconds, record), now + SHOW_RESULT
        if self.recorder and self.recorder.recording:
            least = VIDEOS.get(self.prefs["video"], 5.0)
            if least is not None and hold.seconds >= least:
                self.recorder.finish(f"handstand-{when:%Y%m%d-%H%M%S}-{int(hold.seconds * 10) / 10}s", now)
            else:
                self.recorder.discard()
        self.coach.beep("down")
        if self.prefs["speak"]:
            self.coach.speak(spoken(hold.seconds) + (". New record!" if record else ""))
        at = f"  (from {clock(hold.start)} in the video)" if self.clock_start else ""
        print(f"held {clock(hold.seconds)}{'  NEW RECORD' if record else ''}{at}")

    def stop(self, now: float) -> None:
        hold = self.timer.stop()
        if hold:
            self.finish(hold, now)


def big_time(img, value: str, label: str, color) -> None:
    """The time, as large as fits: readable from across the room."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, _), _ = cv2.getTextSize(value, font, 1.0, 2)
    scale = min(0.55 * w / tw, h / 130)
    thick = max(2, round(scale * 2.2))
    (tw, th), _ = cv2.getTextSize(value, font, scale, thick)
    org = ((w - tw) // 2, int(h * 0.12) + th)
    cv2.putText(img, value, org, font, scale, (0, 0, 0), thick + 6, cv2.LINE_AA)
    cv2.putText(img, value, org, font, scale, color, thick, cv2.LINE_AA)
    if label:
        ls = max(0.7, h / 700)
        text(img, label, ((w - text_width(label, ls)) // 2, org[1] + int(45 * ls)), ls, color)


def clip_frame(frame, mirrored: bool, seconds: float) -> np.ndarray:
    """The picture for the video: the right way round (not a mirror image), with a small clock."""
    img = cv2.flip(frame, 1) if mirrored else frame.copy()
    if seconds > 0:
        scale = max(0.9, img.shape[0] / 500)
        org = (int(16 * scale), int(34 * scale))
        for color, thick in (((0, 0, 0), 5), (WHITE, 2)):
            cv2.putText(img, clock(seconds), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return img


def play_last_clip(toast: Toast) -> None:
    clips = sorted(CLIPS.glob("handstand-*.mp4"), key=lambda p: p.stat().st_mtime)
    if not clips:
        toast.show("No videos yet")
        return
    toast.show(f"Opening {clips[-1].name}")
    try:
        subprocess.Popen(["xdg-open", str(clips[-1])], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    except OSError:
        toast.show(f"Couldn't open it: it's in {CLIPS}", 4)


def draw_hud(img, session: Session, body, up, now: float, fps: float, hud: bool) -> None:
    h = img.shape[0]
    if session.recorder and session.recorder.recording:
        cv2.circle(img, (22, 58), 8, (60, 60, 235), -1, cv2.LINE_AA)
        text(img, "REC", (38, 64), 0.6)
    history = session.history
    if session.timer.holding:
        s = session.timer.seconds(now)
        beat = 0 < session._best_before < s
        big_time(img, clock(s), "new record!" if beat else "", ACCENT)
    elif session.result and now < session.result_until:
        seconds, record = session.result
        big_time(img, clock(seconds), "NEW RECORD!" if record else "nice hold", ACCENT if record else WHITE)
    elif not up:
        ok, msg = framing(body, h)
        scale = max(0.7, h / 800)
        text(img, msg, ((img.shape[1] - text_width(msg, scale)) // 2, int(h * 0.2)), scale, ACCENT if ok else NOT_READY)
    if hud:
        today = history.on(datetime.now().date())
        best = clock(history.best()) if history.entries else "-"
        text(img, f"best {best}   today {len(today)} hold{'s' * (len(today) != 1)}", (10, h - 36), 0.6, ACCENT)
        text(img, f"{fps:4.1f} fps   h history   p play last video   Tab settings   q quit", (10, h - 12), 0.5, GREY)


def draw_panel(panel: Panel, img, feed: CameraFeed, prefs: Prefs, toast: Toast, state: dict) -> str | None:
    result = None
    panel.begin(img, "Settings", "Tab / Esc to close")
    feed.panel_section(panel, toast)
    panel.section("Handstand")
    step = panel.choice("Count out loud", prefs["count"])
    if step:
        prefs.set("count", step_through(COUNTS, prefs["count"], step))
    if panel.toggle("Say my time", prefs["speak"]):
        prefs.set("speak", not prefs["speak"])
    step = panel.choice("Keep video", prefs["video"])
    if step:
        prefs.set("video", step_through(VIDEOS, prefs["video"], step))
    step = panel.choice("Sound", prefs["sound"])
    if step:
        prefs.set("sound", step_through(SOUND_LEVELS, prefs["sound"], step))
    panel.section("Show")
    for key, label in (("body", "Body lines"), ("hud", "Best + help text")):
        if panel.toggle(label, prefs[key]):
            prefs.set(key, not prefs[key])
    if panel.toggle("Fullscreen", state["fullscreen"]):
        state["fullscreen"] = not state["fullscreen"]
        set_fullscreen(state["fullscreen"])
    panel.section("Actions")
    pressed = panel.buttons(["History", "Play last video"])
    result = {"History": "history", "Play last video": "play"}.get(pressed, result)
    pressed = panel.buttons(["Remove latest hold"])
    result = {"Remove latest hold": "remove"}.get(pressed, result)
    pressed = panel.buttons(["Save picture", "Reset settings"])
    if pressed == "Save picture":
        result = "save"
    elif pressed == "Reset settings":
        prefs.reset()
        feed.reset()
        toast.show("Settings back to defaults (your history is kept)")
    pressed = panel.buttons(["Switch camera", "Quit"] if feed.cam and not feed.is_file else ["Quit"])
    result = {"Switch camera": "switch", "Quit": "quit"}.get(pressed, result)
    panel.end()
    return result


def keep_awake():
    """Nobody touches the laptop while you practise: ask GNOME not to blank the screen or sleep."""
    if shutil.which("gnome-session-inhibit") is None:
        return None
    try:
        return subprocess.Popen(["gnome-session-inhibit", "--inhibit", "idle", "--inhibit", "suspend",
                                 "--reason", "Handstand timer", "--inhibit-only"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def run(source: str, cam, args, synth, history: History) -> str:
    try:
        feed = CameraFeed(source, cam, args, headless=args.headless)
    except RuntimeError as e:
        print(e)
        if cam and cam.kind == "phone":
            print("The phone camera only works while ./phone_cam.sh is running.")
        return "switch" if args.source is None else "quit"
    print("source:", feed.describe())
    prefs, panel, toast = Prefs(), Panel(), Toast()
    clock_start = None
    if feed.is_file:  # the file was last written when filming ended
        length = feed.cap.get(cv2.CAP_PROP_FRAME_COUNT) / feed.file_fps
        clock_start = datetime.fromtimestamp(Path(source).stat().st_mtime) - timedelta(seconds=length)
    recorder = None
    if not feed.is_file and not args.headless:  # a video file is already a video
        if shutil.which("ffmpeg"):
            recorder = ClipRecorder()
        else:
            print("no videos of your holds: ffmpeg isn't installed (sudo apt install ffmpeg)")
    session = Session(history, Coach(synth), prefs, save=args.save or not feed.is_file, clock_start=clock_start,
                      recorder=recorder)
    tracker = PoseTracker(live=not feed.is_file)
    state = {"fullscreen": False}
    show_history = False
    writer, sized_for, result, t = None, None, "quit", 0.0
    fps, last, started = 0.0, time.perf_counter(), time.monotonic()
    awake = keep_awake() if not feed.is_file and not args.headless else None
    if not args.headless:
        ensure_window()
        cv2.setMouseCallback(WINDOW, panel.on_mouse)

    try:
        while args.seconds is None or time.monotonic() - started < args.seconds:
            status, frame, new_t = feed.read()
            if status != "frame":
                result = status if status in ("quit", "switch") else "quit"
                break
            t = new_t
            if synth is not None:
                synth.volume = SOUND_LEVELS.get(prefs["sound"], 1.0)
                synth.enabled = synth.volume > 0
            body = tracker.detect(frame, t * 1000)
            up = is_handstand(body)
            if tracker.result_ts is not None:
                session.update(up, tracker.result_ts / 1000, t)
            if session.timer.holding:
                show_history = False

            if recorder:
                shown = session.timer.seconds(t) or (session.result[0] if recorder.ending and session.result else 0)
                recorder.add(clip_frame(frame, feed.mirror, shown), t)
                for path, error in recorder.finished():
                    toast.show(f"Video saved: {path.name}" if path else f"Video failed: {error}", 3)

            out = frame
            if body is not None and prefs["body"]:
                draw_body(out, body, ACCENT if up else GREY)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            draw_hud(out, session, body, up, t, fps, prefs["hud"] and not args.headless)
            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), feed.file_fps or 30.0,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if args.headless:
                continue

            picture = out.copy()
            action = None
            if show_history:
                out = screen(history, datetime.now().date())
            elif panel.open:
                action = draw_panel(panel, out, feed, prefs, toast, state)
            elif panel.corner_button(out):
                panel.open = True
            panel.take_click()
            toast.draw(out[14:, 380:] if show_history else out)  # next to the history title, not over it

            size = (out.shape[1], out.shape[0])
            if sized_for != size and not state["fullscreen"]:
                fit_window(out)
                sized_for = size
            cv2.imshow(WINDOW, out)
            k = cv2.waitKey(1) & 0xFF

            if action == "save" or k == ord("s"):
                name = snapshot_name("handstand")
                cv2.imwrite(name, out if show_history else picture)
                toast.show(f"Saved {name}")
            if action == "remove" or k == ord("x"):
                e = history.remove_last()
                toast.show(f"Removed {clock(e.seconds)} from {e.when:%H:%M} (z puts it back)" if e else "No holds to remove", 3)
            elif k == ord("z"):
                e = history.restore()
                toast.show(f"Put back {clock(e.seconds)}" if e else "Nothing to put back")
            if action == "history" or k == ord("h"):
                show_history = not show_history
                panel.open = False
            if action in ("quit", "switch"):
                result = action
                break
            if k == ord("q") or window_closed():
                break
            elif k == 27:
                if show_history:
                    show_history = False
                elif state["fullscreen"]:
                    state["fullscreen"] = False
                    set_fullscreen(False)
                    sized_for = None
                elif panel.open:
                    panel.open = False
                else:
                    break
            elif action == "play" or k == ord("p"):
                play_last_clip(toast)
            elif k in (9, ord("o")):
                panel.open, show_history = not panel.open, False
            elif feed.handle_key(k, toast):
                pass
            elif k == ord("v") and args.source is None:
                result = "switch"
                break
            elif k == ord("d"):
                prefs.set("body", not prefs["body"])
            elif k == ord("f"):
                state["fullscreen"] = not state["fullscreen"]
                set_fullscreen(state["fullscreen"])
                sized_for = None
    finally:
        session.stop(t)  # quitting in the middle of a hold still saves it
        for path, error in recorder.close() if recorder else []:
            print(f"Video saved: {path.name}" if path else f"Video failed: {error}")
        feed.release()
        tracker.close()
        if awake is not None:
            awake.terminate()
            awake.wait()
        if writer:
            writer.release()
        if state["fullscreen"]:
            set_fullscreen(False)
    if session.holds:
        print(f"this session: {len(session.holds)} hold{'s' * (len(session.holds) != 1)}, best {clock(max(session.holds))}"
              + ("" if session.save else "   (not saved: add --save to keep them in your history)"))
    elif feed.is_file:
        print("no handstands found in this video")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Handstand timer: times your holds and keeps a history.")
    ap.add_argument("source", nargs="?", help="camera number, stream URL or video file (default: choose in a window)")
    ap.add_argument("--history", action="store_true", help="print your saved holds and quit")
    ap.add_argument("--save", action="store_true", help="with a video file: add its holds to your history")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], help="force a rotation for this run")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the picture")
    ap.add_argument("--clean", action="store_true", help="force the haze clean-up on")
    ap.add_argument("--no-sound", action="store_true", help="no sound at all")
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe / OpenCV start-up logs")
    ap.add_argument("--out", help="also write the result to this video file")
    ap.add_argument("--headless", action="store_true", help="no window (for processing a file)")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds (for test runs)")
    args = ap.parse_args()
    history = History()
    if args.history:
        history.print_table()
        return
    if not args.verbose:
        quiet_native_logs()
    synth = None
    if not args.no_sound and not args.headless:
        synth = Synth()
        if synth.error:
            print("no sound:", synth.error)
            synth = None
    try:
        if args.source is not None:
            cam = camera_by_index(int(args.source)) if args.source.isdigit() else None
            run(args.source, cam, args, synth, history)
            return
        while True:
            cam = choose_camera()
            if cam is None or run(str(cam.index), cam, args, synth, history) != "switch":
                return
    finally:
        if synth is not None:
            synth.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
