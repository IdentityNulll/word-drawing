"""Live webcam check: raw picture vs cleaned picture, side by side.

Run:  uv run cam_check.py                                  pick a camera in a window
      uv run cam_check.py 2                                camera device /dev/video2 directly
      uv run cam_check.py http://192.168.1.50:8080/video   phone over Wi-Fi (IP Webcam app)

Keys:
  1 2 3 4   toggle levels / contrast / color / sharpen
  r         rotate 90 degrees (remembered per camera, shared with draw.py)
  space     switch between side-by-side and cleaned-only
  s         save a snapshot to snapshots/
  q / Esc   quit
"""

import sys
import time
from pathlib import Path

import cv2

import settings
from camera import Cleaner, describe, open_camera, quiet_native_logs
from picker import WINDOW, camera_by_index, choose_camera, ensure_window, window_closed



def label(img, text, y=30):
    cv2.putText(img, text, (13, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    if "--verbose" not in sys.argv:
        quiet_native_logs()
    args = [a for a in sys.argv[1:] if a != "--verbose"]
    if args:
        source = args[0]
        cam = camera_by_index(int(source)) if source.isdigit() else None
    else:
        cam = choose_camera()
        if cam is None:
            return
        source = str(cam.index)
    try:
        cap = open_camera(source)
    except RuntimeError as e:
        print(e)
        return
    print("camera:", describe(cap))
    clean = Cleaner()
    rotations = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
    rot = (cam.rotate() // 90) % 4 if cam else 0
    side_by_side = True
    fps, last = 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera stopped sending frames")
            break
        if rotations[rot] is not None:
            frame = cv2.rotate(frame, rotations[rot])
        frame = cv2.flip(frame, 1)  # mirror, so moving your right hand moves the right side
        cleaned = clean(frame)
        h, w = frame.shape[:2]
        pw, ph = (640, 360) if w >= h else (360, 640)  # preview size keeps the frame's shape

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now

        if side_by_side:
            raw_s = cv2.resize(frame, (pw, ph))
            cln_s = cv2.resize(cleaned, (pw, ph))
            label(raw_s, "raw")
            label(cln_s, "cleaned")
            view = cv2.hconcat([raw_s, cln_s])
        else:
            view = cleaned.copy()
        on = "  ".join(f"{i}:{name}{'' if v else '(off)'}" for i, (name, v) in enumerate(clean.toggles().items(), 1))
        label(view, f"{fps:4.1f} fps   {on}", view.shape[0] - 14)
        ensure_window()  # same single window as the picker
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("1"):
            clean.levels = not clean.levels
        elif key == ord("2"):
            clean.contrast = not clean.contrast
        elif key == ord("3"):
            clean.color = not clean.color
        elif key == ord("4"):
            clean.sharpen = not clean.sharpen
        elif key == ord("r"):
            rot = (rot + 1) % 4
            if cam:
                settings.put(cam.key, "rotate", rot * 90)
            print("rotation:", rot * 90, "degrees (saved)")
        elif key == ord(" "):
            side_by_side = not side_by_side
        elif key == ord("s"):
            Path("snapshots").mkdir(exist_ok=True)
            name = f"snapshots/{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            cv2.imwrite(name, view)
            print("saved", name)
        if window_closed():  # window closed with the X button
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
