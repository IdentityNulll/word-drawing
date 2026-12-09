# camera-control

Hand-gesture camera effects with OpenCV + MediaPipe: pinch your thumb and index finger to draw
glowing neon lines in the air.

## Setup

Linux, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
mkdir -p models
curl -4 -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
uv run draw.py
```

## Camera: phone over USB or Wi-Fi

The laptop webcam's lens is smudged on the inside, so the phone (vivo V2434) is the camera.
vivo has Android's built-in USB webcam mode switched off, so it goes through scrcpy instead.

One-time: `sudo apt install scrcpy`, and on the phone turn on USB debugging and
Developer options > **Stay awake** (Android cuts the camera when the screen turns off;
Stay awake only works while the phone is charging).

The virtual camera `/dev/video10` the phone feeds into. Either after every reboot:

```bash
sudo modprobe v4l2loopback video_nr=10 card_label="Phone Cam" exclusive_caps=1
```

or once, so it's there automatically after every reboot:

```bash
echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
echo 'options v4l2loopback video_nr=10 card_label="Phone Cam" exclusive_caps=1' | sudo tee /etc/modprobe.d/v4l2loopback.conf
```

Then keep this running in its own terminal (restarts itself if the stream drops):

```bash
./phone_cam.sh        # front camera; USB cable if plugged in, otherwise Wi-Fi
./phone_cam.sh back   # switch to the back lens (better picture); or use the app's settings
```

**Wi-Fi:** phone and laptop on the same Wi-Fi. With the cable plugged in, run once
`./phone_cam.sh wifi-setup`, then unplug. It saves the phone's address in `.phone_ip`.
Redo it after the phone restarts (Android switches Wi-Fi debugging off on reboot) or if the phone
gets a new address. Office Wi-Fi that blocks devices from seeing each other: use the phone's hotspot.

The phone is now camera `10` (the picker shows it as "Phone").

## Effects

```bash
uv run draw.py                 # pinch to draw neon lines; a window asks which camera to use
uv run cam_check.py            # just look at a camera: raw vs cleaned, fps
uv run draw.py 0               # skip the picker, use /dev/video0 directly
uv run draw.py --verbose       # show MediaPipe / OpenCV start-up logs (hidden by default)
```

**Camera picker:** live previews of every camera found: laptop, phone (while `./phone_cam.sh` runs)
and any external USB webcam you plug in. Press its number, click it, or Enter for the highlighted one
(the one you used last). `R` rescans after plugging something in.

**Settings panel:** press `Tab` (or click "Settings" top-right) while drawing. Everything is saved
in `settings.json`:
- *Camera* (saved per camera; each phone lens separately): phone lens front/back, rotation, mirror,
  haze clean-up (on by default only for the laptop camera)
- *Drawing* (shared by all cameras): colour, thickness, glow, pinch sensitivity, smoothing
- *Show*: hand skeleton, pinch numbers, help text + fps, fullscreen
- *Actions*: undo, clear drawing, save picture, **reset camera settings**, **reset drawing look**,
  switch camera, quit

Changing the phone lens writes `.phone_lens`; `./phone_cam.sh` notices and switches over live
(the picture pauses for a few seconds).

`draw.py` keys: `Tab` settings, `z` undo, `c` clear, `s` save picture, `q` quit,
`r` / `e` rotate right / left, `m` mirror, `k` clean-up, `l` phone lens, `v` switch camera,
`n` next colour, `[` `]` thinner / thicker, `g` glow, `h` hand skeleton, `d` pinch numbers,
`f` fullscreen, `Esc` leave fullscreen / close panel / quit.

## Files

| File | What it does |
|---|---|
| `camera.py` | opens a camera (forces fast MJPEG on the laptop webcam) + `Cleaner` haze fix |
| `hands.py` | MediaPipe hand tracking, pinch detection, One Euro jitter filter |
| `neon.py` | glowing tube rendering, cursors |
| `draw.py` | the pinch-to-draw app |
| `ui.py` | the clickable settings panel |
| `picker.py` | finds cameras (laptop / phone / external) and the picker window |
| `settings.py` | saved choices: last camera, per-camera rotation + clean-up |
| `phone_cam.sh` | phone camera -> `/dev/video10` |
| `models/hand_landmarker.task` | MediaPipe hand model |
