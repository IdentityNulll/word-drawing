#!/usr/bin/env bash
# Stream the phone's camera into the virtual camera /dev/video10, over USB or Wi-Fi.
# Leave this running in its own terminal; Ctrl+C stops it.
#
#   ./phone_cam.sh              uses the USB cable if plugged in, otherwise Wi-Fi
#   ./phone_cam.sh back         switch to the back lens (better picture); "front" switches back
#                               The lens is saved in .phone_lens; the draw app's settings panel can
#                               change it too, and this script then switches over live.
#   ./phone_cam.sh wifi-setup   one-time Wi-Fi setup: run with the USB cable plugged in, then unplug
#
# Wi-Fi needs: phone and laptop on the same Wi-Fi, and wifi-setup redone after the phone restarts
# (Android turns Wi-Fi debugging off on reboot).
#
# One-time setup:  sudo apt install scrcpy
# /dev/video10 loads at boot (see README); by hand: sudo modprobe v4l2loopback video_nr=10 card_label="Phone Cam" exclusive_caps=1
set -uo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
IP_FILE="$DIR/.phone_ip"     # the phone's Wi-Fi address, saved by wifi-setup
LENS_FILE="$DIR/.phone_lens" # "front" or "back"
PORT=5555

usb_serial() {  # serial of a phone plugged in by cable (Wi-Fi devices are listed as IP:PORT)
  adb devices | awk 'NR > 1 && $2 == "device" && $1 !~ /:/ {print $1; exit}'
}

if [ "${1:-}" = "wifi-setup" ]; then
  serial="$(usb_serial)"
  if [ -z "$serial" ]; then
    echo "Plug the phone in with USB (USB debugging allowed), then run this again."
    exit 1
  fi
  ip="$(adb -s "$serial" shell ip -4 -o addr show wlan0 | awk '{print $4}' | cut -d/ -f1)"
  if [ -z "$ip" ]; then
    echo "The phone isn't on Wi-Fi. Connect it to the same Wi-Fi as the laptop first."
    exit 1
  fi
  adb -s "$serial" tcpip "$PORT" >/dev/null
  sleep 3
  adb connect "$ip:$PORT"
  echo "$ip" > "$IP_FILE"
  echo "Saved phone address $ip. If the phone asks to allow debugging, tap Allow."
  echo "You can unplug the cable now and run ./phone_cam.sh"
  exit 0
fi

case "${1:-}" in
  front|back) echo "$1" > "$LENS_FILE" ;;
  "") ;;
  *) echo "usage: ./phone_cam.sh [front|back|wifi-setup]"; exit 1 ;;
esac

lens() {
  local l
  l="$(cat "$LENS_FILE" 2>/dev/null)"
  [ "$l" = back ] && echo back || echo front
}

if [ ! -e /dev/video10 ]; then
  echo "No /dev/video10. Run first:"
  echo '  sudo modprobe v4l2loopback video_nr=10 card_label="Phone Cam" exclusive_caps=1'
  exit 1
fi

pick_device() {  # prints "SERIAL MODE", preferring the cable (faster, steadier) over Wi-Fi
  local serial ip
  serial="$(usb_serial)"
  if [ -n "$serial" ]; then
    echo "$serial usb"
    return
  fi
  if [ -f "$IP_FILE" ]; then
    ip="$(cat "$IP_FILE")"
    if [ "$(adb -s "$ip:$PORT" get-state 2>/dev/null)" != device ]; then
      timeout 5 adb connect "$ip:$PORT" >/dev/null 2>&1
    fi
    if [ "$(adb -s "$ip:$PORT" get-state 2>/dev/null)" = device ]; then
      echo "$ip:$PORT wifi"
    fi
  fi
}

# Android cuts camera access when the phone's screen turns off, so keep it on:
# phone Settings > Developer options > "Stay awake" (only while charging!) or a long screen timeout.
# If the stream drops (screen locked, cable wiggled, Wi-Fi blip), restart it automatically.
pid=""
trap 'echo; echo "stopped"; [ -n "$pid" ] && kill "$pid" 2>/dev/null; exit 0' INT TERM
while true; do
  read -r serial mode <<< "$(pick_device)"
  if [ -n "${serial:-}" ]; then
    facing="$(lens)"
    echo ">> streaming the $facing lens over $mode ($serial)"
    extra=()
    # Over Wi-Fi a lower bitrate keeps the picture flowing when the network hiccups.
    [ "$mode" = wifi ] && extra=(--video-bit-rate=4M)
    # --no-window matters: with only --no-playback scrcpy quits straight away.
    scrcpy --serial="$serial" --video-source=camera --camera-facing="$facing" --camera-ar=16:9 \
      --max-size=1280 --camera-fps=30 --no-audio --no-window --v4l2-sink=/dev/video10 "${extra[@]}" &
    pid=$!
    switched=""
    while kill -0 "$pid" 2>/dev/null; do  # watch for a lens change while it streams
      sleep 1
      if [ "$(lens)" != "$facing" ]; then
        echo ">> switching to the $(lens) lens..."
        kill "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        switched=1
      fi
    done
    pid=""
    [ -n "$switched" ] && continue
    echo ">> phone stream stopped (screen off? cable? Wi-Fi?), restarting in 2 s..."
  elif [ -f "$IP_FILE" ]; then
    echo ">> can't reach the phone at $(cat "$IP_FILE") over Wi-Fi. Same Wi-Fi? Phone restarted?"
    echo "   (plug in USB, or run ./phone_cam.sh wifi-setup with the cable plugged in)"
  else
    echo ">> waiting for the phone: plug in USB (or run ./phone_cam.sh wifi-setup once for Wi-Fi)"
  fi
  sleep 2
done
