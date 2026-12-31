"""
gesture_bridge.py - turns ESP32 gestures into key presses on your Mac.

The ESP32 prints lines like:   >>> GESTURE: swipe_right (97%)
This script reads them over USB and presses the matching key, so any app
in front (browser game, slides, music) reacts as if you pressed it.

Usage:
    python gesture_bridge.py --mode game      # Gesture Run browser game
    python gesture_bridge.py --mode slides    # PowerPoint / Keynote / Google Slides
    python gesture_bridge.py --mode media     # Spotify, YouTube, Apple Music

First run on macOS: allow Terminal (or VS Code) under
System Settings > Privacy & Security > Accessibility, then run again.
"""

import argparse
import time

import serial
from pynput.keyboard import Controller, Key

PORT = "/dev/cu.usbserial-0001"
BAUD = 921600

MODES = {
    "game": {
        "swipe_right": Key.right,     # move right
        "swipe_left":  Key.left,      # move left
        "punch":       Key.space,     # smash a wall
        "circle":      "c",           # shield
        "shake":       "x",           # bomb
    },
    "slides": {
        "swipe_right": Key.right,     # next slide
        "swipe_left":  Key.left,      # previous slide
        "punch":       "b",           # black screen on / off
        "circle":      Key.home,      # back to first slide
        "shake":       Key.esc,       # leave the slideshow
    },
    "media": {
        "swipe_right": Key.media_next,
        "swipe_left":  Key.media_previous,
        "punch":       Key.media_play_pause,
        "circle":      Key.media_volume_up,
        "shake":       Key.media_volume_mute,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES.keys(), default="game")
    ap.add_argument("--port", default=PORT)
    args = ap.parse_args()
    keymap = MODES[args.mode]
    kb = Controller()

    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = args.port, BAUD, 1
    ser.dtr = ser.rts = False          # try not to reset the ESP32 when opening
    ser.open()

    print(f"Gesture bridge running in '{args.mode}' mode. Ctrl+C to stop.")
    print("If the ESP32 restarted, reconnect the phone to GestureEngine and start HyperIMU.")
    for g, k in keymap.items():
        print(f"  {g:<12} -> {k}")
    print()

    try:
        while True:
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
            except serial.SerialException:
                time.sleep(0.2)
                continue
            if not line.startswith(">>> GESTURE:"):
                continue
            # ">>> GESTURE: swipe_right (97%)" -> "swipe_right"
            name = line.split(":", 1)[1].split("(")[0].strip()
            key = keymap.get(name)
            if key is None:
                continue
            kb.press(key)
            kb.release(key)
            print(f"{time.strftime('%H:%M:%S')}  {name:<12} -> pressed {key}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
