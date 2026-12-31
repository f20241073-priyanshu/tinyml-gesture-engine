"""
capture_gestures.py - records labelled gesture data from the ESP32.

The ESP32 sends lines like:
    D,1234,ax,ay,az,gx,gy,gz,button
This script saves every D line to a CSV file for ONE gesture class,
and counts repetitions (each button press = one repetition).

Usage:
    python capture_gestures.py --label punch
    python capture_gestures.py --label idle --reps 50

Stop early any time with Ctrl+C (the file is still saved).
"""

import argparse
import csv
import os
import time
from datetime import datetime

import serial

PORT = "/dev/cu.usbserial-0001"
BAUD = 921600
MIN_REP_S = 0.2     # presses shorter than this are ignored (accidental taps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True,
                        help="idle, swipe_right, swipe_left, punch, circle, shake, other")
    parser.add_argument("--reps", type=int, default=50,
                        help="stop after this many repetitions (default 50)")
    parser.add_argument("--port", default=PORT)
    args = parser.parse_args()

    # data/<label>/<label>_<date-time>.csv
    folder = os.path.join("data", args.label)
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"{args.label}_{stamp}.csv")

    # Open the port WITHOUT toggling DTR/RTS, so the ESP32 does not reset
    # (a reset would restart its Wi-Fi and disconnect the phone).
    ser = serial.Serial()
    ser.port = args.port
    ser.baudrate = BAUD
    ser.timeout = 1
    ser.dtr = False
    ser.rts = False
    ser.open()
    time.sleep(0.2)
    ser.reset_input_buffer()

    print(f"Recording '{args.label}' -> {path}")
    print(f"Hold the button for each repetition. Target: {args.reps} reps. Ctrl+C to stop.")
    print("Waiting for phone data... (if the ESP32 just restarted, reconnect the phone "
          "to GestureEngine and start streaming)\n")

    reps = 0
    prev_btn = 0
    press_start = None
    rows = 0

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "ax", "ay", "az", "gx", "gy", "gz", "btn"])

        try:
            errors_in_a_row = 0
            while reps < args.reps:
                try:
                    raw = ser.readline()
                    errors_in_a_row = 0
                except serial.SerialException:
                    errors_in_a_row += 1
                    if errors_in_a_row >= 10:
                        print("\nPort keeps failing. Is another program (VS Code serial "
                              "monitor) using it, or did the USB cable disconnect?")
                        break
                    time.sleep(0.2)
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("D,"):
                    if line.startswith("#"):
                        print(line)            # ESP32 status lines
                    continue

                parts = line.split(",")
                if len(parts) != 9:
                    continue                   # incomplete line, skip it

                writer.writerow(parts[1:])     # drop the leading 'D'
                rows += 1
                if rows == 1:
                    print(">>> Phone data is arriving - start your reps now.\n")
                btn = int(parts[8])

                # Button went down: a repetition starts
                if btn == 1 and prev_btn == 0:
                    press_start = time.time()

                # Button went up: a repetition ends
                if btn == 0 and prev_btn == 1 and press_start is not None:
                    length = time.time() - press_start
                    if length >= MIN_REP_S:
                        reps += 1
                        warn = "  (long - try to keep it under 2 s)" if length > 2.0 else ""
                        print(f"  rep {reps:2d}/{args.reps}  {length:.2f} s{warn}")
                    press_start = None

                prev_btn = btn

        except KeyboardInterrupt:
            print("\nStopped early.")

    ser.close()
    print(f"\nSaved {rows} samples ({rows / 100:.1f} s) with {reps} reps to {path}")


if __name__ == "__main__":
    main()