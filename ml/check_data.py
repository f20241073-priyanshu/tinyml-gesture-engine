"""
check_data.py - quick health check of the recorded gesture data.

1. Prints a table: for each gesture, how many files, reps and seconds of data.
2. Saves gestures_overview.png: one example repetition of every gesture,
   accelerometer on the left, gyroscope on the right.

Usage:
    python check_data.py
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")            # save to file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = "data"
FS = 100                         # samples per second
MARGIN = 50                      # samples shown before/after a rep in the plot (0.5 s)


def find_reps(btn):
    """Return a list of (start, end) sample indices where btn == 1."""
    reps = []
    start = None
    for i, b in enumerate(btn):
        if b == 1 and start is None:
            start = i
        elif b == 0 and start is not None:
            reps.append((start, i))
            start = None
    return reps


def main():
    labels = sorted(d for d in os.listdir(DATA_DIR)
                    if os.path.isdir(os.path.join(DATA_DIR, d)))
    if not labels:
        print("No data folders found in", DATA_DIR)
        return

    print(f"{'gesture':<12} {'files':>5} {'reps':>5} {'seconds':>8} "
          f"{'rep length (s): min / mean / max':>34}")
    print("-" * 70)

    examples = {}                # label -> (dataframe, start, end) for plotting

    for label in labels:
        files = sorted(glob.glob(os.path.join(DATA_DIR, label, "*.csv")))
        total_rows = 0
        lengths = []
        for path in files:
            df = pd.read_csv(path)
            total_rows += len(df)
            reps = find_reps(df["btn"].to_numpy())
            lengths += [(e - s) / FS for s, e in reps]
            if label not in examples and reps:
                s, e = reps[len(reps) // 2]          # a rep from the middle
                examples[label] = (df, s, e)

        if lengths:
            stats = f"{min(lengths):.2f} / {np.mean(lengths):.2f} / {max(lengths):.2f}"
        else:
            stats = "-"
        print(f"{label:<12} {len(files):>5} {len(lengths):>5} "
              f"{total_rows / FS:>8.1f} {stats:>34}")

    # ---------- plot one example rep of every gesture ----------
    n = len(examples)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.2 * n), squeeze=False)
    for row, label in enumerate(examples):
        df, s, e = examples[label]
        a = max(0, s - MARGIN)
        b = min(len(df), e + MARGIN)
        t = (np.arange(a, b) - s) / FS            # time in s, 0 = button pressed
        seg = df.iloc[a:b]

        ax = axes[row][0]
        for col in ["ax", "ay", "az"]:
            ax.plot(t, seg[col], label=col)
        ax.axvspan(0, (e - s) / FS, color="orange", alpha=0.15)
        ax.set_ylabel(f"{label}\nm/s²")
        ax.legend(loc="upper right", fontsize=7)

        ax = axes[row][1]
        for col in ["gx", "gy", "gz"]:
            ax.plot(t, seg[col], label=col)
        ax.axvspan(0, (e - s) / FS, color="orange", alpha=0.15)
        ax.set_ylabel("rad/s")
        ax.legend(loc="upper right", fontsize=7)

    axes[0][0].set_title("Accelerometer")
    axes[0][1].set_title("Gyroscope")
    axes[-1][0].set_xlabel("time (s), 0 = button pressed")
    axes[-1][1].set_xlabel("time (s), 0 = button pressed")
    fig.tight_layout()
    fig.savefig("gestures_overview.png", dpi=110)
    print("\nSaved gestures_overview.png  (orange band = button held)")


if __name__ == "__main__":
    main()
