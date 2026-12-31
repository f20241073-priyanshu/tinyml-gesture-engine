"""
prepare_dataset.py - turns the recorded CSV files into model-ready windows.

For every repetition (button held) it cuts a 128-sample window (1.28 s)
centred on the rep, plus a few shifted copies (data augmentation).

Output: dataset.npz containing
    X        (N, 128, 6)  float32   ax, ay, az, gx, gy, gz
    y        (N,)         int       class index
    session  (N,)         int       0, 1, 2 = which recording session
    rep_id   (N,)         int       which repetition the window came from
    labels   list of class names (index -> name)

Usage:
    python prepare_dataset.py
"""

import glob
import os

import numpy as np
import pandas as pd

DATA_DIR = "data"
WINDOW = 128                         # samples per window (1.28 s at 100 Hz)
SHIFTS = [-16, -8, 0, 8, 16]         # shifted copies of each rep (in samples)
MIN_REP = 30                         # ignore presses shorter than 0.3 s
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

# Fixed class order (the model's output index = position in this list)
LABELS = ["idle", "swipe_right", "swipe_left", "punch", "circle", "shake", "other"]


def find_reps(btn):
    """Return (start, end) sample indices of every block where btn == 1."""
    reps, start = [], None
    for i, b in enumerate(btn):
        if b == 1 and start is None:
            start = i
        elif b == 0 and start is not None:
            reps.append((start, i))
            start = None
    return reps


def main():
    X, y, session, rep_id = [], [], [], []
    next_rep = 0
    skipped_short = skipped_edge = 0

    print(f"{'gesture':<12} {'session':>7} {'reps':>5} {'windows':>8}")
    print("-" * 36)

    for class_idx, label in enumerate(LABELS):
        files = sorted(glob.glob(os.path.join(DATA_DIR, label, "*.csv")))
        if not files:
            print(f"WARNING: no files for '{label}'")
            continue

        # files are named label_YYYYMMDD_HHMMSS.csv, so sorting = time order
        for sess, path in enumerate(files):
            df = pd.read_csv(path)
            data = df[CHANNELS].to_numpy(dtype=np.float32)
            reps = find_reps(df["btn"].to_numpy())

            n_reps = n_win = 0
            for s, e in reps:
                if e - s < MIN_REP:
                    skipped_short += 1
                    continue
                centre = (s + e) // 2
                made_any = False
                for shift in SHIFTS:
                    a = centre + shift - WINDOW // 2
                    b = a + WINDOW
                    if a < 0 or b > len(data):
                        continue              # window would run off the file
                    X.append(data[a:b])
                    y.append(class_idx)
                    session.append(sess)
                    rep_id.append(next_rep)
                    n_win += 1
                    made_any = True
                if made_any:
                    n_reps += 1
                    next_rep += 1
                else:
                    skipped_edge += 1

            print(f"{label:<12} {sess:>7} {n_reps:>5} {n_win:>8}")

    X = np.stack(X)
    y = np.array(y)
    session = np.array(session)
    rep_id = np.array(rep_id)

    np.savez("dataset.npz", X=X, y=y, session=session, rep_id=rep_id,
             labels=np.array(LABELS))

    print("-" * 36)
    print(f"Skipped {skipped_short} too-short presses, {skipped_edge} reps at file edges")
    print(f"Saved dataset.npz:  X {X.shape}  (windows, samples, channels)")
    for sess in np.unique(session):
        print(f"  session {sess}: {np.sum(session == sess)} windows")


if __name__ == "__main__":
    main()
