"""
train_model.py - trains the 1D-CNN gesture classifier.

Input : dataset.npz   (made by prepare_dataset.py)
Output: gesture_model.keras   trained model (float32)
        norm.json             per-channel mean / std (the ESP32 needs these too)
        training_curves.png   accuracy & loss per epoch
        confusion_matrix.png  which gestures get confused on the test session

Split:
    test       = session 2 (never seen during training)
    validation = 15% of the repetitions from sessions 0 and 1
    train      = the rest of sessions 0 and 1

Usage:
    python train_model.py                      # original model
    python train_model.py --center             # remove gravity (per-window accel mean)
    python train_model.py --center --wide      # + wider model (16/32 filters, dense 32)
"""

import argparse

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--center", action="store_true",
                help="subtract each window's own mean from ax, ay, az (removes gravity / tilt)")
ap.add_argument("--wide", action="store_true",
                help="use 16 and 32 conv filters and a 32-unit dense layer")
ap.add_argument("--test-session", type=int, default=2)
args = ap.parse_args()

SEED = 42
TEST_SESSION = args.test_session
VAL_FRACTION = 0.15
EPOCHS = 80
BATCH = 32

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------- 1. Load ----------------
d = np.load("dataset.npz")
X, y, session, rep_id = d["X"], d["y"], d["session"], d["rep_id"]
labels = [str(s) for s in d["labels"]]
n_classes = len(labels)
print(f"Loaded {X.shape[0]} windows, shape {X.shape[1:]}, {n_classes} classes")

# ---------------- 1b. Optional: remove gravity from each window ----------------
# The phone's tilt puts gravity (9.8 m/s^2) on different axes in different
# sessions. Subtracting each window's own mean from ax, ay, az removes that
# constant offset and keeps only the motion.
if args.center:
    X = X.copy()
    X[:, :, :3] -= X[:, :, :3].mean(axis=1, keepdims=True)
    print("Gravity removed: each window's ax, ay, az mean subtracted")

# ---------------- 2. Split by session / by repetition ----------------
test_mask = session == TEST_SESSION
trainval_reps = np.unique(rep_id[~test_mask])
rng = np.random.default_rng(SEED)
val_reps = rng.choice(trainval_reps, size=int(len(trainval_reps) * VAL_FRACTION),
                      replace=False)
val_mask = np.isin(rep_id, val_reps) & ~test_mask
train_mask = ~test_mask & ~val_mask

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]
print(f"train {len(X_train)}  |  val {len(X_val)}  |  test {len(X_test)} windows")

# ---------------- 3. Standardise (statistics from TRAIN only) ----------------
mean = X_train.reshape(-1, 6).mean(axis=0)
std = X_train.reshape(-1, 6).std(axis=0) + 1e-6
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

with open("norm.json", "w") as f:
    json.dump({"mean": mean.tolist(), "std": std.tolist(),
               "channels": ["ax", "ay", "az", "gx", "gy", "gz"],
               "labels": labels, "center_accel": bool(args.center),
               "wide": bool(args.wide)}, f, indent=2)
print("Saved norm.json")

# ---------------- 4. Model ----------------
F1, F2, D = (16, 32, 32) if args.wide else (8, 16, 16)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 6)),
    tf.keras.layers.Conv1D(F1, 3, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(F2, 3, padding="same", activation="relu"),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dropout(0.2 if args.wide else 0.0),
    tf.keras.layers.Dense(D, activation="relu"),
    tf.keras.layers.Dense(n_classes, activation="softmax"),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# ---------------- 5. Train ----------------
stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                        restore_best_weights=True)
hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                 epochs=EPOCHS, batch_size=BATCH, callbacks=[stop], verbose=2)
model.save("gesture_model.keras")
print("Saved gesture_model.keras")

# ---------------- 6. Evaluate on the unseen session ----------------
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nSettings: center={args.center}  wide={args.wide}  params={model.count_params()}")
print(f"Validation accuracy (sessions seen in training): {val_acc * 100:.1f}%")
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

print(f"\n===== TEST (session {TEST_SESSION}, never seen) accuracy: {test_acc * 100:.1f}% =====\n")
print(classification_report(y_test, y_pred, labels=range(n_classes), target_names=labels,
                            digits=3, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=range(n_classes))
print("Confusion matrix (rows = true gesture, columns = predicted):")
short = {"swipe_right": "sw_R", "swipe_left": "sw_L"}
print(" " * 12 + "".join(f"{short.get(l, l):>8}" for l in labels))
for i, l in enumerate(labels):
    print(f"{l:<12}" + "".join(f"{v:>8}" for v in cm[i]))

# ---------------- 7. Plots ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist.history["accuracy"], label="train")
ax[0].plot(hist.history["val_accuracy"], label="validation")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(hist.history["loss"], label="train")
ax[1].plot(hist.history["val_loss"], label="validation")
ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
fig.tight_layout(); fig.savefig("training_curves.png", dpi=110)

fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(n_classes)); ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticks(range(n_classes)); ax.set_yticklabels(labels)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
for i in range(n_classes):
    for j in range(n_classes):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title(f"Test session confusion matrix ({test_acc * 100:.1f}% accuracy)")
fig.tight_layout(); fig.savefig("confusion_matrix.png", dpi=110)
print("\nSaved training_curves.png and confusion_matrix.png")