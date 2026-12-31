# TinyML Gesture Engine

Real-time gesture recognition on an ESP32. A phone streams its motion sensors over Wi-Fi, the ESP32 resamples the stream on one core and runs an int8 1D-CNN on the other, and the recognised gesture appears on an OLED and controls a laptop: slides, music, or a browser game.

**7 gestures · 96.3% accuracy on a held-out recording session (int8, on-device model) · 3,159 parameters · 11 KB model · 6.3 KB tensor arena**

<!-- Add a GIF or link to your demo video here -->

---

## What it does

| Gesture | Slides mode | Media mode | Game mode |
|---|---|---|---|
| Swipe right | Next slide | Next track | Move right |
| Swipe left | Previous slide | Previous track | Move left |
| Punch | Black screen | Play / pause | Smash a wall |
| Circle | First slide | Volume up | Shield |
| Shake | Exit slideshow | Mute | Bomb |
| Idle / other | nothing | nothing | nothing |

`idle` and `other` (everyday movement) are trained as classes of their own, so ordinary handling of the phone does not trigger anything.

---

## System overview

```mermaid
flowchart LR
    P["Phone<br/>HyperIMU, ~96 Hz<br/>accel + gyro"] -- "UDP over ESP32 Wi-Fi AP" --> R
    subgraph ESP32
        subgraph C0["Core 0"]
            R["udpRx task<br/>parse, sequence number"]
        end
        Q[["FreeRTOS queue<br/>64 samples"]]
        subgraph C1["Core 1"]
            C["consumer task, prio 2<br/>resample to exactly 100 Hz<br/>128-sample ring buffer"]
            I["inference task, prio 1<br/>gravity removal, standardise,<br/>quantize, int8 CNN,<br/>gesture state machine"]
        end
        R --> Q --> C -- "every 16 samples" --> I
    end
    I --> O["SH1106 OLED"]
    I -- "USB serial" --> B["gesture_bridge.py<br/>key presses"]
    B --> G["Slides / media /<br/>Gesture Run game"]
```

### Hardware

| Part | Notes |
|---|---|
| ESP32 DevKit V1 (ESP32-WROOM-32, D0WD-V3) | CP2102 USB-serial |
| Android phone | HyperIMU app streaming accelerometer + gyroscope as CSV over UDP |
| 1.3" OLED, 128 × 64, SH1106, I2C `0x3C` | VCC→3V3, SDA→GPIO21, SCL→GPIO22, I2C at 100 kHz |
| Push button | GPIO4 to GND (internal pull-up), used only to label training data |

---

## Pipeline

### 1. Streaming and resampling (Phase 1)

- The ESP32 runs its own access point (`GestureEngine`, `192.168.4.1`) and listens on UDP port 4444, so no campus or home network is involved.
- A receiver task pinned to **Core 0** (where the Wi-Fi stack lives) parses each packet into a struct and pushes it into a FreeRTOS queue. A consumer task on **Core 1** takes the samples out.
- Measured link quality over 30+ s windows: **~96 samples/s, 0 dropped, 0 malformed packets**, inter-arrival jitter **1–5 ms** (standard deviation), worst gap **33 ms**. Late packets arrive followed by bursts.
- The phone sends no timestamps, so each sample gets a sequence number. Its measuring time is reconstructed as $\tau_k = k\,T$, with the phone's period estimated from all arrivals so far, $T \approx (t_k - t_0)/k$ (it settles at ≈ 10.38 ms). The stream is then **linearly interpolated onto an exact 10 ms grid**, which removes the Wi-Fi jitter entirely.

### 2. Data collection (Phase 3)

- The ESP32 sends every 100 Hz sample over USB serial (921600 baud) as a CSV line with a button flag. `capture_gestures.py` saves one file per gesture per session and counts repetitions.
- The button is held for exactly the duration of each gesture, which gives sample-accurate labels.
- **7 classes × ~50 repetitions × 3 sessions**, recorded sitting, standing and in a different posture, with deliberate variation in speed and size.

### 3. Dataset and training (Phase 4)

- Each repetition becomes a **128 × 6 window** (1.28 s) centred on the gesture, plus copies shifted by ±8 and ±16 samples (augmentation), for **1,632 windows** in total.
- **Honest split:** session 3 is the **test set** and is never seen during training. Validation is 15% of the repetitions from sessions 1–2, split by repetition so shifted copies never leak between sets.
- Per-channel standardisation $x' = (x-\mu)/\sigma$ with statistics from the training set only. The 12 numbers are exported for the firmware.

**Model** (Keras, 3,159 parameters):

```
Input (128, 6)
Conv1D 16 filters, kernel 3, ReLU      -> (128, 16)    304 params
MaxPool1D 2                            -> (64, 16)
Conv1D 32 filters, kernel 3, ReLU      -> (64, 32)   1,568 params
GlobalAveragePooling1D                 -> (32)
Dropout 0.2
Dense 32, ReLU                         -> (32)       1,056 params
Dense 7, softmax                       -> (7)          231 params
```

**Ablation** (test = unseen session 3):

| Configuration | Params | Test accuracy |
|---|---|---|
| Baseline (8/16 filters) | 943 | 66.9% |
| + per-window gravity removal | 943 | 91.6% |
| + gravity removal + wider model + dropout | 3,159 | **96.5%** |

The biggest gain came from **removing gravity**: subtracting each window's own mean from $a_x, a_y, a_z$. The phone was held at a different tilt in each session, so gravity landed on different axes and the baseline model had learned "idle = this tilt" instead of "idle = no motion". With gravity removed, `idle` went from 28/65 to 65/65 correct.

**Confusion matrix** of the final model on session 3 (rows = true, columns = predicted):

|  | idle | sw_R | sw_L | punch | circle | shake | other |
|---|---|---|---|---|---|---|---|
| **idle** | 65 | 0 | 0 | 0 | 0 | 0 | 0 |
| **swipe_right** | 0 | 70 | 0 | 0 | 0 | 0 | 0 |
| **swipe_left** | 0 | 0 | 63 | 2 | 3 | 2 | 0 |
| **punch** | 0 | 0 | 0 | 70 | 0 | 0 | 0 |
| **circle** | 0 | 0 | 0 | 0 | 72 | 0 | 0 |
| **shake** | 0 | 0 | 0 | 0 | 0 | 70 | 0 |
| **other** | 0 | 0 | 10 | 0 | 0 | 0 | 60 |

### 4. Quantization (Phase 5)

Full-integer post-training quantization with 200 representative training windows:

| | float32 | int8 |
|---|---|---|
| Weights | 12.3 KB | **3.1 KB** (4×) |
| `.tflite` file | 17.4 KB | **11.1 KB** |
| Test accuracy | 96.5% | **96.3%** (−0.2 points) |

Input quantization: $q = \operatorname{round}(x/0.0626) - 1$. Output: $p = (q + 128)/256$.
Ops the firmware registers: `CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, MAX_POOL_2D, MEAN, RESHAPE, SOFTMAX`. Keras `Conv1D` becomes `EXPAND_DIMS → CONV_2D → RESHAPE`, and global average pooling becomes `MEAN`.

### 5. On-device inference (Phase 6)

- TensorFlow Lite Micro (`TensorFlowLite_ESP32`) with a `MicroMutableOpResolver<7>` registering only those ops.
- **Verified against Python:** 7 reference windows run through both. All 7 give the same class, and 6 of 7 are bit-identical; one differs by a few int8 steps because of rounding differences in this TFLM version.
- Every **16 new samples (160 ms)** the consumer copies the ring buffer and wakes the inference task with `xTaskNotifyGive`. The consumer has the higher priority, so it keeps filling the buffer while the model runs.

| Measurement | Value |
|---|---|
| Tensor arena used | 6,276 bytes |
| Pre-processing (gravity removal, standardise, quantize) | 0.6 ms |
| Inference (reference kernels) | ~97 ms |
| Firmware RAM / flash | 68.8 KB (21%) / 882 KB (67%) |

**Gesture state machine.** One gesture appears in several overlapping windows, and the hand's return movement (for example, coming back after a swipe right) looks like the opposite gesture. A two-state machine handles both:

```mermaid
stateDiagram-v2
    [*] --> ARMED
    ARMED --> LOCKED: same gesture wins 2 windows in a row, p ≥ 0.80 / report it
    LOCKED --> ARMED: idle for 4 windows (~640 ms), or 2.5 s passed
```

### 6. Air remote and game

- `gesture_bridge.py` reads `>>> GESTURE:` lines over USB and presses keys with `pynput`, in `game`, `slides` or `media` mode.
- **Gesture Run** is a browser lane runner designed around gesture timing. Obstacles are 2.5–3.3 s apart and visible 3.6 s ahead, each needs exactly one gesture, and a "rest" ring reminds the player to keep still. A simulated player reacting 1.1 s late and resting after every action survives 3 minutes.

---

## Problems solved along the way

| Problem | Cause | Fix |
|---|---|---|
| Phone app could not send UDP | Sensor Logger streams HTTP / MQTT only | Switched to HyperIMU |
| Wi-Fi jitter (bursts and late packets) | Wi-Fi batching | Sequence numbers, period estimate, interpolation to a 10 ms grid |
| 67% cross-session accuracy | Model learned the phone's tilt | Per-window gravity removal → 92% |
| Return stroke detected as the opposite gesture | Hand must come back after a swipe | ARMED / LOCKED state machine |
| TFLM library would not build | Library predates ESP-IDF 6 and GCC 15 | Pinned `espressif32@6.9.0`, older `MicroInterpreter` API with `ErrorReporter` |
| Scrambled OLED | Module uses SH1106, not SSD1306; 400 kHz I2C corrupted frames | SH1106 driver at 100 kHz, redraw only on changes |
| ESP32 not detected | Charge-only USB cables; macOS accessory permission | Data cable, allow accessory |

---

## Repository layout

```
gesture_engine/
├── platformio.ini            # espressif32@6.9.0, TFLM, SH110X, GFX
├── src/main.cpp              # firmware: Wi-Fi, FreeRTOS tasks, resampler, TFLM, OLED
├── include/
│   ├── model_data.h          # int8 model as a C array (generated)
│   ├── gesture_config.h      # mean/std, quantization params, labels (generated)
│   └── test_windows.h        # reference windows for the on-device check (generated)
├── ml/
│   ├── capture_gestures.py   # record labelled gestures over serial
│   ├── check_data.py         # per-class summary + example plot
│   ├── prepare_dataset.py    # windows + augmentation -> dataset.npz
│   ├── train_model.py        # 1D-CNN, --center --wide, session split, ablation
│   ├── quantize_model.py     # int8 TFLite + C headers
│   ├── export_test_windows.py
│   ├── gesture_bridge.py     # gestures -> key presses
│   └── data/                 # recorded CSVs (one folder per gesture)
└── docs/                     # plots, photos, demo GIF
```

## Reproduce

```bash
# Python side (inside ml/)
python3 -m venv venv && source venv/bin/activate
pip install pyserial pandas "numpy<2.2" matplotlib tensorflow scikit-learn pynput

python capture_gestures.py --label swipe_right --reps 20   # repeat per gesture and session
python prepare_dataset.py
python train_model.py --center --wide
python quantize_model.py                                   # writes ../include/*.h

# Firmware: open the project in VS Code + PlatformIO, then Upload
# Play: connect the phone to "GestureEngine", start HyperIMU (UDP, 192.168.4.1:4444, 100 Hz)
python gesture_bridge.py --mode game
```

## Next steps

- **Wearable version:** MPU-6050 on the wrist, read at exactly 100 Hz from a hardware timer, with no phone. Needs a new dataset because the axes and placement differ.
- **ESP32 as a Bluetooth keyboard (BLE HID),** so no laptop script is needed.
- **Faster inference** with ESP-NN optimised kernels, aiming for well under 97 ms.
- **More varied `other` data** to remove the remaining `other → swipe_left` confusions.
