// TinyML Gesture Engine - Phase 6.2: live inference on the phone stream
//
// Core 0 : udpReceiverTask  - receives phone packets, parses, queues them
// Core 1 : consumerTask     - resamples to exactly 100 Hz, fills a 128-sample ring buffer,
//                             and every 32 new samples hands a window to inference
// Core 1 : inferenceTask    - gravity removal, standardise, quantize, run the int8 model,
//                             gesture state machine, and the OLED display

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_timer.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"       // g_model                        (quantize_model.py)
#include "gesture_config.h"   // WINDOW, MEAN, STD, IN_SCALE... (quantize_model.py)

// ---------- Wi-Fi access point ----------
const char* AP_SSID = "GestureEngine";
const char* AP_PASS = "gesture123";
const uint16_t UDP_PORT = 4444;
WiFiUDP udp;

// ---------- OLED (128 x 64, SH1106 controller, I2C 0x3C, SDA = GPIO21, SCL = GPIO22) ----------
// 100 kHz I2C: 400 kHz corrupted the picture on this module (long jumper wires)
Adafruit_SH1106G display(128, 64, &Wire, -1, 100000, 100000);
bool oledOk = false;
const uint32_t SHOW_GESTURE_MS = 1500;    // how long a detected gesture stays on screen
// Short names that fit the screen in large text, same order as LABELS
const char* const SCREEN_NAME[NUM_CLASSES] = {"idle", "SWIPE >", "< SWIPE", "PUNCH", "CIRCLE", "SHAKE", "other"};

// ---------- One IMU sample from the phone ----------
// d[0..5] = ax, ay, az (m/s^2), gx, gy, gz (rad/s)
struct ImuSample {
  float d[6];
  uint32_t seq;
  uint32_t t_us;
};

// ---------- Settings ----------
const int QUEUE_LEN = 64;
const double OUT_PERIOD_MS = 10.0;     // resampled output: exactly 100 Hz
const uint32_t WARMUP_SAMPLES = 50;
const int STRIDE = 16;                 // run the model every 16 new samples (160 ms)
const float REPORT_THRESHOLD = 0.80f;  // only report confident predictions
const int    CONFIRM_WINDOWS = 2;      // a gesture must win this many windows in a row
const float  IDLE_THRESHOLD = 0.70f;   // what counts as "resting" when re-arming
const int    REARM_IDLE_WINDOWS = 4;   // rest this many windows (4 x 160 ms = ~640 ms) before the next gesture
const uint32_t MAX_LOCK_MS = 2500;     // re-arm anyway after this long

// ---------- FreeRTOS objects ----------
QueueHandle_t imuQueue;
TaskHandle_t inferenceHandle;

// ---------- Counters ----------
volatile uint32_t seqCounter = 0, droppedCount = 0, badCount = 0, zeroCount = 0;
volatile uint32_t inferCount = 0, skippedWindows = 0;
volatile uint32_t lastPreUs = 0, lastInvokeUs = 0;

// ---------- TensorFlow Lite Micro ----------
constexpr int ARENA_SIZE = 16 * 1024;              // 6.3 KB used, measured in step 6.1
alignas(16) static uint8_t tensor_arena[ARENA_SIZE];
static tflite::MicroErrorReporter micro_error_reporter;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

// ---------- Ring buffer (written only by consumerTask) ----------
static float ring[WINDOW][CHANNELS];
static int ringHead = 0;                 // where the next sample goes
static uint32_t ringCount = 0, sinceLast = 0;

// Snapshot of the latest 128 samples, oldest first, handed to inferenceTask
static float window_[WINDOW][CHANNELS];
static volatile bool inferenceBusy = false;

// =====================================================================
bool parsePacket(const char* text, ImuSample& s) {
  int n = sscanf(text, "%f,%f,%f,%f,%f,%f",
                 &s.d[0], &s.d[1], &s.d[2], &s.d[3], &s.d[4], &s.d[5]);
  s.t_us = micros();
  return (n == 6);
}

bool isAllZero(const ImuSample& s) {
  for (int i = 0; i < 6; i++) if (s.d[i] != 0.0f) return false;
  return true;
}

// =============== PRODUCER: core 0 ===============
void udpReceiverTask(void* param) {
  char buf[512];
  for (;;) {
    int len = udp.parsePacket();
    if (len > 0) {
      int n = udp.read(buf, sizeof(buf) - 1);
      buf[n] = '\0';
      ImuSample s;
      if (!parsePacket(buf, s)) { badCount++; continue; }
      if (isAllZero(s))         { zeroCount++; continue; }
      s.seq = seqCounter++;
      if (xQueueSend(imuQueue, &s, 0) != pdTRUE) droppedCount++;
    } else {
      vTaskDelay(1);
    }
  }
}

// Called for every resampled 100 Hz sample (on core 1, inside consumerTask)
void handleOutput(const float out[6]) {
  memcpy(ring[ringHead], out, sizeof(float) * CHANNELS);
  ringHead = (ringHead + 1) % WINDOW;
  ringCount++;
  sinceLast++;

  // Every STRIDE new samples, once the buffer is full, hand a window to inference
  if (ringCount >= WINDOW && sinceLast >= STRIDE) {
    sinceLast = 0;
    if (inferenceBusy) { skippedWindows++; return; }   // previous one still running
    for (int i = 0; i < WINDOW; i++) {                 // copy oldest -> newest
      memcpy(window_[i], ring[(ringHead + i) % WINDOW], sizeof(float) * CHANNELS);
    }
    inferenceBusy = true;
    xTaskNotifyGive(inferenceHandle);                  // wake inferenceTask
  }
}

// =============== CONSUMER + RESAMPLER: core 1, priority 2 ===============
void consumerTask(void* param) {
  ImuSample prev, cur;
  bool havePrev = false;
  uint32_t firstSeq = 0, firstT_us = 0;
  double T_ms = 10.45, nextOut_ms = 0;
  unsigned long lastReport = millis();

  for (;;) {
    if (xQueueReceive(imuQueue, &cur, pdMS_TO_TICKS(1000)) == pdTRUE) {
      if (!havePrev) {
        prev = cur; firstSeq = cur.seq; firstT_us = cur.t_us;
        nextOut_ms = 0; havePrev = true;
        continue;
      }
      uint32_t k = cur.seq - firstSeq;
      if (k >= WARMUP_SAMPLES) T_ms = (cur.t_us - firstT_us) / 1000.0 / k;

      double tPrev = (prev.seq - firstSeq) * T_ms;
      double tCur = k * T_ms;
      while (nextOut_ms <= tCur) {
        double alpha = (nextOut_ms - tPrev) / (tCur - tPrev);
        if (alpha < 0) alpha = 0;
        if (alpha > 1) alpha = 1;
        float out[6];
        for (int i = 0; i < 6; i++) out[i] = prev.d[i] + alpha * (cur.d[i] - prev.d[i]);
        handleOutput(out);
        nextOut_ms += OUT_PERIOD_MS;
      }
      prev = cur;
    }

    if (millis() - lastReport >= 5000) {
      lastReport = millis();
      Serial.printf("# phone T %.2f ms | inferences %lu  skipped %lu | last: prep %.2f ms, invoke %.2f ms"
                    " | dropped %lu bad %lu\n",
                    T_ms, (unsigned long)inferCount, (unsigned long)skippedWindows,
                    lastPreUs / 1000.0, lastInvokeUs / 1000.0,
                    (unsigned long)droppedCount, (unsigned long)badCount);
    }
  }
}

// =============== INFERENCE: core 1, priority 1 ===============
// Gesture state machine:
//   ARMED  --(same gesture wins CONFIRM_WINDOWS windows, p >= 0.80)--> report it, go LOCKED
//   LOCKED --(idle for REARM_IDLE_WINDOWS windows, or MAX_LOCK_MS passed)--> ARMED
// While LOCKED, the hand's return movement (e.g. the way back after a swipe) is ignored.
enum GestureState { ARMED, LOCKED };

// Big gesture name for 1.5 s after a detection; otherwise a small status screen.
// At 100 kHz a full redraw takes ~100 ms, so only redraw when something changed
// (or once a second for the live status line).
void updateDisplay(int shownCls, uint32_t shownAtMs, int best, float p, GestureState state) {
  if (!oledOk) return;
  static int lastScreen = -2;           // -1 = status screen, 0..6 = gesture screen
  static uint32_t lastDrawMs = 0;
  bool showing = shownCls >= 0 && millis() - shownAtMs < SHOW_GESTURE_MS;
  int screen = showing ? shownCls : (state == ARMED ? -1 : -3);
  if (screen == lastScreen && millis() - lastDrawMs < 1000) return;
  lastScreen = screen;
  lastDrawMs = millis();

  display.clearDisplay();
  display.setTextColor(SH110X_WHITE);
  if (showing) {
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("Gesture detected");
    display.setTextSize(2);                       // 12 x 16 px per character
    display.setCursor(0, 20);
    display.print(SCREEN_NAME[shownCls]);
    display.setTextSize(1);
    display.setCursor(0, 50);
    display.printf("p=%.2f  %.0f ms", p, lastInvokeUs / 1000.0);
  } else {
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("Gesture Engine");
    display.setTextSize(2);
    display.setCursor(0, 20);
    display.print(state == ARMED ? "READY" : "...");
    display.setTextSize(1);
    display.setCursor(0, 50);
    display.printf("%s %.2f", LABELS[best], p);
  }
  display.display();
}

void inferenceTask(void* param) {
  GestureState state = ARMED;
  int lastCls = -1, streak = 0, idleStreak = 0;
  uint32_t lockedAtMs = 0;
  int shownCls = -1;          // gesture currently on the OLED
  uint32_t shownAtMs = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);           // sleep until a window is ready

    int64_t t0 = esp_timer_get_time();

    // 1. Remove gravity: subtract this window's own mean from ax, ay, az
    if (CENTER_ACCEL) {
      for (int c = 0; c < 3; c++) {
        float sum = 0;
        for (int t = 0; t < WINDOW; t++) sum += window_[t][c];
        float mean = sum / WINDOW;
        for (int t = 0; t < WINDOW; t++) window_[t][c] -= mean;
      }
    }

    // 2. Standardise and 3. quantize straight into the model's input tensor
    int8_t* in = input->data.int8;
    for (int t = 0; t < WINDOW; t++) {
      for (int c = 0; c < CHANNELS; c++) {
        float x = (window_[t][c] - MEAN[c]) / STD[c];
        int q = (int)lroundf(x / IN_SCALE) + IN_ZERO_POINT;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        in[t * CHANNELS + c] = (int8_t)q;
      }
    }
    inferenceBusy = false;                             // window_ may now be overwritten

    int64_t t1 = esp_timer_get_time();
    interpreter->Invoke();
    int64_t t2 = esp_timer_get_time();
    lastPreUs = (uint32_t)(t1 - t0);
    lastInvokeUs = (uint32_t)(t2 - t1);
    inferCount++;

    // 4. Read the result
    int best = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
      if (output->data.int8[i] > output->data.int8[best]) best = i;
    }
    float p = (output->data.int8[best] - OUT_ZERO_POINT) * OUT_SCALE;

    // 5. Track how many windows in a row the same class has won confidently
    if (p >= REPORT_THRESHOLD) {
      if (best == lastCls) streak++;
      else { lastCls = best; streak = 1; }
    } else {
      lastCls = -1; streak = 0;
    }
    bool isIdle = strcmp(LABELS[best], "idle") == 0 && p >= IDLE_THRESHOLD;
    bool isGesture = strcmp(LABELS[best], "idle") != 0 && strcmp(LABELS[best], "other") != 0;

    // 6. State machine
    if (state == ARMED) {
      if (isGesture && streak >= CONFIRM_WINDOWS) {
        Serial.printf(">>> GESTURE: %s (%.0f%%)\n", LABELS[best], p * 100);
        shownCls = best;
        shownAtMs = millis();
        state = LOCKED;
        lockedAtMs = millis();
        idleStreak = 0;
      }
    } else {  // LOCKED
      idleStreak = isIdle ? idleStreak + 1 : 0;
      if (idleStreak >= REARM_IDLE_WINDOWS || millis() - lockedAtMs > MAX_LOCK_MS) {
        state = ARMED;
      }
    }

    Serial.printf("[%5lu] %-12s p=%.2f  %s\n", (unsigned long)inferCount, LABELS[best], p,
                  state == ARMED ? "armed" : "locked");

    updateDisplay(shownCls, shownAtMs, best, p, state);
  }
}

// =====================================================================
bool setupModel() {
  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch");
    return false;
  }
  static tflite::MicroMutableOpResolver<7> resolver;
  resolver.AddConv2D();
  resolver.AddExpandDims();
  resolver.AddFullyConnected();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter interp(model, resolver, tensor_arena, ARENA_SIZE,
                                         &micro_error_reporter, nullptr, nullptr);
  if (interp.AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed");
    return false;
  }
  interpreter = &interp;
  input = interp.input(0);
  output = interp.output(0);
  Serial.printf("# model ready: arena %u bytes used\n", (unsigned)interp.arena_used_bytes());
  return true;
}

void setup() {
  Serial.begin(921600);
  delay(1000);

  // OLED first, so it can show what is happening during start-up
  Wire.begin(21, 22);
  oledOk = display.begin(0x3C, true);              // SH1106: address, reset
  if (oledOk) {
    display.clearDisplay();
    display.setTextColor(SH110X_WHITE);
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("Gesture Engine");
    display.println("loading model...");
    display.display();
  } else {
    Serial.println("# OLED not found - continuing without it");
  }

  if (!setupModel()) {
    while (true) delay(1000);
  }

  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.printf("# AP '%s' started, IP: %s\n", AP_SSID, WiFi.softAPIP().toString().c_str());
  udp.begin(UDP_PORT);

  if (oledOk) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("Wi-Fi: GestureEngine");
    display.println("Start HyperIMU...");
    display.display();
  }

  imuQueue = xQueueCreate(QUEUE_LEN, sizeof(ImuSample));
  xTaskCreatePinnedToCore(udpReceiverTask, "udpRx",     4096, NULL, 2, NULL, 0);
  xTaskCreatePinnedToCore(inferenceTask,   "inference", 8192, NULL, 1, &inferenceHandle, 1);
  xTaskCreatePinnedToCore(consumerTask,    "consumer",  8192, NULL, 2, NULL, 1);
}

void loop() {
  vTaskDelete(NULL);
}