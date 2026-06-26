// main.cpp — ESP32 Bearing Fault Detector
// Board  : ESP32 DevKit V1 (30-pin)
// Sensor : MPU6050 via I2C (SDA=GPIO21, SCL=GPIO22)
// Model  : Compact MLP int8 TFLite (10-class bearing fault)
//
// Wiring:
//   MPU6050 VCC  → ESP32 3.3V
//   MPU6050 GND  → ESP32 GND
//   MPU6050 SDA  → ESP32 GPIO 21
//   MPU6050 SCL  → ESP32 GPIO 22
//   MPU6050 AD0  → GND  (sets I2C address to 0x68)

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <EloquentTinyML.h>
// #include <eloquent_tinyml/tensorflow.h>

#include "model_data.h"
#include "scaler_params.h"

// ── CONFIG ────────────────────────────────────────────────────────────────────
#define NUM_FEATURES      9
#define NUM_CLASSES       10
#define SAMPLE_COUNT      256     // samples per inference window
#define SAMPLE_RATE_HZ    1000    // target ~1kHz via delay
#define TENSOR_ARENA_KB   20      // start at 20KB, tune if needed

// TFLite arena: TENSOR_ARENA_KB × 1024 bytes on heap
// Rationale: 15KB model + activations + I/O buffers comfortably fit in 20KB.
// ESP32 has ~320KB SRAM; reduce if you see allocation failures.
#define TENSOR_ARENA_SIZE (TENSOR_ARENA_KB * 1024)

// ── GLOBALS ───────────────────────────────────────────────────────────────────
Adafruit_MPU6050 mpu;

// EloquentTinyML wraps TFLite Micro interpreter
Eloquent::TinyML::TfLite<NUM_FEATURES,NUM_CLASSES,TENSOR_ARENA_SIZE> tf;


// Raw accelerometer buffer (X axis only — matches training data: DE_time)
// Using X-axis as drive-end proxy. Change to accel.acceleration.y/z if needed.
float accel_buffer[SAMPLE_COUNT];

// ── FEATURE EXTRACTION ───────────────────────────────────────────────────────
// Computes the same 9 features used during training (phase2_preprocess.py)
// Order MUST match FEATURE_COLS = [max,min,mean,sd,rms,skewness,kurtosis,crest,form]

struct Features {
    float max_val, min_val, mean_val, sd_val, rms_val;
    float skewness, kurtosis, crest, form;
};

Features extract_features(float* buf, int n) {
    Features f;

    // Pass 1: max, min, mean, rms
    float sum = 0, sum_sq = 0;
    f.max_val = buf[0];
    f.min_val = buf[0];

    for (int i = 0; i < n; i++) {
        float x = buf[i];
        if (x > f.max_val) f.max_val = x;
        if (x < f.min_val) f.min_val = x;
        sum    += x;
        sum_sq += x * x;
    }
    f.mean_val = sum / n;
    f.rms_val  = sqrt(sum_sq / n);

    // Pass 2: sd, skewness, kurtosis
    float sum2 = 0, sum3 = 0, sum4 = 0;
    for (int i = 0; i < n; i++) {
        float d  = buf[i] - f.mean_val;
        float d2 = d * d;
        sum2 += d2;
        sum3 += d2 * d;
        sum4 += d2 * d2;
    }
    f.sd_val   = sqrt(sum2 / n);

    // Guard against division by zero (flat signal)
    float sd3  = (f.sd_val > 1e-10f) ? (f.sd_val * f.sd_val * f.sd_val) : 1e-10f;
    float sd4  = sd3 * f.sd_val;
    f.skewness = (sum3 / n) / sd3;
    f.kurtosis = (sum4 / n) / sd4 - 3.0f;  // excess kurtosis (Fisher def.)

    // Crest factor = max_abs / rms
    // Form factor  = rms / mean_abs
    float max_abs  = max(fabs(f.max_val), fabs(f.min_val));
    float mean_abs = 0;
    for (int i = 0; i < n; i++) mean_abs += fabs(buf[i]);
    mean_abs /= n;

    f.crest = (f.rms_val > 1e-10f) ? (max_abs / f.rms_val)  : 0.0f;
    f.form  = (mean_abs  > 1e-10f) ? (f.rms_val / mean_abs) : 0.0f;

    return f;
}

// ── NORMALISATION (mirrors StandardScaler from phase2) ───────────────────────
// scaler_params.h provides FEATURE_MEANS[], FEATURE_STDS[], scale_features()
void build_input_vector(Features& feat, float* input_vec) {
    input_vec[0] = feat.max_val;
    input_vec[1] = feat.min_val;
    input_vec[2] = feat.mean_val;
    input_vec[3] = feat.sd_val;
    input_vec[4] = feat.rms_val;
    input_vec[5] = feat.skewness;
    input_vec[6] = feat.kurtosis;
    input_vec[7] = feat.crest;
    input_vec[8] = feat.form;

    // Apply z-score normalisation: (x - mean) / std
    // Uses the inline function from scaler_params.h
    scale_features(input_vec);
}

// ── SETUP ─────────────────────────────────────────────────────────────────────
void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("\n========================================");
    Serial.println("  ESP32 Bearing Fault Detector v1.0");
    Serial.println("========================================");

    // Initialise MPU6050
    Wire.begin(21, 22);   // SDA=21, SCL=22 (ESP32 default I2C pins)
    
    // Print WHO_AM_I so we can identify clone chips (genuine returns 0x68)
    Wire.beginTransmission(0x68);
    Wire.write(0x75);
    Wire.endTransmission(false);
    Wire.requestFrom((uint8_t)0x68, (uint8_t)1);
    if (Wire.available()) {
        Serial.print("[i] MPU6050 WHO_AM_I = 0x");
        Serial.println(Wire.read(), HEX);
    }

    if (!mpu.begin()) {
        Serial.println("[ERROR] MPU6050 not found — check wiring!");
        Serial.println("  VCC→3.3V  GND→GND  SDA→GPIO21  SCL→GPIO22  AD0→GND");
        while (1) delay(100);   // halt
    }
    Serial.println("[✓] MPU6050 initialised");

    // Configure accelerometer range
    // ±8g covers typical bearing vibration; change to 2g for quieter machines
    mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_94_HZ);
    Serial.println("[✓] MPU6050 configured: ±8g, 94Hz LPF");

    // Load TFLite model
    if (!tf.begin(model_a_int8_tflite)) {
        Serial.print("[ERROR] TFLite model load failed. Error: ");
        // Serial.println(tf.errorMessage());
        while (1) delay(100);
    }
    Serial.print("[✓] TFLite model loaded — arena: ");
    Serial.print(TENSOR_ARENA_KB);
    Serial.println(" KB");

    Serial.println("\n[→] Starting inference loop...\n");
    Serial.println("Format: CLASS | Confidence | Latency | Raw scores");
    Serial.println("─────────────────────────────────────────────────");
}

// ── MAIN LOOP ─────────────────────────────────────────────────────────────────
void loop() {
    // ── 1. Collect SAMPLE_COUNT accelerometer readings ──────────────────────
    uint32_t t_collect_start = micros();

    for (int i = 0; i < SAMPLE_COUNT; i++) {
        sensors_event_t a, g, temp;
        mpu.getEvent(&a, &g, &temp);
        accel_buffer[i] = a.acceleration.x;   // drive-end axis proxy

        // Busy-wait to maintain ~1kHz sample rate
        // Note: delayMicroseconds(1000) gives ~1kHz but I2C read overhead
        // (~400us at 400kHz) means effective rate is ~700Hz. This is fine
        // for feature extraction (no FFT needed in this pipeline).
        delayMicroseconds(600);   // tune to get ~1kHz effective rate
    }

    uint32_t t_collect_ms = (micros() - t_collect_start) / 1000;

    // ── 2. Extract features ──────────────────────────────────────────────────
    Features feat = extract_features(accel_buffer, SAMPLE_COUNT);

    // ── 3. Build + normalise input vector ───────────────────────────────────
    float input_vec[NUM_FEATURES];
    build_input_vector(feat, input_vec);

    // ── 4. Run inference — measure latency precisely ─────────────────────────
    float scores[NUM_CLASSES];
    uint32_t t_infer_start = micros();
    tf.predict(input_vec, scores);
    uint32_t t_infer_us    = micros() - t_infer_start;
    float    t_infer_ms    = t_infer_us / 1000.0f;

    // ── 5. Find predicted class + confidence ─────────────────────────────────
    int   pred_class = 0;
    float pred_conf  = scores[0];
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (scores[i] > pred_conf) {
            pred_conf  = scores[i];
            pred_class = i;
        }
    }

    // ── 6. Serial output ─────────────────────────────────────────────────────
    Serial.print("FAULT: ");
    Serial.print(CLASS_NAMES[pred_class]);
    Serial.print("  | Conf: ");
    Serial.print(pred_conf * 100.0f, 1);
    Serial.print("%  | Infer: ");
    Serial.print(t_infer_ms, 3);
    Serial.print(" ms  | Collect: ");
    Serial.print(t_collect_ms);
    Serial.print(" ms  | Scores: [");
    for (int i = 0; i < NUM_CLASSES; i++) {
        Serial.print(scores[i], 3);
        if (i < NUM_CLASSES - 1) Serial.print(", ");
    }
    Serial.println("]");

    // Wait before next window (non-overlapping windows for now)
    delay(500);
}