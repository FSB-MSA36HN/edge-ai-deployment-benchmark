/*
 * Approach A — Rule/heuristic IMU gesture baseline
 * Target: Arduino Nano 33 BLE Sense (LSM9DS1)
 * Issue: THA-1118 — 4-way benchmark column A
 *
 * Protocol: 100 Hz, 1 s window, classes LEFT/RIGHT/UP/IDLE
 * Mirrors Python logic in benchmark/src/approach_a_rule.py
 */

#include <Arduino_LSM9DS1.h>

enum GestureClass { GESTURE_LEFT = 0, GESTURE_RIGHT = 1, GESTURE_UP = 2, GESTURE_IDLE = 3 };

const int WINDOW_SAMPLES = 100;
const float SAMPLE_INTERVAL_MS = 10.0f;

float ax_buf[WINDOW_SAMPLES];
float ay_buf[WINDOW_SAMPLES];
float az_buf[WINDOW_SAMPLES];
int sample_idx = 0;
unsigned long last_sample_ms = 0;

int predictRule(float ax_mean, float az_mean, float energy) {
  (void)az_mean;
  if (energy < 0.08f) return GESTURE_IDLE;
  if (ax_mean < -0.15f) return GESTURE_LEFT;
  if (ax_mean > 0.15f) return GESTURE_RIGHT;
  if (energy > 0.15f && abs(ax_mean) < 0.15f) return GESTURE_UP;
  return GESTURE_IDLE;
}

void setup() {
  Serial.begin(115200);
  while (!IMU.begin()) {
    delay(500);
    Serial.println("IMU init failed");
  }
  Serial.println("rule_baseline ready");
}

void loop() {
  if (millis() - last_sample_ms < (unsigned long)SAMPLE_INTERVAL_MS) return;
  last_sample_ms = millis();

  float ax, ay, az;
  if (!IMU.readAcceleration(ax, ay, az)) return;

  ax_buf[sample_idx] = ax;
  ay_buf[sample_idx] = ay;
  az_buf[sample_idx] = az;
  sample_idx++;

  if (sample_idx < WINDOW_SAMPLES) return;
  sample_idx = 0;

  float ax_mean = 0, az_mean = 0, energy = 0;
  for (int i = 0; i < WINDOW_SAMPLES; i++) {
    ax_mean += ax_buf[i];
    az_mean += az_buf[i];
    energy += ax_buf[i] * ax_buf[i] + ay_buf[i] * ay_buf[i] + az_buf[i] * az_buf[i];
  }
  ax_mean /= WINDOW_SAMPLES;
  az_mean /= WINDOW_SAMPLES;
  energy /= WINDOW_SAMPLES;

  unsigned long t0 = micros();
  int pred = predictRule(ax_mean, az_mean, energy);
  unsigned long infer_us = micros() - t0;

  const char* labels[] = {"LEFT", "RIGHT", "UP", "IDLE"};
  Serial.print(labels[pred]);
  Serial.print(" infer_us=");
  Serial.println(infer_us);
}
