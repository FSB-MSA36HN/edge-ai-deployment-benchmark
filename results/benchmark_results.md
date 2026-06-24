# IMU 4-Way Benchmark Results

**Generated:** 2026-06-24T07:28:25.279735+00:00  
**Tag:** `MEASURED-HOST`  
**Issue:** [THA-1162](/THA/issues/THA-1162)

**Classes (8):** LEFT, RIGHT, UP, DOWN, IDLE, SHAKE, CIRCLE, DOUBLE_SHAKE

## Statistical summary (mean ± std)

| Paradigm | Accuracy | F1 macro |
|----------|----------|----------|
| A Rule | 0.811 ± 0.014 | 0.778 ± 0.012 |
| B Cloud | 0.999 ± 0.002 | 0.999 ± 0.002 |
| C TinyML | 0.986 ± 0.013 | 0.986 ± 0.013 |
| D TinyML+FL | 0.980 ± 0.013 | 0.980 ± 0.013 |

## Representative run (single split)

| Metric | A Rule | B Cloud | C TinyML | D TinyML+FL |
|--------|--------|---------|----------|-------------|
| Accuracy | 0.836 | 0.996 | 0.969 | 0.961 |
| F1 macro | 0.779 | 0.996 | 0.969 | 0.960 |
| Latency p50 (ms) | 0.061 | 12.338 | 0.002 | 0.002 |
| Latency p95 (ms) | 0.088 | 12.671 | 0.002 | 0.002 |
| RAM peak (KB) | 5.0 | 8.0 | 34.0 | 42.0 |
| Flash model (KB) | 14.0 | 0.0 | 6.8 | 6.8 |
| BW / window (B) | 0 | 2404 | 0 | 0 |
| Comm KB/round (D) | — | — | — | 16.4 |

## TinyML confusion matrix (C)

| | LEFT | RIGHT | UP | DOWN | IDLE | SHAKE | CIRCLE | DOUBLE_SHAKE |
|---|---|---|---|---|---|---|---|---|
| **LEFT** | 33 | 0 | 0 | 0 | 4 | 1 | 0 | 0 |
| **RIGHT** | 0 | 26 | 0 | 1 | 2 | 0 | 0 | 0 |
| **UP** | 0 | 0 | 31 | 0 | 0 | 0 | 0 | 0 |
| **DOWN** | 0 | 0 | 0 | 38 | 0 | 0 | 0 | 0 |
| **IDLE** | 0 | 0 | 0 | 0 | 30 | 0 | 0 | 0 |
| **SHAKE** | 0 | 0 | 0 | 0 | 0 | 29 | 0 | 0 |
| **CIRCLE** | 0 | 0 | 0 | 0 | 0 | 0 | 35 | 0 |
| **DOUBLE_SHAKE** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 26 |

## FL rounds (D)

| Round | Train loss | Test acc | Comm KB |
|-------|------------|----------|---------|
| 1 | 1.8012 | 0.504 | 16.4 |
| 2 | 1.4391 | 0.816 | 16.4 |
| 3 | 1.0224 | 0.840 | 16.4 |
| 4 | 0.7327 | 0.980 | 16.4 |
| 5 | 0.5602 | 0.988 | 16.4 |
| 6 | 0.4379 | 0.992 | 16.4 |
| 7 | 0.3833 | 0.992 | 16.4 |
| 8 | 0.3123 | 0.984 | 16.4 |

## Protocol

- Seeds: 10 ([42, 43, 44, 45, 46, 47, 48, 49, 50, 51])
- CV folds: 5
- Total runs per paradigm: 50

## Artifact paths

- Dataset: `data/synthetic_imu_gesture.json`
- TFLite model (C): `artifacts/gesture_int8.tflite`
- JSON: `results/benchmark_results.json`
- Firmware rule baseline: `firmware/rule_baseline/rule_baseline.ino`
- FL coordinator: `coordinator/fedavg_coordinator.py`
