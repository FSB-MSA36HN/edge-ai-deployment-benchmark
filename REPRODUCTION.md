# Reproduction Guide

This document specifies how to reproduce the benchmark numbers cited in the companion paper and what outputs to expect.

## Environment

- **Python:** 3.10+ (tested on 3.12)
- **OS:** macOS / Linux (Windows should work with the same venv steps)
- **Dependencies:** `pip install -r requirements.txt` (NumPy, scikit-learn, TensorFlow ≥2.15, Flask, Matplotlib)

## Full reproduction command

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py --seeds 10 --cv-folds 5 --tag MEASURED-HOST
```

Equivalent:

```bash
python scripts/run_benchmark.py --seeds 10 --cv-folds 5 --tag MEASURED-HOST
```

## Protocol (paper Table / Section alignment)

| Parameter | Value |
|-----------|-------|
| Gesture classes | 8 (`LEFT`, `RIGHT`, `UP`, `DOWN`, `IDLE`, `SHAKE`, `CIRCLE`, `DOUBLE_SHAKE`) |
| Window | 100 samples × 6 channels @ 100 Hz (1 s) |
| Windows per class | 80 |
| Statistical runs | 10 seeds × 5-fold stratified CV = **50 runs per paradigm** |
| Seed list | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 |
| Representative split seed | 42 |
| FL rounds (paradigm D) | 8 |

## Expected statistical summary

Values below are from the reference run committed in `results/` (generated 2026-06-24, tag `MEASURED-HOST`). Re-runs may differ slightly due to TensorFlow nondeterminism; tolerances are given for CI-style checks.

### Accuracy / F1 (mean ± std over 50 CV runs)

| Paradigm | Accuracy | F1 macro |
|----------|----------|----------|
| A Rule | 0.811 ± 0.014 | 0.778 ± 0.012 |
| B Cloud | 0.999 ± 0.002 | 0.999 ± 0.002 |
| C TinyML | 0.986 ± 0.013 | 0.986 ± 0.013 |
| D TinyML+FL | 0.980 ± 0.013 | 0.980 ± 0.013 |

**Tolerance:** ±0.02 on mean accuracy per paradigm when re-running with identical protocol.

### Representative single-split run (seed 42)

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

RAM, flash, and bandwidth columns use tag **`ESTIMATED-MCU`** (design targets for Nano 33 BLE Sense class hardware). Accuracy, F1, and host latency use **`MEASURED-HOST`**.

## Output artifacts

After a successful run:

| Path | Contents |
|------|----------|
| `results/benchmark_results.json` | Machine-readable full payload (`meta`, `protocol`, `statistics`, `approaches`) |
| `results/benchmark_results.md` | Human-readable tables + confusion matrix + FL round log |
| `data/synthetic_imu_gesture.json` | Dataset for representative split |
| `artifacts/gesture_int8.tflite` | Quantized TinyML model (paradigm C/D) |
| `artifacts/seed*_fold*/` | Per-fold training artifacts from CV loop |

### JSON `meta` fields to verify

```json
{
  "measurement_tag": "MEASURED-HOST",
  "classes": ["LEFT", "RIGHT", "UP", "DOWN", "IDLE", "SHAKE", "CIRCLE", "DOUBLE_SHAKE"],
  "note": "Accuracy/latency MEASURED-HOST; RAM/flash MCU values ESTIMATED until board harness runs."
}
```

## Quick smoke test (faster)

For environment validation only (~2–3 min):

```bash
python run_benchmark.py --seeds 2 --cv-folds 2 --windows-per-class 40
```

Smoke runs are **not** comparable to paper numbers; use the full command above for publication reproduction.

## Firmware / coordinator (optional)

- Rule baseline sketch: `firmware/rule_baseline/rule_baseline.ino`
- FL coordinator reference: `coordinator/fedavg_coordinator.py`

On-device `MEASURED-MCU` numbers require a future board harness; until then, treat MCU resource columns as estimates.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ModuleNotFoundError: tensorflow` | Activate venv; `pip install -r requirements.txt` |
| Run hangs on first CV fold | Normal — TensorFlow training per fold; watch stdout for `seed=N fold=M` progress |
| Accuracy far from table | Confirm `--seeds 10 --cv-folds 5`; check TensorFlow version ≥2.15 |
