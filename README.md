# Edge AI Deployment Benchmark

Reproducible **four-way** comparison of IMU gesture classification on resource-constrained microcontroller-class nodes:

| Paradigm | Description |
|----------|-------------|
| **A — Rule** | Hand-crafted thresholds on accelerometer/gyro features |
| **B — Cloud** | Feature upload + server-side Random Forest |
| **C — TinyML** | On-device INT8 TFLite MLP |
| **D — TinyML + FL** | Federated fine-tuning of the TinyML model (FedAvg) |

Dataset: **8 synthetic gesture classes** (`LEFT`, `RIGHT`, `UP`, `DOWN`, `IDLE`, `SHAKE`, `CIRCLE`, `DOUBLE_SHAKE`) at 100 Hz / 1 s windows, aligned with Arduino Nano 33 BLE Sense IMU framing.

Companion paper: *A Decision Framework for Edge AI Deployment: Comparative Study of Rule-Based, Cloud, TinyML, and Federated TinyML on Resource-Constrained IMU Sensor Nodes* (IEEE Access submission).

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_benchmark.py --seeds 10
```

Default protocol: **10 independent seeds × 5-fold stratified CV** (50 runs per paradigm) plus one representative train/test split for latency tables. Expect ~15–25 minutes on a modern laptop (TensorFlow training dominates).

Outputs land in `results/benchmark_results.json` and `results/benchmark_results.md`.

See [REPRODUCTION.md](REPRODUCTION.md) for expected numbers, measurement tags, and verification steps.

## Repository layout

```
.
├── run_benchmark.py              # top-level entrypoint
├── scripts/run_benchmark.py      # orchestrator (multi-seed CV + report)
├── requirements.txt
├── src/
│   ├── dataset.py                # 8-class synthetic IMU generator
│   ├── features.py
│   ├── approach_a_rule.py
│   ├── approach_b_cloud.py
│   ├── approach_c_tinyml.py
│   └── approach_d_fl.py
├── coordinator/fedavg_coordinator.py
├── firmware/rule_baseline/rule_baseline.ino
├── data/synthetic_imu_gesture.json   # sample dataset (regenerated on run)
├── artifacts/                    # generated .tflite (gitignored)
└── results/                      # JSON + markdown reports
```

## CLI options

```bash
python run_benchmark.py --help
```

| Flag | Default | Purpose |
|------|---------|---------|
| `--seeds` | 10 | Independent RNG seeds for statistics |
| `--cv-folds` | 5 | Stratified k-fold per seed |
| `--windows-per-class` | 80 | Synthetic windows per class |
| `--fl-rounds` | 8 | Federated aggregation rounds (D) |
| `--seed` | 42 | Seed for representative single-split run |
| `--tag` | `MEASURED-HOST` | Measurement provenance tag in output |

## Measurement tags

| Tag | Meaning |
|-----|---------|
| `MEASURED-HOST` | Accuracy, F1, and host-side latency measured in Python |
| `ESTIMATED-MCU` | RAM, flash, and bandwidth figures are design estimates until on-board harness runs |

## Citation

If you use this benchmark, please cite:

```bibtex
@article{hoa2026edgeai,
  title   = {A Decision Framework for Edge {AI} Deployment: Comparative Study of Rule-Based, Cloud, TinyML, and Federated TinyML on Resource-Constrained {IMU} Sensor Nodes},
  author  = {Hoa, Pham Ngoc and Hiep, Do Quang and Duc, Ngo Anh and Duong, Trinh Duc and others},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```

## License

Academic/research use. See repository license file when published.
