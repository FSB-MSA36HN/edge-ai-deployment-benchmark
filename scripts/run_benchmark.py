#!/usr/bin/env python3
"""Run 4-way IMU MCU benchmark (A/B/C/D) and emit JSON + markdown report."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.approach_a_rule import run_benchmark as run_a
from src.approach_b_cloud import run_benchmark as run_b
from src.approach_c_tinyml import run_benchmark as run_c
from src.approach_d_fl import run_benchmark as run_d
from src.dataset import CLASSES, generate_dataset, save_dataset, train_test_split


def _write_report(results: dict, out_md: Path) -> None:
    a, b, c, d = results["approaches"]["A"], results["approaches"]["B"], results["approaches"]["C"], results["approaches"]["D"]
    stats = results.get("statistics", {})
    lines = [
        "# IMU 4-Way Benchmark Results",
        "",
        f"**Generated:** {results['meta']['timestamp']}  ",
        f"**Tag:** `{results['meta']['measurement_tag']}`  ",
        f"**Issue:** [THA-1162](/THA/issues/THA-1162)",
        "",
        f"**Classes ({len(CLASSES)}):** {', '.join(CLASSES)}",
        "",
        "## Statistical summary (mean ± std)",
        "",
        "| Paradigm | Accuracy | F1 macro |",
        "|----------|----------|----------|",
    ]
    for key, label in (
        ("A", "A Rule"),
        ("B", "B Cloud"),
        ("C", "C TinyML"),
        ("D", "D TinyML+FL"),
    ):
        s = stats.get(key, {})
        acc = f"{s.get('accuracy_mean', 0):.3f} ± {s.get('accuracy_std', 0):.3f}"
        f1 = f"{s.get('f1_mean', 0):.3f} ± {s.get('f1_std', 0):.3f}"
        lines.append(f"| {label} | {acc} | {f1} |")

    lines.extend(
        [
            "",
            "## Representative run (single split)",
            "",
            "| Metric | A Rule | B Cloud | C TinyML | D TinyML+FL |",
            "|--------|--------|---------|----------|-------------|",
            f"| Accuracy | {a['accuracy']:.3f} | {b['accuracy']:.3f} | {c['accuracy']:.3f} | {d['accuracy']:.3f} |",
            f"| F1 macro | {a['f1_macro']:.3f} | {b['f1_macro']:.3f} | {c['f1_macro']:.3f} | {d['f1_macro']:.3f} |",
            f"| Latency p50 (ms) | {a['inference_latency_ms_p50']:.3f} | {b['e2e_latency_ms_p50']:.3f} | {c['inference_latency_ms_p50']:.3f} | {d['inference_latency_ms_p50']:.3f} |",
            f"| Latency p95 (ms) | {a['inference_latency_ms_p95']:.3f} | {b['e2e_latency_ms_p95']:.3f} | {c['inference_latency_ms_p95']:.3f} | {d['inference_latency_ms_p95']:.3f} |",
            f"| RAM peak (KB) | {a['ram_peak_kb']:.1f} | {b['ram_peak_kb']:.1f} | {c['ram_peak_kb']:.1f} | {d['ram_peak_kb']:.1f} |",
            f"| Flash model (KB) | {a['flash_kb']:.1f} | {b['flash_kb']:.1f} | {c['flash_kb']:.1f} | {d['flash_kb']:.1f} |",
            f"| BW / window (B) | {a['bandwidth_bytes_per_window']:.0f} | {b['bandwidth_bytes_per_window']:.0f} | {c['bandwidth_bytes_per_window']:.0f} | {d['bandwidth_bytes_per_window']:.0f} |",
            f"| Comm KB/round (D) | — | — | — | {d['comm_kb_per_round']:.1f} |",
            "",
            "## TinyML confusion matrix (C)",
            "",
            _confusion_md(c["confusion"], CLASSES),
            "",
            "## FL rounds (D)",
            "",
            "| Round | Train loss | Test acc | Comm KB |",
            "|-------|------------|----------|---------|",
        ]
    )
    for r in d["rounds"]:
        lines.append(f"| {r['round_num']} | {r['train_loss']:.4f} | {r['test_accuracy']:.3f} | {r['comm_kb']:.1f} |")

    protocol = results.get("protocol", {})
    lines.extend(
        [
            "",
            "## Protocol",
            "",
            f"- Seeds: {protocol.get('seeds', 'n/a')} ({protocol.get('seed_list', [])})",
            f"- CV folds: {protocol.get('cv_folds', 'n/a')}",
            f"- Total runs per paradigm: {protocol.get('total_runs_per_approach', 'n/a')}",
            "",
            "## Artifact paths",
            "",
            f"- Dataset: `{results['meta']['dataset_path']}`",
            f"- TFLite model (C): `{c.get('model_path', 'n/a')}`",
            f"- JSON: `{results['meta']['json_path']}`",
            f"- Firmware rule baseline: `firmware/rule_baseline/rule_baseline.ino`",
            f"- FL coordinator: `coordinator/fedavg_coordinator.py`",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _confusion_md(matrix: list[list[int]], labels: tuple[str, ...]) -> str:
    header = "| | " + " | ".join(labels) + " |"
    sep = "|---|" + "|".join(["---"] * len(labels)) + "|"
    rows = [header, sep]
    for i, row in enumerate(matrix):
        rows.append("| **" + labels[i] + "** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(rows)


def _collect_cv_statistics(
    seeds: list[int],
    windows_per_class: int,
    cv_folds: int,
    fl_rounds: int,
    artifacts_dir: Path,
) -> tuple[dict[str, dict[str, float]], int]:
    accum: dict[str, dict[str, list[float]]] = {
        k: {"accuracy": [], "f1_macro": []} for k in ("A", "B", "C", "D")
    }
    total_runs = 0

    for seed in seeds:
        windows = generate_dataset(windows_per_class=windows_per_class, seed=seed)
        labels = np.array([w.label for w in windows])
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.arange(len(windows)), labels)):
            train = [windows[i] for i in train_idx]
            test = [windows[i] for i in test_idx]
            fold_artifacts = artifacts_dir / f"seed{seed}_fold{fold_idx}"
            fold_artifacts.mkdir(parents=True, exist_ok=True)

            for key, result in (
                ("A", run_a(test)),
                ("B", run_b(train, test)),
                ("C", run_c(train, test, fold_artifacts)),
                ("D", run_d(train, test, n_rounds=fl_rounds)),
            ):
                accum[key]["accuracy"].append(result.accuracy)
                accum[key]["f1_macro"].append(result.f1_macro)
                total_runs += 1

            print(
                f"  seed={seed} fold={fold_idx + 1}/{cv_folds}: "
                f"A={accum['A']['accuracy'][-1]:.3f} B={accum['B']['accuracy'][-1]:.3f} "
                f"C={accum['C']['accuracy'][-1]:.3f} D={accum['D']['accuracy'][-1]:.3f}"
            )

    statistics: dict[str, dict[str, float]] = {}
    for key in ("A", "B", "C", "D"):
        acc = np.array(accum[key]["accuracy"])
        f1 = np.array(accum[key]["f1_macro"])
        statistics[key] = {
            "accuracy_mean": float(np.mean(acc)),
            "accuracy_std": float(np.std(acc)),
            "f1_mean": float(np.mean(f1)),
            "f1_std": float(np.std(f1)),
        }
    return statistics, total_runs // 4


def main() -> int:
    parser = argparse.ArgumentParser(description="IMU 4-way benchmark (8-class, multi-seed CV)")
    parser.add_argument("--windows-per-class", type=int, default=80)
    parser.add_argument("--fl-rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help="Seed for representative single-split run")
    parser.add_argument("--seeds", type=int, default=10, help="Number of independent seeds for statistics")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified k-fold count")
    parser.add_argument("--tag", default="MEASURED-HOST")
    args = parser.parse_args()

    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    artifacts_dir = ROOT / "artifacts"
    results_dir.mkdir(parents=True, exist_ok=True)

    seed_list = [42 + i for i in range(args.seeds)]
    print(f"Running {args.seeds} seeds × {args.cv_folds}-fold stratified CV ({len(CLASSES)} classes)...")
    statistics, runs_per_approach = _collect_cv_statistics(
        seeds=seed_list,
        windows_per_class=args.windows_per_class,
        cv_folds=args.cv_folds,
        fl_rounds=args.fl_rounds,
        artifacts_dir=artifacts_dir,
    )

    print("\nGenerating representative run (train/test split)...")
    windows = generate_dataset(windows_per_class=args.windows_per_class, seed=args.seed)
    dataset_path = data_dir / "synthetic_imu_gesture.json"
    save_dataset(windows, dataset_path)
    train, test = train_test_split(windows, seed=args.seed)

    print("Running A (rule)...")
    res_a = run_a(test)
    print("Running B (cloud)...")
    res_b = run_b(train, test)
    print("Running C (TinyML)...")
    res_c = run_c(train, test, artifacts_dir)
    print("Running D (TinyML+FL)...")
    res_d = run_d(train, test, n_rounds=args.fl_rounds)

    payload = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "measurement_tag": args.tag,
            "issue": "THA-1162",
            "hardware_target": "Arduino Nano 33 BLE Sense (design target)",
            "dataset_path": str(dataset_path.relative_to(ROOT)),
            "json_path": "",
            "classes": list(CLASSES),
            "note": "Accuracy/latency MEASURED-HOST; RAM/flash MCU values ESTIMATED until board harness runs.",
        },
        "protocol": {
            "seeds": args.seeds,
            "seed_list": seed_list,
            "cv_folds": args.cv_folds,
            "total_runs_per_approach": runs_per_approach,
            "windows_per_class": args.windows_per_class,
        },
        "statistics": statistics,
        "approaches": {
            "A": asdict(res_a),
            "B": asdict(res_b),
            "C": asdict(res_c),
            "D": asdict(res_d),
        },
    }

    json_path = results_dir / "benchmark_results.json"
    md_path = results_dir / "benchmark_results.md"
    payload["meta"]["json_path"] = str(json_path.relative_to(ROOT))
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_report(payload, md_path)

    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")
    print("\nStatistics (mean ± std):")
    for key in "ABCD":
        s = statistics[key]
        print(
            f"  {key}: acc={s['accuracy_mean']:.3f}±{s['accuracy_std']:.3f} "
            f"f1={s['f1_mean']:.3f}±{s['f1_std']:.3f}"
        )
    print("\nRepresentative run:")
    for key in "ABCD":
        r = payload["approaches"][key]
        print(f"  {key}: acc={r['accuracy']:.3f} f1={r['f1_macro']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
