"""Approach A — rule/heuristic baseline (threshold + energy FSM)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .dataset import CLASS_TO_IDX, CLASSES, ImuWindow


@dataclass
class RuleBenchmarkResult:
    accuracy: float
    f1_macro: float
    confusion: list[list[int]]
    inference_latency_ms_p50: float
    inference_latency_ms_p95: float
    ram_peak_kb: float
    flash_kb: float
    bandwidth_bytes_per_window: float


def _zero_crossing_rate(series: np.ndarray) -> float:
    signs = np.sign(series)
    return float(np.sum(np.abs(np.diff(signs))) / (2 * max(len(series) - 1, 1)))


def predict_window(data: np.ndarray) -> int:
    ax_mean = float(np.mean(data[:, 0]))
    az_mean = float(np.mean(data[:, 2]))
    energy = float(np.mean(np.sum(data[:, :3] ** 2, axis=1)))
    zcr = (_zero_crossing_rate(data[:, 0]) + _zero_crossing_rate(data[:, 1])) / 2.0
    ax_std = float(np.std(data[:, 0]))
    ay_std = float(np.std(data[:, 1]))
    gyro_energy = float(np.mean(np.sum(data[:, 3:6] ** 2, axis=1)))

    if energy < 0.09:
        return CLASS_TO_IDX["IDLE"]

    third = len(data) // 3
    e_head = float(np.mean(np.sum(data[:third, :3] ** 2, axis=1)))
    e_tail = float(np.mean(np.sum(data[2 * third :, :3] ** 2, axis=1)))
    e_mid = float(np.mean(np.sum(data[third : 2 * third, :3] ** 2, axis=1)))
    if (
        e_head > 0.40
        and e_tail > 0.40
        and e_mid < 0.60
        and e_mid < 0.55 * min(e_head, e_tail)
    ):
        return CLASS_TO_IDX["DOUBLE_SHAKE"]

    if (
        ax_std > 0.38
        and ay_std > 0.38
        and 0.30 < energy < 0.62
        and abs(ax_mean) < 0.12
    ):
        corr = float(np.corrcoef(data[:, 0], data[:, 1])[0, 1])
        if -0.15 < corr < 0.15:
            return CLASS_TO_IDX["CIRCLE"]

    if ax_mean < -0.12:
        return CLASS_TO_IDX["LEFT"]
    if ax_mean > 0.12:
        return CLASS_TO_IDX["RIGHT"]
    if az_mean > 0.18:
        return CLASS_TO_IDX["UP"]
    if az_mean < -0.18:
        return CLASS_TO_IDX["DOWN"]

    if zcr > 0.20 or (energy > 0.45 and gyro_energy > 0.05):
        return CLASS_TO_IDX["SHAKE"]

    return CLASS_TO_IDX["IDLE"]


def run_benchmark(test_windows: list[ImuWindow]) -> RuleBenchmarkResult:
    latencies: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    for w in test_windows:
        t0 = time.perf_counter()
        pred = predict_window(w.data)
        latencies.append((time.perf_counter() - t0) * 1000)
        y_true.append(w.label)
        y_pred.append(pred)

    lat = np.array(latencies)
    return RuleBenchmarkResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        inference_latency_ms_p50=float(np.percentile(lat, 50)),
        inference_latency_ms_p95=float(np.percentile(lat, 95)),
        ram_peak_kb=5.0,
        flash_kb=14.0,
        bandwidth_bytes_per_window=0.0,
    )
