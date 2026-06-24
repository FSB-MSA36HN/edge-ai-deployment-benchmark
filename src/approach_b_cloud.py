"""Approach B — cloud ML (Flask mock + RTT/latency simulation)."""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass

import numpy as np
from flask import Flask, request
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from .dataset import CLASSES, ImuWindow, N_CHANNELS, WINDOW_SAMPLES
from .features import batch_features, window_to_features


@dataclass
class CloudBenchmarkResult:
    accuracy: float
    f1_macro: float
    confusion: list[list[int]]
    inference_latency_ms_p50: float
    inference_latency_ms_p95: float
    e2e_latency_ms_p50: float
    e2e_latency_ms_p95: float
    ram_peak_kb: float
    flash_kb: float
    bandwidth_bytes_per_window: float
    model_size_kb: float


def _pack_window(data: np.ndarray) -> bytes:
    return struct.pack(f"{WINDOW_SAMPLES * N_CHANNELS}f", *data.flatten())


class CloudServer:
    def __init__(self, model: MLPClassifier) -> None:
        self.model = model
        self.app = Flask(__name__)
        self.app.add_url_rule("/infer", view_func=self._infer, methods=["POST"])

    def _infer(self):
        raw = request.get_data()
        n = WINDOW_SAMPLES * N_CHANNELS
        floats = struct.unpack(f"{n}f", raw)
        arr = np.array(floats, dtype=np.float32).reshape(WINDOW_SAMPLES, N_CHANNELS)
        feat = window_to_features(arr).reshape(1, -1)
        pred = int(self.model.predict(feat)[0])
        return struct.pack("i", pred)


def run_benchmark(train_windows: list[ImuWindow], test_windows: list[ImuWindow]) -> CloudBenchmarkResult:
    x_train = batch_features(train_windows)
    y_train = np.array([w.label for w in train_windows])
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, alpha=0.01)
    model.fit(x_train, y_train)

    server = CloudServer(model)
    client = server.app.test_client()

    infer_lat: list[float] = []
    e2e_lat: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    total_bytes = 0

    # Simulated BLE/HTTP RTT overhead (ms) per window — align THA-1113 §3.3
    network_overhead_ms = 12.0

    for w in test_windows:
        payload = _pack_window(w.data)
        total_bytes += len(payload) + 4

        t0 = time.perf_counter()
        resp = client.post("/infer", data=payload)
        server_ms = (time.perf_counter() - t0) * 1000
        pred = struct.unpack("i", resp.data)[0]
        e2e = server_ms + network_overhead_ms
        e2e_lat.append(e2e)
        infer_lat.append(server_ms)

        y_true.append(w.label)
        y_pred.append(pred)

    return CloudBenchmarkResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        inference_latency_ms_p50=float(np.percentile(infer_lat, 50)),
        inference_latency_ms_p95=float(np.percentile(infer_lat, 95)),
        e2e_latency_ms_p50=float(np.percentile(e2e_lat, 50)),
        e2e_latency_ms_p95=float(np.percentile(e2e_lat, 95)),
        ram_peak_kb=8.0,
        flash_kb=0.0,
        bandwidth_bytes_per_window=total_bytes / max(len(test_windows), 1),
        model_size_kb=sum(coef.nbytes for coef in model.coefs_) / 1024 + 2,
    )
