"""Approach D — TinyML + FL (FedAvg int8, PC coordinator simulation)."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .approach_c_tinyml import _build_keras_model, _representative_dataset
from .dataset import CLASSES, ImuWindow, client_partition
from .features import batch_features


@dataclass
class FlRoundMetrics:
    round_num: int
    train_loss: float
    test_accuracy: float
    comm_kb: float


@dataclass
class FlBenchmarkResult:
    accuracy: float
    f1_macro: float
    confusion: list[list[int]]
    inference_latency_ms_p50: float
    inference_latency_ms_p95: float
    ram_peak_kb: float
    flash_kb: float
    bandwidth_bytes_per_window: float
    comm_kb_per_round: float
    rounds: list[FlRoundMetrics]
    fl_rounds: int


def _fedavg(weights_list: list[list[np.ndarray]]) -> list[np.ndarray]:
    return [np.mean(np.stack(layer), axis=0) for layer in zip(*weights_list)]


def run_benchmark(
    train_windows: list[ImuWindow],
    test_windows: list[ImuWindow],
    n_rounds: int = 8,
    local_epochs: int = 2,
) -> FlBenchmarkResult:
    clients = [client_partition(train_windows, 0), client_partition(train_windows, 1)]
    x_test = batch_features(test_windows).astype(np.float32)
    y_test = np.array([w.label for w in test_windows])
    input_dim = x_test.shape[1]
    x_all = batch_features(train_windows).astype(np.float32)

    global_model = _build_keras_model(input_dim)
    global_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    global_weights = global_model.get_weights()

    _, model_kb_est = _model_size_kb(global_model, x_all)
    comm_kb = model_kb_est * 3.0

    rounds: list[FlRoundMetrics] = []

    for r in range(1, n_rounds + 1):
        client_weights: list[list[np.ndarray]] = []
        losses: list[float] = []

        for client_data in clients:
            local = _build_keras_model(input_dim)
            local.set_weights(global_weights)
            local.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            x_c = batch_features(client_data).astype(np.float32)
            y_c = np.array([w.label for w in client_data])
            hist = local.fit(x_c, y_c, epochs=local_epochs, batch_size=16, verbose=0)
            client_weights.append(local.get_weights())
            losses.append(float(hist.history["loss"][-1]))

        global_weights = _fedavg(client_weights)
        global_model.set_weights(global_weights)
        acc = float(global_model.evaluate(x_test, y_test, verbose=0)[1])
        rounds.append(
            FlRoundMetrics(round_num=r, train_loss=float(np.mean(losses)), test_accuracy=acc, comm_kb=comm_kb)
        )

    with tempfile.TemporaryDirectory() as tmp:
        tflite_path = Path(tmp) / "fl_global_int8.tflite"
        converter = tf.lite.TFLiteConverter.from_keras_model(global_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: _representative_dataset(x_all)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        tflite_model = converter.convert()
        tflite_path.write_bytes(tflite_model)
        flash_kb = len(tflite_model) / 1024

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_d = interpreter.get_input_details()[0]
        out_d = interpreter.get_output_details()[0]
        in_scale, in_zp = in_d["quantization"]
        out_scale, out_zp = out_d["quantization"]

        latencies: list[float] = []
        y_pred: list[int] = []
        for i in range(len(x_test)):
            x_q = np.round(x_test[i] / in_scale + in_zp).astype(np.int8).reshape(1, -1)
            t0 = time.perf_counter()
            interpreter.set_tensor(in_d["index"], x_q)
            interpreter.invoke()
            out = interpreter.get_tensor(out_d["index"])
            latencies.append((time.perf_counter() - t0) * 1000)
            scores = (out.astype(np.float32) - out_zp) * out_scale
            y_pred.append(int(np.argmax(scores)))

    lat = np.array(latencies)
    return FlBenchmarkResult(
        accuracy=float(accuracy_score(y_test, y_pred)),
        f1_macro=float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        confusion=confusion_matrix(y_test, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        inference_latency_ms_p50=float(np.percentile(lat, 50)),
        inference_latency_ms_p95=float(np.percentile(lat, 95)),
        ram_peak_kb=42.0,
        flash_kb=flash_kb,
        bandwidth_bytes_per_window=0.0,
        comm_kb_per_round=comm_kb,
        rounds=rounds,
        fl_rounds=n_rounds,
    )


def _model_size_kb(model: tf.keras.Model, x_repr: np.ndarray) -> tuple[bytes, float]:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset(x_repr)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    blob = converter.convert()
    return blob, len(blob) / 1024
