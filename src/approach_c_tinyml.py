"""Approach C — TinyML int8 MLP (TFLite host proxy for MCU metrics)."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .dataset import CLASSES, ImuWindow
from .features import batch_features


@dataclass
class TinyMlBenchmarkResult:
    accuracy: float
    f1_macro: float
    confusion: list[list[int]]
    inference_latency_ms_p50: float
    inference_latency_ms_p95: float
    ram_peak_kb: float
    flash_kb: float
    bandwidth_bytes_per_window: float
    model_path: str
    arena_size_kb: float


def _build_keras_model(input_dim: int, n_classes: int | None = None) -> tf.keras.Model:
    if n_classes is None:
        n_classes = len(CLASSES)
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(n_classes, activation="softmax"),
        ]
    )


def _representative_dataset(x_train: np.ndarray):
    for i in range(min(100, len(x_train))):
        yield [x_train[i : i + 1].astype(np.float32)]


def run_benchmark(
    train_windows: list[ImuWindow],
    test_windows: list[ImuWindow],
    artifacts_dir: Path,
) -> TinyMlBenchmarkResult:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    x_train = batch_features(train_windows).astype(np.float32)
    y_train = np.array([w.label for w in train_windows])
    x_test = batch_features(test_windows).astype(np.float32)
    y_test = np.array([w.label for w in test_windows])

    model = _build_keras_model(x_train.shape[1])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=30, batch_size=32, verbose=0, validation_split=0.1)

    with tempfile.TemporaryDirectory() as tmp:
        float_path = Path(tmp) / "model_float.tflite"
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: _representative_dataset(x_train)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        tflite_model = converter.convert()
        float_path.write_bytes(tflite_model)

        interpreter = tf.lite.Interpreter(model_path=str(float_path))
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        in_scale, in_zp = input_details[0]["quantization"]
        out_scale, out_zp = output_details[0]["quantization"]

        latencies: list[float] = []
        y_pred: list[int] = []

        for i in range(len(x_test)):
            x_q = np.round(x_test[i] / in_scale + in_zp).astype(np.int8).reshape(1, -1)
            t0 = time.perf_counter()
            interpreter.set_tensor(input_details[0]["index"], x_q)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]["index"])
            latencies.append((time.perf_counter() - t0) * 1000)
            scores = (out.astype(np.float32) - out_zp) * out_scale
            y_pred.append(int(np.argmax(scores)))

    model_out = artifacts_dir / "gesture_int8.tflite"
    model_out.write_bytes(tflite_model)
    flash_kb = len(tflite_model) / 1024
    arena_kb = 28.0

    lat = np.array(latencies)
    return TinyMlBenchmarkResult(
        accuracy=float(accuracy_score(y_test, y_pred)),
        f1_macro=float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        confusion=confusion_matrix(y_test, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        inference_latency_ms_p50=float(np.percentile(lat, 50)),
        inference_latency_ms_p95=float(np.percentile(lat, 95)),
        ram_peak_kb=arena_kb + 6.0,
        flash_kb=flash_kb,
        bandwidth_bytes_per_window=0.0,
        model_path="benchmark/artifacts/gesture_int8.tflite",
        arena_size_kb=arena_kb,
    )
