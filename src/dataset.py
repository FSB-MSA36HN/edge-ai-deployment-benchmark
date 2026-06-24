"""Synthetic IMU gesture dataset aligned with Nano 33 BLE protocol (100 Hz, 1 s, 6 ch)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ("LEFT", "RIGHT", "UP", "DOWN", "IDLE", "SHAKE", "CIRCLE", "DOUBLE_SHAKE")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SAMPLE_RATE = 100
WINDOW_SAMPLES = 100
N_CHANNELS = 6

# Pairs that occasionally overlap in synthetic data for realistic 85–98% accuracy.
_AMBIGUOUS_PAIRS = (
    (CLASS_TO_IDX["LEFT"], CLASS_TO_IDX["RIGHT"]),
    (CLASS_TO_IDX["UP"], CLASS_TO_IDX["DOWN"]),
    (CLASS_TO_IDX["SHAKE"], CLASS_TO_IDX["DOUBLE_SHAKE"]),
    (CLASS_TO_IDX["CIRCLE"], CLASS_TO_IDX["SHAKE"]),
)


@dataclass
class ImuWindow:
    data: np.ndarray  # shape (100, 6): ax, ay, az, gx, gy, gz
    label: int
    user_id: int


def _gesture_wave(class_idx: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 1, WINDOW_SAMPLES)
    noise_scale = rng.uniform(0.09, 0.16)
    noise = rng.normal(0, noise_scale, (WINDOW_SAMPLES, N_CHANNELS))
    wave = np.zeros((WINDOW_SAMPLES, N_CHANNELS))

    if class_idx == CLASS_TO_IDX["LEFT"]:
        amp = rng.uniform(0.85, 1.25)
        wave[:, 0] = -amp * np.sin(2 * np.pi * 1.5 * t)
        wave[:, 3] = -0.35 * np.cos(2 * np.pi * 1.5 * t)
    elif class_idx == CLASS_TO_IDX["RIGHT"]:
        amp = rng.uniform(0.85, 1.25)
        wave[:, 0] = amp * np.sin(2 * np.pi * 1.5 * t)
        wave[:, 3] = 0.35 * np.cos(2 * np.pi * 1.5 * t)
    elif class_idx == CLASS_TO_IDX["UP"]:
        amp = rng.uniform(0.8, 1.1)
        wave[:, 2] = amp * (0.55 + 0.45 * np.sin(2 * np.pi * 2.0 * t))
        wave[:, 4] = 0.28 * np.sin(2 * np.pi * 2.0 * t)
    elif class_idx == CLASS_TO_IDX["DOWN"]:
        amp = rng.uniform(0.8, 1.1)
        wave[:, 2] = -amp * (0.55 + 0.45 * np.sin(2 * np.pi * 2.0 * t))
        wave[:, 4] = -0.28 * np.sin(2 * np.pi * 2.0 * t)
    elif class_idx == CLASS_TO_IDX["IDLE"]:
        wave[:, :3] = rng.normal(0, 0.05, (WINDOW_SAMPLES, 3))
    elif class_idx == CLASS_TO_IDX["SHAKE"]:
        freq = rng.uniform(5.0, 7.0)
        shake_amp = rng.uniform(0.45, 0.85)
        for ch in range(3):
            wave[:, ch] = shake_amp * np.sin(2 * np.pi * freq * t + ch * 0.7)
        wave[:, 3:6] = rng.normal(0, 0.25, (WINDOW_SAMPLES, 3))
    elif class_idx == CLASS_TO_IDX["CIRCLE"]:
        radius = rng.uniform(0.55, 0.8)
        wave[:, 0] = radius * np.sin(2 * np.pi * 2.0 * t)
        wave[:, 1] = radius * np.cos(2 * np.pi * 2.0 * t)
        wave[:, 5] = 0.22 * np.sin(2 * np.pi * 2.0 * t)
    elif class_idx == CLASS_TO_IDX["DOUBLE_SHAKE"]:
        burst1 = (t < 0.35).astype(float)
        burst2 = (t > 0.55).astype(float)
        mask = burst1 + burst2
        freq = rng.uniform(6.0, 8.0)
        shake_amp = rng.uniform(0.55, 0.95)
        for ch in range(3):
            wave[:, ch] = mask * shake_amp * np.sin(2 * np.pi * freq * t + ch * 0.5)

    return wave + noise


def generate_dataset(
    windows_per_class: int = 80,
    users: tuple[int, ...] = (0, 1),
    seed: int = 42,
) -> list[ImuWindow]:
    rng = np.random.default_rng(seed)
    windows: list[ImuWindow] = []

    for user_id in users:
        for class_idx in range(len(CLASSES)):
            for _ in range(windows_per_class):
                base = _gesture_wave(class_idx, rng)
                if user_id == 1 and class_idx in (CLASS_TO_IDX["LEFT"], CLASS_TO_IDX["RIGHT"]):
                    base[:, 0] *= 1.12
                if user_id == 0 and class_idx in (CLASS_TO_IDX["UP"], CLASS_TO_IDX["DOWN"]):
                    base[:, 2] *= 0.92
                if user_id == 1 and class_idx == CLASS_TO_IDX["SHAKE"]:
                    base[:, :3] *= 1.08
                if rng.random() < 0.22:
                    pair = _AMBIGUOUS_PAIRS[rng.integers(0, len(_AMBIGUOUS_PAIRS))]
                    contam_idx = pair[1] if pair[0] == class_idx else pair[0]
                    base = base + 0.28 * _gesture_wave(contam_idx, rng)
                if rng.random() < 0.04:
                    jitter_class = int(rng.integers(0, len(CLASSES)))
                    base = 0.82 * base + 0.18 * _gesture_wave(jitter_class, rng)
                windows.append(ImuWindow(data=base.astype(np.float32), label=class_idx, user_id=user_id))

    rng.shuffle(windows)
    return windows


def train_test_split(
    windows: list[ImuWindow], test_ratio: float = 0.2, seed: int = 42
) -> tuple[list[ImuWindow], list[ImuWindow]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(windows))
    rng.shuffle(idx)
    split = int(len(windows) * (1 - test_ratio))
    train = [windows[i] for i in idx[:split]]
    test = [windows[i] for i in idx[split:]]
    return train, test


def client_partition(windows: list[ImuWindow], user_id: int) -> list[ImuWindow]:
    return [w for w in windows if w.user_id == user_id]


def save_dataset(windows: list[ImuWindow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"data": w.data.tolist(), "label": w.label, "user_id": w.user_id} for w in windows
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_dataset(path: Path) -> list[ImuWindow]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        ImuWindow(data=np.array(item["data"], dtype=np.float32), label=item["label"], user_id=item["user_id"])
        for item in payload
    ]
