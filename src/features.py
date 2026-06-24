"""Feature extraction — matches host training + MCU-friendly stats."""

from __future__ import annotations

import numpy as np

from .dataset import ImuWindow, N_CHANNELS, WINDOW_SAMPLES


def window_to_features(window: ImuWindow | np.ndarray) -> np.ndarray:
    data = window.data if isinstance(window, ImuWindow) else window
    feats: list[float] = []
    for ch in range(N_CHANNELS):
        series = data[:, ch]
        feats.extend(
            [
                float(np.mean(series)),
                float(np.std(series)),
                float(np.min(series)),
                float(np.max(series)),
                float(np.ptp(series)),
            ]
        )
    energy = float(np.sum(data[:, :3] ** 2) / WINDOW_SAMPLES)
    feats.append(energy)
    return np.array(feats, dtype=np.float32)


def batch_features(windows: list[ImuWindow]) -> np.ndarray:
    return np.stack([window_to_features(w) for w in windows])
