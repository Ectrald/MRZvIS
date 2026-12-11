from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEQUENCE_NAMES: tuple[str, ...] = (
    "geom_decay",
    "harmonic",
    "periodic",
    "aperiodic",
    "arithmetic",
    "squares",
    "fibonacci",
    "geom_grow",
    "bell",
    "factorial",
)

SEQUENCE_LABELS_RU: dict[str, str] = {
    "geom_decay": "Убыв. геом. (2^-n)",
    "harmonic": "Гармоническая (1/n)",
    "periodic": "Периодическая (1,0,-1,0)",
    "aperiodic": "Апериод. импульсы",
    "arithmetic": "Арифметическая (n)",
    "squares": "Квадраты (n^2)",
    "fibonacci": "Фибоначчи",
    "geom_grow": "Растущая геом. (2^n)",
    "bell": "Числа Белла",
    "factorial": "Факториал (n!)",
}


def generate_sequence(name: str, length: int = 16) -> np.ndarray:
    if length < 10:
        raise ValueError("Sequence length must be at least 10")
    if name == "geom_decay":
        return np.array([2.0 ** (-i) for i in range(length)], dtype=np.float64)
    if name == "harmonic":
        return np.array([1.0 / (i + 1) for i in range(length)], dtype=np.float64)
    if name == "periodic":
        cycle = (1.0, 0.0, -1.0, 0.0)
        return np.array([cycle[i % 4] for i in range(length)], dtype=np.float64)
    if name == "aperiodic":
        values: list[float] = []
        zeros_gap = 1
        while len(values) < length:
            values.append(1.0)
            values.extend([0.0] * zeros_gap)
            zeros_gap += 1
        return np.array(values[:length], dtype=np.float64)
    if name == "arithmetic":
        return np.array([float(i + 1) for i in range(length)], dtype=np.float64)
    if name == "squares":
        return np.array([float((i + 1) ** 2) for i in range(length)], dtype=np.float64)
    if name == "fibonacci":
        fib = [1.0, 2.0]
        while len(fib) < length:
            fib.append(fib[-1] + fib[-2])
        return np.array(fib[:length], dtype=np.float64)
    if name == "geom_grow":
        return np.array([float(2**i) for i in range(length)], dtype=np.float64)
    if name == "bell":
        triangle: list[list[int]] = [[1]]
        for idx in range(1, length + 1):
            row = [triangle[-1][-1]]
            for j in range(idx):
                row.append(row[-1] + triangle[-1][j])
            triangle.append(row)
        return np.array([float(triangle[i][0]) for i in range(1, length + 1)], dtype=np.float64)
    if name == "factorial":
        fac = [1.0]
        for idx in range(2, length + 1):
            fac.append(fac[-1] * float(idx))
        return np.array(fac[:length], dtype=np.float64)
    raise ValueError(f"Unknown sequence name: {name!r}")


def get_all_sequences(length: int = 16) -> dict[str, np.ndarray]:
    return {name: generate_sequence(name, length=length) for name in SEQUENCE_NAMES}


@dataclass
class SequenceScaler:
    mode: str = "minmax"
    low: float = 0.1
    high: float = 0.9
    src_min: float = 0.0
    src_max: float = 1.0

    def _pre(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.mode == "log_minmax":
            return np.sign(arr) * np.log1p(np.abs(arr))
        return arr

    def _inv_pre(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.mode == "log_minmax":
            clipped = np.clip(arr, -50.0, 50.0)
            return np.sign(clipped) * np.expm1(np.abs(clipped))
        return arr

    def fit(self, values: np.ndarray) -> SequenceScaler:
        if self.mode not in {"minmax", "log_minmax", "identity"}:
            raise ValueError(f"Unsupported scaler mode: {self.mode!r}")
        transformed = self._pre(values)
        self.src_min = float(np.min(transformed))
        self.src_max = float(np.max(transformed))
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.mode == "identity":
            return arr.copy()
        transformed = self._pre(arr)
        span = self.src_max - self.src_min
        if span < 1e-12:
            return np.full_like(transformed, 0.5 * (self.low + self.high))
        return self.low + (self.high - self.low) * (transformed - self.src_min) / span

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.mode == "identity":
            return arr.copy()
        span = self.src_max - self.src_min
        if span < 1e-12:
            unscaled = np.full_like(arr, self.src_min)
        else:
            unscaled = self.src_min + (arr - self.low) * span / (self.high - self.low)
        return self._inv_pre(unscaled)

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)


def build_sliding_windows(
    values: np.ndarray,
    window_size: int,
    output_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Input sequence must be 1D")
    if window_size <= 0 or output_size <= 0:
        raise ValueError("Window size and output size must be positive")
    sample_count = arr.shape[0] - window_size - output_size + 1
    if sample_count <= 0:
        raise ValueError(
            f"Sequence length {arr.shape[0]} too short for window={window_size}, out={output_size}"
        )
    x_windows = np.empty((sample_count, window_size), dtype=np.float64)
    y_targets = np.empty((sample_count, output_size), dtype=np.float64)
    for idx in range(sample_count):
        x_windows[idx] = arr[idx : idx + window_size]
        y_targets[idx] = arr[idx + window_size : idx + window_size + output_size]
    return x_windows, y_targets


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(diff * diff))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(compute_mse(y_true, y_pred)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
    return float(np.mean(diff))


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(a) + np.abs(b)
    ratio = np.where(denom > 1e-12, 2.0 * np.abs(a - b) / denom, 0.0)
    return float(100.0 * np.mean(ratio))


def compute_nrmse(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    scale_span: float = 0.8,
) -> float:
    return float(100.0 * compute_rmse(y_true_scaled, y_pred_scaled) / scale_span)
