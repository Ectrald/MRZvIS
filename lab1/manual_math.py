from __future__ import annotations
import math


def add_vectors(left: list[float], right: list[float]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same length")
    return [left[index] + right[index] for index in range(len(left))]


def subtract_vectors(left: list[float], right: list[float]) -> list[float]:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same length")
    return [left[index] - right[index] for index in range(len(left))]


def scale_vector(vector: list[float], factor: float) -> list[float]:
    return [value * factor for value in vector]


def dot_product(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same length")
    result = 0.0
    for index in range(len(left)):
        result += left[index] * right[index]
    return result


def matrix_vector_multiply(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Computes y = M * v, where M is (R x C) and v is length C. Result is length R."""
    result = []
    for row in matrix:
        if len(row) != len(vector):
            raise ValueError("Matrix columns do not match vector length")
        value = 0.0
        for column in range(len(vector)):
            value += row[column] * vector[column]
        result.append(value)
    return result


def vector_matrix_multiply(vector: list[float], matrix: list[list[float]]) -> list[float]:
    """Computes y = v * M, where v is length R and M is (R x C). Result is length C."""
    if not matrix:
        return []
    rows = len(matrix)
    cols = len(matrix[0])
    if len(vector) != rows:
        raise ValueError("Vector length does not match matrix row count")
    result = [0.0] * cols
    for r in range(rows):
        v = vector[r]
        row = matrix[r]
        for c in range(cols):
            result[c] += v * row[c]
    return result


def transpose_matrix(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix:
        return []
    row_length = len(matrix[0])
    if any(len(row) != row_length for row in matrix):
        raise ValueError("Matrix must be rectangular")
    return [
        [matrix[row][column] for row in range(len(matrix))]
        for column in range(row_length)
    ]


def outer_product(left: list[float], right: list[float]) -> list[list[float]]:
    return [
        [left[row] * right[column] for column in range(len(right))]
        for row in range(len(left))
    ]


def add_matrix_scaled(
    matrix: list[list[float]],
    update: list[list[float]],
    factor: float,
) -> list[list[float]]:
    if len(matrix) != len(update) or any(
        len(matrix[row]) != len(update[row]) for row in range(len(matrix))
    ):
        raise ValueError("Matrix dimensions do not match")
    result = []
    for row in range(len(matrix)):
        result.append([
            matrix[row][column] + factor * update[row][column]
            for column in range(len(matrix[row]))
        ])
    return result


def update_matrix_scaled_outer_product(
    matrix: list[list[float]],
    left: list[float],
    right: list[float],
    factor: float,
) -> None:
    """In-place update: matrix[r][c] += factor * left[r] * right[c].
    Prevents large intermediate object allocations during training."""
    rows = len(left)
    cols = len(right)
    for r in range(rows):
        lr = left[r] * factor
        row = matrix[r]
        for c in range(cols):
            row[c] += lr * right[c]


def add_vector_scaled(
    vector: list[float],
    update: list[float],
    factor: float,
) -> list[float]:
    return [vector[index] + factor * update[index] for index in range(len(vector))]


def manual_mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot calculate mean of an empty list")
    result = 0.0
    for value in values:
        result += value
    return result / len(values)


def clamp(value: float, lower: float, upper: float) -> float:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def sse_vectors(pred: list[float], target: list[float]) -> float:
    """E = 0.5 * sum((pred_i - target_i)^2)."""
    diff_sq = 0.0
    for i in range(len(pred)):
        d = pred[i] - target[i]
        diff_sq += d * d
    return 0.5 * diff_sq


def compute_metrics(
    predictions: list[list[float]],
    targets: list[list[float]],
) -> dict[str, float]:
    """Computes SSE (half sum of squares), MSE, RMSE, and PSNR across all blocks."""
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have matching length")
    total_sse = 0.0
    total_sq_error = 0.0
    total_elements = 0
    for pred, target in zip(predictions, targets):
        for p, t in zip(pred, target):
            d = p - t
            total_sq_error += d * d
            total_elements += 1
    total_sse = 0.5 * total_sq_error
    mse = total_sq_error / total_elements if total_elements else 0.0
    rmse = math.sqrt(mse)
    # Since input is in [-1, 1], peak-to-peak dynamic range is 2.0 (or 255 in pixel space)
    psnr = 20.0 * math.log10(2.0 / rmse) if rmse > 1e-12 else 99.99
    return {
        "sse": total_sse,
        "mse": mse,
        "rmse": rmse,
        "psnr": psnr,
    }
