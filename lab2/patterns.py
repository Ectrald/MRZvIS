from __future__ import annotations

import numpy as np

GLYPHS_7X7: dict[str, list[str]] = {
    "A": [
        "..###..",
        ".#...#.",
        "#.....#",
        "#######",
        "#.....#",
        "#.....#",
        "#.....#",
    ],
    "C": [
        "..####.",
        ".#....#",
        "#......",
        "#......",
        "#......",
        ".#....#",
        "..####.",
    ],
    "E": [
        "#######",
        "#......",
        "#......",
        "#####..",
        "#......",
        "#......",
        "#######",
    ],
    "F": [
        "#######",
        "#......",
        "#......",
        "#####..",
        "#......",
        "#......",
        "#......",
    ],
    "H": [
        "#.....#",
        "#.....#",
        "#.....#",
        "#######",
        "#.....#",
        "#.....#",
        "#.....#",
    ],
    "I": [
        ".#####.",
        "...#...",
        "...#...",
        "...#...",
        "...#...",
        "...#...",
        ".#####.",
    ],
    "L": [
        "#......",
        "#......",
        "#......",
        "#......",
        "#......",
        "#......",
        "#######",
    ],
    "O": [
        "..###..",
        ".#...#.",
        "#.....#",
        "#.....#",
        "#.....#",
        ".#...#.",
        "..###..",
    ],
    "P": [
        "######.",
        "#.....#",
        "#.....#",
        "######.",
        "#......",
        "#......",
        "#......",
    ],
    "T": [
        "#######",
        "...#...",
        "...#...",
        "...#...",
        "...#...",
        "...#...",
        "...#...",
    ],
    "X": [
        "#.....#",
        ".#...#.",
        "..#.#..",
        "...#...",
        "..#.#..",
        ".#...#.",
        "#.....#",
    ],
    "Z": [
        "#######",
        ".....#.",
        "....#..",
        "...#...",
        "..#....",
        ".#.....",
        "#######",
    ],
}


def glyph_to_vector(rows: list[str]) -> np.ndarray:
    mapping = {"#": 1.0, ".": -1.0, "0": 0.0, "?": 0.0}
    values: list[float] = []
    for row in rows:
        for ch in row:
            if ch not in mapping:
                raise ValueError(f"Unsupported glyph symbol: {ch!r}")
            values.append(mapping[ch])
    return np.array(values, dtype=np.float64)


def load_standard_patterns(names: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    selected = list(GLYPHS_7X7.keys()) if names is None else list(names)
    vectors = [glyph_to_vector(GLYPHS_7X7[name]) for name in selected]
    return selected, np.vstack(vectors)


def build_correlated_patterns(size: int = 49, seed: int = 13) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.choice([-1.0, 1.0], size=size)
    patterns = [base.copy()]
    labels = ["C0"]
    for idx in range(1, 7):
        variant = base.copy()
        flip_indices = rng.choice(size, size=max(3, size // 10), replace=False)
        variant[flip_indices] *= -1.0
        patterns.append(variant)
        labels.append(f"C{idx}")
    distinct = rng.choice([-1.0, 1.0], size=size)
    patterns.append(distinct)
    labels.append("D0")
    return labels, np.vstack(patterns)


def generate_random_patterns(
    count: int,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if count <= 0 or size <= 0:
        raise ValueError("Pattern count and size must be positive integers")
    if count > size:
        raise ValueError("Cannot generate more linearly independent patterns than size")
    accepted: list[np.ndarray] = []
    attempts = 0
    max_attempts = max(1000, count * 200)
    while len(accepted) < count and attempts < max_attempts:
        attempts += 1
        candidate = rng.choice([-1.0, 1.0], size=size)
        if any(np.array_equal(candidate, p) or np.array_equal(candidate, -p) for p in accepted):
            continue
        matrix = np.vstack([*accepted, candidate]) if accepted else candidate.reshape(1, -1)
        if np.linalg.matrix_rank(matrix) == len(accepted) + 1:
            accepted.append(candidate)
    if len(accepted) < count:
        raise RuntimeError("Failed to generate requested number of linearly independent patterns")
    return np.vstack(accepted)


def validate_bipolar_patterns(patterns: np.ndarray) -> np.ndarray:
    arr = np.asarray(patterns, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Patterns must be a non-empty 2D array")
    if not np.all((arr == 1.0) | (arr == -1.0)):
        raise ValueError("Reference patterns must contain only -1 and 1 values")
    return arr


def validate_query_vector(
    vector: np.ndarray,
    expected_size: int,
    allow_continuous: bool = False,
) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_size:
        raise ValueError(f"Query vector must be 1D of length {expected_size}")
    if allow_continuous:
        if np.any(arr < -1.0) or np.any(arr > 1.0):
            raise ValueError("Continuous query values must be within [-1, 1]")
    elif not np.all((arr == -1.0) | (arr == 0.0) | (arr == 1.0)):
        raise ValueError("Discrete noisy query must contain only -1, 0, or 1 values")
    return arr


def apply_flip_noise(
    pattern: np.ndarray,
    noise_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not 0.0 <= noise_ratio <= 1.0:
        raise ValueError("Noise ratio must lie in [0, 1]")
    noisy = np.asarray(pattern, dtype=np.float64).copy()
    num_flips = round(noise_ratio * noisy.size)
    if num_flips > 0:
        indices = rng.choice(noisy.size, size=num_flips, replace=False)
        noisy[indices] *= -1.0
    return noisy


def apply_erasure_noise(
    pattern: np.ndarray,
    erasure_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not 0.0 <= erasure_ratio <= 1.0:
        raise ValueError("Erasure ratio must lie in [0, 1]")
    noisy = np.asarray(pattern, dtype=np.float64).copy()
    num_erased = round(erasure_ratio * noisy.size)
    if num_erased > 0:
        indices = rng.choice(noisy.size, size=num_erased, replace=False)
        noisy[indices] = 0.0
    return noisy


def binarize_state(state: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(state, dtype=np.float64) >= 0.0, 1.0, -1.0)


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(np.asarray(a) != np.asarray(b)))


def classify_match(
    output_bipolar: np.ndarray,
    patterns: np.ndarray,
) -> tuple[int | None, str]:
    for idx in range(patterns.shape[0]):
        if np.array_equal(output_bipolar, patterns[idx]):
            return idx, "exact"
        if np.array_equal(output_bipolar, -patterns[idx]):
            return idx, "negative"
    return None, "spurious"


def format_pattern_grid(vector: np.ndarray, rows: int = 7, cols: int = 7) -> str:
    arr = np.asarray(vector, dtype=np.float64).reshape(rows, cols)
    lines: list[str] = []
    for row in arr:
        chars = ["#" if val > 0.0 else ("." if val < 0.0 else "0") for val in row]
        lines.append("".join(chars))
    return "\n".join(lines)
