from __future__ import annotations

from manual_math import clamp


def normalize_pixel_value(value: float, c_max: float = 255.0) -> float:
    """c = (2 * C / Cmax) - 1, range [-1, 1]."""
    return (2.0 * float(value)) / c_max - 1.0


def denormalize_pixel_value(value: float, c_max: float = 255.0) -> int:
    """C = round(Cmax * (min(1, max(-1, XX)) + 1) / 2)."""
    clamped = clamp(value, -1.0, 1.0)
    reconstructed = (clamped + 1.0) * c_max / 2.0
    return max(0, min(255, int(round(reconstructed))))


def compute_compression_ratio(q: int, n: int, p: int) -> float:
    """Calculates compression ratio Z(Q, n, p) = (Q * n) / (2 + (n + Q) * p)."""
    denominator = 2.0 + float(n + q) * float(p)
    if denominator <= 0.0:
        return 0.0
    return (float(q) * float(n)) / denominator


def get_max_hidden_size_for_compression(q: int, n: int) -> int:
    """Calculates theoretical threshold p_max such that Z(Q, n, p) > 1.
    p < (Q * n - 2) / (Q + n)."""
    limit = (q * n - 2) / (q + n)
    return max(1, int(limit))


def create_training_blocks(
    pixels: list[list[list[int]]],
    block_r: int,
    block_m: int,
    step_r: int | None = None,
    step_m: int | None = None,
) -> tuple[list[list[float]], list[dict[str, int]], int, int]:
    """Splits an image of size (height x width x num_channels) into Q rectangular blocks
    of size (block_r x block_m).

    Returns:
        vectors: list of Q normalized vectors of length n = block_r * block_m * num_channels.
        metadata: list of dicts with top, left, r, m coordinates.
        q: number of blocks Q.
        n: vector dimension n.
    """
    if block_r <= 0 or block_m <= 0:
        raise ValueError("Block dimensions (r, m) must be strictly positive")
    if not pixels or not pixels[0]:
        raise ValueError("Cannot extract blocks from an empty image")

    height = len(pixels)
    width = len(pixels[0])
    num_channels = len(pixels[0][0])  # typically 3 for RGB

    if block_r > height or block_m > width:
        raise ValueError(
            f"Block size ({block_r}x{block_m}) exceeds image size ({height}x{width})"
        )

    stride_r = step_r if step_r is not None and step_r > 0 else block_r
    stride_m = step_m if step_m is not None and step_m > 0 else block_m

    n = block_r * block_m * num_channels
    vectors: list[list[float]] = []
    metadata: list[dict[str, int]] = []

    # Generate grid coordinates ensuring full image coverage
    row_starts = list(range(0, height - block_r + 1, stride_r))
    if not row_starts or row_starts[-1] + block_r < height:
        row_starts.append(height - block_r)

    col_starts = list(range(0, width - block_m + 1, stride_m))
    if not col_starts or col_starts[-1] + block_m < width:
        col_starts.append(width - block_m)

    for top in row_starts:
        for left in col_starts:
            vector = [0.0] * n
            # According to formula: X(k)[q + |S| * (j + m * i)] = c(k)[q][i][j]
            for i in range(block_r):
                for j in range(block_m):
                    pixel_channels = pixels[top + i][left + j]
                    for q in range(num_channels):
                        idx = q + num_channels * (j + block_m * i)
                        vector[idx] = normalize_pixel_value(pixel_channels[q])

            vectors.append(vector)
            metadata.append({
                "top": top,
                "left": left,
                "r": block_r,
                "m": block_m,
            })

    q = len(vectors)
    return vectors, metadata, q, n


def reconstruct_image_from_blocks(
    vectors: list[list[float]],
    metadata: list[dict[str, int]],
    image_height: int,
    image_width: int,
    num_channels: int = 3,
) -> list[list[list[int]]]:
    """Reconstructs the original image from decoded vectors XX(k).
    Handles potential overlapping blocks by averaging channel values."""
    if len(vectors) != len(metadata):
        raise ValueError("Vectors and metadata list lengths must match")

    # Accumulator buffers for pixel sums and counts (to handle overlaps smoothly)
    sum_buffer = [
        [[0.0 for _ in range(num_channels)] for _ in range(image_width)]
        for _ in range(image_height)
    ]
    count_buffer = [
        [0 for _ in range(image_width)]
        for _ in range(image_height)
    ]

    for vector, meta in zip(vectors, metadata):
        top = meta["top"]
        left = meta["left"]
        block_r = meta["r"]
        block_m = meta["m"]

        for i in range(block_r):
            row = top + i
            for j in range(block_m):
                col = left + j
                count_buffer[row][col] += 1
                for q in range(num_channels):
                    idx = q + num_channels * (j + block_m * i)
                    sum_buffer[row][col][q] += vector[idx]

    # Build final integer pixel matrix with denormalization
    output_image: list[list[list[int]]] = [
        [[0 for _ in range(num_channels)] for _ in range(image_width)]
        for _ in range(image_height)
    ]

    for row in range(image_height):
        for col in range(image_width):
            cnt = max(1, count_buffer[row][col])
            for q in range(num_channels):
                avg_val = sum_buffer[row][col][q] / cnt
                output_image[row][col][q] = denormalize_pixel_value(avg_val)

    return output_image
