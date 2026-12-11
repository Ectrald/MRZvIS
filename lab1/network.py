from __future__ import annotations

import math
import random
from manual_math import (
    compute_metrics,
    sse_vectors,
    transpose_matrix,
    update_matrix_scaled_outer_product,
    vector_matrix_multiply,
)


class LinearRecirculationNetwork:
    """Linear Recirculation Neural Network (Variant 13: Constant learning rate, unnormalized weights).

    Architecture:
        Input layer: n neurons (linear)
        Hidden layer: p neurons (linear)
        Output layer: n neurons (linear)

    Transformations:
        Y = X * W_f,  where X in R^(1 x n), W_f in R^(n x p) -> Y in R^(1 x p)
        XX = Y * W_b, where Y in R^(1 x p), W_b in R^(p x n) -> XX in R^(1 x n)

    Learning (Variant 13: Constant alpha, unnormalized weights):
        e = XX - X
        e_y = e * W_b^T
        W_b[j][i] -= alpha * Y[j] * e[i]
        W_f[i][j] -= alpha * X[i] * e_y[j]
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        learning_rate: float,
        seed: int = 13,
        use_numpy: bool = False,
    ) -> None:
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("Input and hidden layer sizes must be positive integers")
        if learning_rate <= 0.0:
            raise ValueError("Learning rate must be strictly positive")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.use_numpy = use_numpy

        # Deterministic pseudo-random initialization
        self.rng = random.Random(seed)

        # Initialize weight matrices with small random values
        # W_f: (n x p), W_b: (p x n)
        limit = 1.0 / math.sqrt(max(input_size, hidden_size))
        self.weight_forward: list[list[float]] = [
            [(self.rng.uniform(-1.0, 1.0) * limit * 0.5) for _ in range(hidden_size)]
            for _ in range(input_size)
        ]
        self.weight_backward: list[list[float]] = [
            [(self.rng.uniform(-1.0, 1.0) * limit * 0.5) for _ in range(input_size)]
            for _ in range(hidden_size)
        ]

    def encode(self, vector: list[float]) -> list[float]:
        """Encodes an n-dimensional vector into a p-dimensional hidden representation Y = X * W_f."""
        if len(vector) != self.input_size:
            raise ValueError(
                f"Input vector size {len(vector)} does not match network input size {self.input_size}"
            )
        return vector_matrix_multiply(vector, self.weight_forward)

    def decode(self, hidden: list[float]) -> list[float]:
        """Decodes a p-dimensional hidden representation into an n-dimensional output XX = Y * W_b."""
        if len(hidden) != self.hidden_size:
            raise ValueError(
                f"Hidden vector size {len(hidden)} does not match network hidden size {self.hidden_size}"
            )
        return vector_matrix_multiply(hidden, self.weight_backward)

    def forward(self, vector: list[float]) -> tuple[list[float], list[float]]:
        """Full forward pass: returns (Y, XX)."""
        hidden = self.encode(vector)
        output = self.decode(hidden)
        return hidden, output

    def train_step_pure(
        self,
        target: list[float],
        recirculations: int = 1,
    ) -> float:
        """Executes one training step on a single example vector X using pure Python.
        Supports both single-pass gradient update (recirculations=1) and multi-pass recirculation.
        """
        current_input = target
        error_sse = 0.0

        for _ in range(recirculations):
            # 1. Forward propagation
            hidden = vector_matrix_multiply(current_input, self.weight_forward)
            output = vector_matrix_multiply(hidden, self.weight_backward)

            # 2. Compute output error e = XX - target
            e_output = [output[i] - target[i] for i in range(self.input_size)]
            error_sse = 0.5 * sum(val * val for val in e_output)

            # 3. Backpropagate error to hidden layer: e_hidden = e_output * W_b^T
            # (Length p)
            e_hidden = [0.0] * self.hidden_size
            for j in range(self.hidden_size):
                wb_row = self.weight_backward[j]
                val = 0.0
                for i in range(self.input_size):
                    val += wb_row[i] * e_output[i]
                e_hidden[j] = val

            # 4. Weight update with constant learning rate alpha (unnormalized weights)
            # W_b[j][i] -= alpha * Y[j] * e_output[i]
            update_matrix_scaled_outer_product(
                self.weight_backward,
                left=hidden,
                right=e_output,
                factor=-self.learning_rate,
            )

            # W_f[i][j] -= alpha * X[i] * e_hidden[j]
            update_matrix_scaled_outer_product(
                self.weight_forward,
                left=current_input,
                right=e_hidden,
                factor=-self.learning_rate,
            )

            current_input = output

        return error_sse

    def train(
        self,
        examples: list[list[float]],
        max_epochs: int,
        target_error: float | None = None,
        recirculations: int = 1,
        shuffle: bool = False,
    ) -> dict[str, object]:
        """Trains the network over the dataset of Q vectors.
        Stops when total epoch SSE <= target_error or when max_epochs is reached.
        """
        if max_epochs <= 0:
            raise ValueError("max_epochs must be positive")

        indices = list(range(len(examples)))
        history_sse: list[float] = []
        history_rmse: list[float] = []
        history_psnr: list[float] = []

        reached_target = False
        final_epoch = 0

        for epoch in range(1, max_epochs + 1):
            if shuffle:
                self.rng.shuffle(indices)

            for idx in indices:
                self.train_step_pure(examples[idx], recirculations=recirculations)

            # Evaluate full epoch error
            epoch_preds: list[list[float]] = []
            for ex in examples:
                _, pred = self.forward(ex)
                epoch_preds.append(pred)

            metrics = compute_metrics(epoch_preds, examples)
            total_sse = metrics["sse"]
            rmse_val = metrics["rmse"]
            psnr_val = metrics["psnr"]

            history_sse.append(total_sse)
            history_rmse.append(rmse_val)
            history_psnr.append(psnr_val)
            final_epoch = epoch

            if target_error is not None and total_sse <= target_error:
                reached_target = True
                break

        return {
            "epochs": final_epoch,
            "reached_target": reached_target,
            "final_sse": history_sse[-1] if history_sse else 0.0,
            "final_rmse": history_rmse[-1] if history_rmse else 0.0,
            "final_psnr": history_psnr[-1] if history_psnr else 0.0,
            "history_sse": history_sse,
            "history_rmse": history_rmse,
            "history_psnr": history_psnr,
        }

    def predict_all(
        self,
        examples: list[list[float]],
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Runs forward inference on all examples, returning (compressed_Y, reconstructed_XX)."""
        compressed = []
        reconstructed = []
        for ex in examples:
            y, xx = self.forward(ex)
            compressed.append(y)
            reconstructed.append(xx)
        return compressed, reconstructed


class NumpyRecirculationNetwork:
    """Vectorized NumPy implementation for acceleration in high-volume parameter studies."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        learning_rate: float,
        seed: int = 13,
    ) -> None:
        import numpy as np

        self.np = np
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.seed = seed

        rng = np.random.default_rng(seed)
        limit = 1.0 / math.sqrt(max(input_size, hidden_size))
        self.W_f = rng.uniform(-limit * 0.5, limit * 0.5, (input_size, hidden_size)).astype(
            np.float64
        )
        self.W_b = rng.uniform(-limit * 0.5, limit * 0.5, (hidden_size, input_size)).astype(
            np.float64
        )

    def encode(self, X):
        return self.np.dot(X, self.W_f)

    def decode(self, Y):
        return self.np.dot(Y, self.W_b)

    def forward(self, X):
        Y = self.encode(X)
        XX = self.decode(Y)
        return Y, XX

    def train_epoch(self, X):
        # Online stochastic update over samples
        n_samples = X.shape[0]
        for i in range(n_samples):
            x = X[i:i + 1]  # shape (1, n)
            y = self.np.dot(x, self.W_f)  # shape (1, p)
            xx = self.np.dot(y, self.W_b)  # shape (1, n)
            e = xx - x  # shape (1, n)
            e_y = self.np.dot(e, self.W_b.T)  # shape (1, p)

            # Updates
            self.W_b -= self.learning_rate * self.np.dot(y.T, e)
            self.W_f -= self.learning_rate * self.np.dot(x.T, e_y)

    def train(
        self,
        examples: list[list[float]],
        max_epochs: int,
        target_error: float | None = None,
    ) -> dict[str, object]:
        np = self.np
        X = np.array(examples, dtype=np.float64)
        n_elements = X.size

        history_sse = []
        history_rmse = []
        history_psnr = []
        reached_target = False
        final_epoch = 0

        for epoch in range(1, max_epochs + 1):
            self.train_epoch(X)

            # Evaluate
            XX = self.decode(self.encode(X))
            diff = XX - X
            sse = 0.5 * np.sum(diff * diff)
            mse = np.sum(diff * diff) / n_elements
            rmse = math.sqrt(mse)
            psnr = 20.0 * math.log10(2.0 / rmse) if rmse > 1e-12 else 99.99

            history_sse.append(float(sse))
            history_rmse.append(float(rmse))
            history_psnr.append(float(psnr))
            final_epoch = epoch

            if target_error is not None and sse <= target_error:
                reached_target = True
                break

        return {
            "epochs": final_epoch,
            "reached_target": reached_target,
            "final_sse": history_sse[-1] if history_sse else 0.0,
            "final_rmse": history_rmse[-1] if history_rmse else 0.0,
            "final_psnr": history_psnr[-1] if history_psnr else 0.0,
            "history_sse": history_sse,
            "history_rmse": history_rmse,
            "history_psnr": history_psnr,
        }

    def predict_all(
        self,
        examples: list[list[float]],
    ) -> tuple[list[list[float]], list[list[float]]]:
        X = self.np.array(examples, dtype=self.np.float64)
        Y, XX = self.forward(X)
        return Y.tolist(), XX.tolist()
