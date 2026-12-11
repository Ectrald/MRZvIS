from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


def leaky_relu(x: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(x >= 0.0, x, alpha * x)


def leaky_relu_grad(x: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(x >= 0.0, 1.0, alpha)


@dataclass(frozen=True)
class TrainingResult:
    epochs: int
    final_mse: float
    final_rmse: float
    converged: bool
    mse_history: tuple[float, ...]
    final_elman_context: np.ndarray
    final_jordan_context: np.ndarray
    elapsed_seconds: float


@dataclass(frozen=True)
class ForecastResult:
    predictions: np.ndarray
    final_elman_context: np.ndarray
    final_jordan_context: np.ndarray


class JordanElmanNetwork:
    def __init__(
        self,
        window_size: int,
        hidden_size: int = 8,
        output_size: int = 1,
        elman_context_size: int | None = None,
        jordan_context_size: int | None = None,
        leaky_alpha: float = 0.05,
        linear_output: bool = False,
        reset_context_per_epoch: bool = True,
        jordan_decay: float = 0.0,
        seed: int = 13,
    ) -> None:
        if window_size <= 0:
            raise ValueError("Window size must be positive")
        if hidden_size <= 0:
            raise ValueError("Hidden size must be positive")
        if output_size <= 0:
            raise ValueError("Output size must be positive")
        if leaky_alpha <= 0.0:
            raise ValueError("Leaky ReLU alpha must be positive")
        if not 0.0 <= jordan_decay < 1.0:
            raise ValueError("Jordan decay must lie in [0, 1)")

        k_e = hidden_size if elman_context_size is None else elman_context_size
        k_j = output_size if jordan_context_size is None else jordan_context_size
        if not 0 <= k_e <= hidden_size:
            raise ValueError("Elman context size must satisfy 0 <= k_e <= hidden_size")
        if k_j < 0:
            raise ValueError("Jordan context size must be non-negative")

        self.window_size = window_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.elman_context_size = k_e
        self.jordan_context_size = k_j
        self.leaky_alpha = leaky_alpha
        self.linear_output = linear_output
        self.reset_context_per_epoch = reset_context_per_epoch
        self.jordan_decay = jordan_decay

        rng = np.random.default_rng(seed)
        input_dim = window_size + k_e + k_j
        scale_h = np.sqrt(2.0 / (input_dim * (1.0 + leaky_alpha * leaky_alpha)))
        scale_y = np.sqrt(1.0 / hidden_size)
        self.w_h = rng.normal(0.0, scale_h, size=(input_dim, hidden_size))
        self.b_h = np.zeros(hidden_size, dtype=np.float64)
        self.w_y = rng.normal(0.0, scale_y, size=(hidden_size, output_size))
        self.b_y = np.zeros(output_size, dtype=np.float64)

        self.elman_context = np.zeros(k_e, dtype=np.float64)
        self.jordan_context = np.zeros(k_j, dtype=np.float64)

    @property
    def total_context_size(self) -> int:
        return self.elman_context_size + self.jordan_context_size

    def reset_context(self) -> None:
        self.elman_context = np.zeros(self.elman_context_size, dtype=np.float64)
        self.jordan_context = np.zeros(self.jordan_context_size, dtype=np.float64)

    def _next_jordan_context(
        self,
        prev_ctx: np.ndarray,
        output: np.ndarray,
    ) -> np.ndarray:
        k_j = self.jordan_context_size
        if k_j == 0:
            return np.zeros(0, dtype=np.float64)
        m = self.output_size
        if k_j <= m:
            return output[:k_j] + self.jordan_decay * prev_ctx
        updated = np.zeros(k_j, dtype=np.float64)
        updated[:m] = output + self.jordan_decay * prev_ctx[:m]
        updated[m:] = prev_ctx[: k_j - m]
        return updated

    def _backprop_jordan_context(
        self,
        grad_next_ctx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        k_j = self.jordan_context_size
        m = self.output_size
        grad_output = np.zeros(m, dtype=np.float64)
        grad_prev_ctx = np.zeros(k_j, dtype=np.float64)
        if k_j == 0:
            return grad_output, grad_prev_ctx
        if k_j <= m:
            grad_output[:k_j] = grad_next_ctx
            grad_prev_ctx = self.jordan_decay * grad_next_ctx
            return grad_output, grad_prev_ctx
        grad_output = grad_next_ctx[:m].copy()
        grad_prev_ctx[:m] += self.jordan_decay * grad_next_ctx[:m]
        grad_prev_ctx[: k_j - m] += grad_next_ctx[m:]
        return grad_output, grad_prev_ctx

    def forward_step(
        self,
        window: np.ndarray,
        elman_ctx: np.ndarray,
        jordan_ctx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = np.concatenate([window, elman_ctx, jordan_ctx])
        s_h = u @ self.w_h + self.b_h
        h = leaky_relu(s_h, self.leaky_alpha)
        s_y = h @ self.w_y + self.b_y
        y = s_y.copy() if self.linear_output else leaky_relu(s_y, self.leaky_alpha)
        next_c_e = h[: self.elman_context_size].copy()
        next_c_j = self._next_jordan_context(jordan_ctx, y)
        return u, s_h, h, s_y, y, next_c_e, next_c_j

    def forward_sequence(
        self,
        x_windows: np.ndarray,
        initial_elman_ctx: np.ndarray | None = None,
        initial_jordan_ctx: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_e = (
            np.zeros(self.elman_context_size, dtype=np.float64)
            if initial_elman_ctx is None
            else initial_elman_ctx.copy()
        )
        c_j = (
            np.zeros(self.jordan_context_size, dtype=np.float64)
            if initial_jordan_ctx is None
            else initial_jordan_ctx.copy()
        )
        preds = np.empty((x_windows.shape[0], self.output_size), dtype=np.float64)
        for t in range(x_windows.shape[0]):
            _, _, _, _, y, c_e, c_j = self.forward_step(x_windows[t], c_e, c_j)
            preds[t] = y
        return preds, c_e, c_j

    def compute_bptt_gradients(
        self,
        x_windows: np.ndarray,
        y_targets: np.ndarray,
        initial_elman_ctx: np.ndarray,
        initial_jordan_ctx: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        steps = x_windows.shape[0]
        c_e = initial_elman_ctx.copy()
        c_j = initial_jordan_ctx.copy()

        cache_u: list[np.ndarray] = []
        cache_s_h: list[np.ndarray] = []
        cache_h: list[np.ndarray] = []
        cache_s_y: list[np.ndarray] = []
        cache_y: list[np.ndarray] = []

        for t in range(steps):
            u, s_h, h, s_y, y, c_e, c_j = self.forward_step(x_windows[t], c_e, c_j)
            cache_u.append(u)
            cache_s_h.append(s_h)
            cache_h.append(h)
            cache_s_y.append(s_y)
            cache_y.append(y)

        preds = np.vstack(cache_y)
        diff = preds - y_targets
        mse = float(np.mean(diff * diff))
        loss_scale = 2.0 / float(steps * self.output_size)

        grad_w_h = np.zeros_like(self.w_h)
        grad_b_h = np.zeros_like(self.b_h)
        grad_w_y = np.zeros_like(self.w_y)
        grad_b_y = np.zeros_like(self.b_y)

        grad_next_c_e = np.zeros(self.elman_context_size, dtype=np.float64)
        grad_next_c_j = np.zeros(self.jordan_context_size, dtype=np.float64)

        p = self.window_size
        k_e = self.elman_context_size
        k_j = self.jordan_context_size

        for t in range(steps - 1, -1, -1):
            grad_y_from_ctx, grad_prev_c_j = self._backprop_jordan_context(grad_next_c_j)
            grad_y = loss_scale * diff[t] + grad_y_from_ctx
            if self.linear_output:
                delta_y = grad_y
            else:
                delta_y = grad_y * leaky_relu_grad(cache_s_y[t], self.leaky_alpha)

            grad_w_y += np.outer(cache_h[t], delta_y)
            grad_b_y += delta_y

            grad_h = delta_y @ self.w_y.T
            if k_e > 0:
                grad_h[:k_e] += grad_next_c_e
            delta_h = grad_h * leaky_relu_grad(cache_s_h[t], self.leaky_alpha)

            grad_w_h += np.outer(cache_u[t], delta_h)
            grad_b_h += delta_h

            grad_u = delta_h @ self.w_h.T
            grad_next_c_e = grad_u[p : p + k_e] if k_e > 0 else np.zeros(0, dtype=np.float64)
            grad_c_j_from_u = (
                grad_u[p + k_e : p + k_e + k_j] if k_j > 0 else np.zeros(0, dtype=np.float64)
            )
            grad_next_c_j = grad_c_j_from_u + grad_prev_c_j

        return mse, grad_w_h, grad_b_h, grad_w_y, grad_b_y, c_e, c_j

    def train(
        self,
        x_windows: np.ndarray,
        y_targets: np.ndarray,
        epochs: int = 800,
        learning_rate: float = 0.01,
        target_mse: float = 1e-6,
        clip_norm: float = 5.0,
    ) -> TrainingResult:
        if x_windows.ndim != 2 or x_windows.shape[1] != self.window_size:
            raise ValueError(f"Expected x_windows shape (Q, {self.window_size})")
        if y_targets.ndim != 2 or y_targets.shape[1] != self.output_size:
            raise ValueError(f"Expected y_targets shape (Q, {self.output_size})")
        if x_windows.shape[0] != y_targets.shape[0]:
            raise ValueError("Mismatched sample count between x_windows and y_targets")

        start = time.perf_counter()
        self.reset_context()

        params = [self.w_h, self.b_h, self.w_y, self.b_y]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        mse_history: list[float] = []
        converged = False
        final_mse = float("inf")
        last_c_e = self.elman_context.copy()
        last_c_j = self.jordan_context.copy()

        for epoch in range(1, epochs + 1):
            if self.reset_context_per_epoch:
                init_c_e = np.zeros(self.elman_context_size, dtype=np.float64)
                init_c_j = np.zeros(self.jordan_context_size, dtype=np.float64)
            else:
                init_c_e = last_c_e
                init_c_j = last_c_j

            mse, gw_h, gb_h, gw_y, gb_y, last_c_e, last_c_j = self.compute_bptt_gradients(
                x_windows,
                y_targets,
                init_c_e,
                init_c_j,
            )
            final_mse = mse
            mse_history.append(mse)
            if mse <= target_mse:
                converged = True
                break

            grads = [gw_h, gb_h, gw_y, gb_y]
            total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
            if total_norm > clip_norm > 0.0:
                factor = clip_norm / total_norm
                grads = [g * factor for g in grads]

            bc1 = 1.0 - beta1**epoch
            bc2 = 1.0 - beta2**epoch
            for idx, (param, grad) in enumerate(zip(params, grads, strict=True)):
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * grad
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * (grad * grad)
                m_hat = m_adam[idx] / bc1
                v_hat = v_adam[idx] / bc2
                param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        _, final_c_e, final_c_j = self.forward_sequence(x_windows)
        self.elman_context = final_c_e.copy()
        self.jordan_context = final_c_j.copy()
        elapsed = time.perf_counter() - start
        return TrainingResult(
            epochs=len(mse_history),
            final_mse=final_mse,
            final_rmse=float(np.sqrt(final_mse)),
            converged=converged,
            mse_history=tuple(mse_history),
            final_elman_context=final_c_e,
            final_jordan_context=final_c_j,
            elapsed_seconds=elapsed,
        )

    def forecast(
        self,
        seed_window: np.ndarray,
        steps: int,
        initial_elman_ctx: np.ndarray | None = None,
        initial_jordan_ctx: np.ndarray | None = None,
    ) -> ForecastResult:
        if steps <= 0:
            raise ValueError("Forecast steps must be positive")
        window = np.asarray(seed_window, dtype=np.float64).copy()
        if window.ndim != 1 or window.shape[0] != self.window_size:
            raise ValueError(f"Expected seed_window of length {self.window_size}")

        c_e = (
            self.elman_context.copy()
            if initial_elman_ctx is None
            else np.asarray(initial_elman_ctx, dtype=np.float64).copy()
        )
        c_j = (
            self.jordan_context.copy()
            if initial_jordan_ctx is None
            else np.asarray(initial_jordan_ctx, dtype=np.float64).copy()
        )

        collected: list[float] = []
        while len(collected) < steps:
            _, _, _, _, y, c_e, c_j = self.forward_step(window, c_e, c_j)
            collected.extend(float(val) for val in y)
            if self.output_size >= self.window_size:
                window = y[-self.window_size :].copy()
            else:
                window = np.concatenate([window[self.output_size :], y])

        self.elman_context = c_e.copy()
        self.jordan_context = c_j.copy()
        return ForecastResult(
            predictions=np.array(collected[:steps], dtype=np.float64),
            final_elman_context=c_e,
            final_jordan_context=c_j,
        )
