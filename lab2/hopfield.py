from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from patterns import (
    binarize_state,
    classify_match,
    validate_bipolar_patterns,
    validate_query_vector,
)


@dataclass(frozen=True)
class TrainingResult:
    method: str
    epochs: int
    weight_updates: int
    converged: bool
    recalled_count: int
    total_patterns: int
    max_field_error: float
    multiplicities: tuple[int, ...]
    elapsed_seconds: float


@dataclass(frozen=True)
class RelaxationResult:
    continuous_state: np.ndarray
    bipolar_state: np.ndarray
    sweeps: int
    neuron_updates: int
    converged: bool
    stop_reason: str
    final_energy: float
    final_delta: float
    energy_history: tuple[float, ...]
    delta_history: tuple[float, ...]
    elapsed_seconds: float


class ContinuousHopfieldNetwork:
    def __init__(
        self,
        size: int,
        beta: float = 3.0,
        relax_tol: float = 1e-4,
        max_relax_sweeps: int = 500,
        zero_diagonal: bool = True,
    ) -> None:
        if size <= 1:
            raise ValueError("Network size must be greater than 1")
        if beta <= 0.0:
            raise ValueError("Activation steepness beta must be positive")
        if relax_tol <= 0.0:
            raise ValueError("Relaxation tolerance must be positive")
        if max_relax_sweeps <= 0:
            raise ValueError("Maximum relaxation sweeps must be positive")
        self.size = size
        self.beta = beta
        self.relax_tol = relax_tol
        self.max_relax_sweeps = max_relax_sweeps
        self.zero_diagonal = zero_diagonal
        self.weights = np.zeros((size, size), dtype=np.float64)

    def energy(self, state: np.ndarray) -> float:
        y = np.clip(np.asarray(state, dtype=np.float64), -1.0, 1.0)
        quadratic_term = -0.5 * float(y @ self.weights @ y)
        u_pos = 0.5 * (1.0 + y)
        u_neg = 0.5 * (1.0 - y)
        ent_pos = np.where(u_pos > 0.0, u_pos * np.log(np.where(u_pos > 0.0, u_pos, 1.0)), 0.0)
        ent_neg = np.where(u_neg > 0.0, u_neg * np.log(np.where(u_neg > 0.0, u_neg, 1.0)), 0.0)
        integral_term = float(np.sum(math.log(2.0) + ent_pos + ent_neg)) / self.beta
        return quadratic_term + integral_term

    def verify_recall(self, patterns: np.ndarray) -> tuple[int, list[int]]:
        failed: list[int] = []
        for idx in range(patterns.shape[0]):
            result = self.relax(patterns[idx])
            if not np.array_equal(result.bipolar_state, patterns[idx]):
                failed.append(idx)
        return patterns.shape[0] - len(failed), failed

    def max_field_error(self, patterns: np.ndarray) -> float:
        fields = patterns @ self.weights.T
        return float(np.max(np.abs(patterns - fields)))

    def train_hebb(self, patterns: np.ndarray) -> TrainingResult:
        arr = validate_bipolar_patterns(patterns)
        if arr.shape[1] != self.size:
            raise ValueError(f"Expected pattern length {self.size}, got {arr.shape[1]}")
        start = time.perf_counter()
        self.weights = (arr.T @ arr) / float(self.size)
        if self.zero_diagonal:
            np.fill_diagonal(self.weights, 0.0)
        recalled, failed = self.verify_recall(arr)
        elapsed = time.perf_counter() - start
        return TrainingResult(
            method="hebb",
            epochs=1,
            weight_updates=arr.shape[0],
            converged=len(failed) == 0,
            recalled_count=recalled,
            total_patterns=arr.shape[0],
            max_field_error=self.max_field_error(arr),
            multiplicities=tuple(1 for _ in range(arr.shape[0])),
            elapsed_seconds=elapsed,
        )

    def train_projection(
        self,
        patterns: np.ndarray,
        zero_diagonal: bool | None = None,
    ) -> TrainingResult:
        arr = validate_bipolar_patterns(patterns)
        if arr.shape[1] != self.size:
            raise ValueError(f"Expected pattern length {self.size}, got {arr.shape[1]}")
        start = time.perf_counter()
        use_zero_diag = self.zero_diagonal if zero_diagonal is None else zero_diagonal
        w = np.zeros((self.size, self.size), dtype=np.float64)
        updates = 0
        for idx in range(arr.shape[0]):
            x = arr[idx]
            residual = x - w @ x
            denom = float(residual @ residual)
            if denom > 1e-12:
                w += np.outer(residual, residual) / denom
                updates += 1
        if use_zero_diag:
            np.fill_diagonal(w, 0.0)
        self.weights = 0.5 * (w + w.T)
        recalled, failed = self.verify_recall(arr)
        elapsed = time.perf_counter() - start
        return TrainingResult(
            method="projection",
            epochs=1,
            weight_updates=updates,
            converged=len(failed) == 0,
            recalled_count=recalled,
            total_patterns=arr.shape[0],
            max_field_error=self.max_field_error(arr),
            multiplicities=tuple(1 for _ in range(arr.shape[0])),
            elapsed_seconds=elapsed,
        )

    def train_delta_projection(
        self,
        patterns: np.ndarray,
        learning_rate: float = 0.4,
        max_epochs: int = 500,
        target_tol: float = 0.05,
        use_multiplicity: bool = True,
        max_multiplicity: int = 5,
    ) -> TrainingResult:
        arr = validate_bipolar_patterns(patterns)
        if arr.shape[1] != self.size:
            raise ValueError(f"Expected pattern length {self.size}, got {arr.shape[1]}")
        if learning_rate <= 0.0:
            raise ValueError("Learning rate must be positive")
        if max_epochs <= 0:
            raise ValueError("Maximum epochs must be positive")
        start = time.perf_counter()
        count = arr.shape[0]
        scale = learning_rate / float(self.size)
        w = np.zeros((self.size, self.size), dtype=np.float64)
        multiplicities = [1] * count
        total_epochs = 0
        total_updates = 0
        converged = False
        max_err = float("inf")

        for epoch in range(1, max_epochs + 1):
            total_epochs = epoch
            for idx in range(count):
                x = arr[idx]
                for _ in range(multiplicities[idx]):
                    field = w @ x
                    err = x - field
                    w += scale * (np.outer(err, x) + np.outer(x, err))
                    if self.zero_diagonal:
                        np.fill_diagonal(w, 0.0)
                    total_updates += 1
            self.weights = 0.5 * (w + w.T)
            max_err = self.max_field_error(arr)
            if max_err <= target_tol:
                recalled, failed = self.verify_recall(arr)
                if len(failed) == 0:
                    converged = True
                    elapsed = time.perf_counter() - start
                    return TrainingResult(
                        method="delta_projection",
                        epochs=total_epochs,
                        weight_updates=total_updates,
                        converged=True,
                        recalled_count=recalled,
                        total_patterns=count,
                        max_field_error=max_err,
                        multiplicities=tuple(multiplicities),
                        elapsed_seconds=elapsed,
                    )
                if use_multiplicity:
                    for idx in failed:
                        if multiplicities[idx] < max_multiplicity:
                            multiplicities[idx] += 1

        recalled, failed = self.verify_recall(arr)
        if use_multiplicity and failed:
            refinement_rounds = max(1, max_multiplicity - 1)
            extra_epochs_per_round = max(20, max_epochs // 4)
            for _ in range(refinement_rounds):
                for idx in failed:
                    if multiplicities[idx] < max_multiplicity:
                        multiplicities[idx] += 1
                for _ in range(extra_epochs_per_round):
                    total_epochs += 1
                    for idx in range(count):
                        x = arr[idx]
                        for _ in range(multiplicities[idx]):
                            field = w @ x
                            err = x - field
                            w += scale * (np.outer(err, x) + np.outer(x, err))
                            if self.zero_diagonal:
                                np.fill_diagonal(w, 0.0)
                            total_updates += 1
                    self.weights = 0.5 * (w + w.T)
                    recalled, failed = self.verify_recall(arr)
                    max_err = self.max_field_error(arr)
                    if not failed and max_err <= target_tol:
                        converged = True
                        break
                if converged or not failed:
                    converged = not failed
                    break

        if not failed and max_err <= target_tol:
            converged = True
        elapsed = time.perf_counter() - start
        return TrainingResult(
            method="delta_projection",
            epochs=total_epochs,
            weight_updates=total_updates,
            converged=converged or len(failed) == 0,
            recalled_count=recalled,
            total_patterns=count,
            max_field_error=max_err,
            multiplicities=tuple(multiplicities),
            elapsed_seconds=elapsed,
        )

    def relax(
        self,
        initial_state: np.ndarray,
        order: str = "sequential",
        rng: np.random.Generator | None = None,
        track_history: bool = False,
        allow_continuous_input: bool = False,
    ) -> RelaxationResult:
        validated = validate_query_vector(
            initial_state,
            expected_size=self.size,
            allow_continuous=allow_continuous_input,
        )
        start = time.perf_counter()
        state = validated.copy()
        visited: set[bytes] = {np.round(state, 6).tobytes()}
        energies: list[float] = [self.energy(state)] if track_history else []
        deltas: list[float] = []
        sweeps = 0
        neuron_updates = 0
        final_delta = 0.0
        converged = False
        stop_reason = "max_sweeps"

        if order not in {"sequential", "random"}:
            raise ValueError("Update order must be 'sequential' or 'random'")
        local_rng = np.random.default_rng(0) if rng is None else rng

        for sweep in range(1, self.max_relax_sweeps + 1):
            sweeps = sweep
            prev_state = state.copy()
            indices = (
                range(self.size) if order == "sequential" else local_rng.permutation(self.size)
            )
            for idx in indices:
                net_input = float(np.dot(self.weights[idx], state))
                state[idx] = math.tanh(self.beta * net_input)
                neuron_updates += 1
            final_delta = float(np.max(np.abs(state - prev_state)))
            if track_history:
                energies.append(self.energy(state))
                deltas.append(final_delta)
            if final_delta < self.relax_tol:
                converged = True
                stop_reason = "relaxed"
                break
            state_key = np.round(state, 6).tobytes()
            if state_key in visited:
                converged = False
                stop_reason = "cycle_detected"
                break
            visited.add(state_key)

        elapsed = time.perf_counter() - start
        final_energy = energies[-1] if energies else self.energy(state)
        return RelaxationResult(
            continuous_state=state,
            bipolar_state=binarize_state(state),
            sweeps=sweeps,
            neuron_updates=neuron_updates,
            converged=converged,
            stop_reason=stop_reason,
            final_energy=final_energy,
            final_delta=final_delta,
            energy_history=tuple(energies),
            delta_history=tuple(deltas),
            elapsed_seconds=elapsed,
        )

    def recognize(
        self,
        query: np.ndarray,
        patterns: np.ndarray,
        order: str = "sequential",
        rng: np.random.Generator | None = None,
    ) -> tuple[RelaxationResult, int | None, str]:
        relax_result = self.relax(query, order=order, rng=rng)
        matched_idx, match_kind = classify_match(relax_result.bipolar_state, patterns)
        return relax_result, matched_idx, match_kind
