from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jordan_elman import JordanElmanNetwork
from sequences import (
    SEQUENCE_LABELS_RU,
    SEQUENCE_NAMES,
    SequenceScaler,
    build_sliding_windows,
    compute_nrmse,
    compute_rmse,
    generate_sequence,
)

BASE_DIR = Path(__file__).resolve().parent
DOC_DIR = BASE_DIR / "doc"
FIGURES_DIR = DOC_DIR / "figures"
TABLES_JSON = DOC_DIR / "tables_data.json"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "grid.color": "#dcdcdc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def evaluate_config(
    seq_name: str,
    train_len: int = 12,
    forecast_steps: int = 3,
    window_size: int = 4,
    hidden_size: int = 8,
    output_size: int = 1,
    elman_context_size: int | None = None,
    jordan_context_size: int | None = None,
    leaky_alpha: float = 0.05,
    linear_output: bool = False,
    reset_context_per_epoch: bool = True,
    scaler_mode: str = "minmax",
    epochs: int = 700,
    learning_rate: float = 0.01,
    seeds: tuple[int, ...] = (13, 29, 47),
) -> dict[str, object]:
    full = generate_sequence(seq_name, length=train_len + forecast_steps)
    train_vals = full[:train_len]
    true_future = full[train_len : train_len + forecast_steps]
    scaler = SequenceScaler(mode=scaler_mode)
    train_scaled = scaler.fit_transform(train_vals)
    true_future_scaled = scaler.transform(true_future)
    xw, yt = build_sliding_windows(train_scaled, window_size=window_size, output_size=output_size)

    train_rmses: list[float] = []
    fc_scaled_rmses: list[float] = []
    fc_raw_rmses: list[float] = []
    fc_nrmses: list[float] = []
    times_ms: list[float] = []
    epochs_used: list[int] = []
    best_pred_raw: np.ndarray | None = None
    best_nrmse = float("inf")
    first_history: tuple[float, ...] = ()

    for idx, seed in enumerate(seeds):
        net = JordanElmanNetwork(
            window_size=window_size,
            hidden_size=hidden_size,
            output_size=output_size,
            elman_context_size=elman_context_size,
            jordan_context_size=jordan_context_size,
            leaky_alpha=leaky_alpha,
            linear_output=linear_output,
            reset_context_per_epoch=reset_context_per_epoch,
            seed=seed,
        )
        res = net.train(xw, yt, epochs=epochs, learning_rate=learning_rate, target_mse=1e-8)
        fc = net.forecast(
            train_scaled[-window_size:],
            steps=forecast_steps,
            initial_elman_ctx=res.final_elman_context,
            initial_jordan_ctx=res.final_jordan_context,
        )
        pred_raw = scaler.inverse_transform(fc.predictions)
        tr_rmse = res.final_rmse
        fs_rmse = compute_rmse(true_future_scaled, fc.predictions)
        fr_rmse = compute_rmse(true_future, pred_raw)
        nrmse = compute_nrmse(true_future_scaled, fc.predictions)

        train_rmses.append(tr_rmse)
        fc_scaled_rmses.append(fs_rmse)
        fc_raw_rmses.append(fr_rmse)
        fc_nrmses.append(nrmse)
        times_ms.append(res.elapsed_seconds * 1000.0)
        epochs_used.append(res.epochs)
        if idx == 0:
            first_history = res.mse_history
        if nrmse < best_nrmse:
            best_nrmse = nrmse
            best_pred_raw = pred_raw

    return {
        "Q": int(xw.shape[0]),
        "train_rmse": round(float(np.mean(train_rmses)), 6),
        "forecast_scaled_rmse": round(float(np.mean(fc_scaled_rmses)), 5),
        "forecast_raw_rmse": round(float(np.mean(fc_raw_rmses)), 5),
        "forecast_nrmse": round(float(np.mean(fc_nrmses)), 2),
        "mean_epochs": round(float(np.mean(epochs_used)), 1),
        "mean_time_ms": round(float(np.mean(times_ms)), 2),
        "best_pred_raw": [float(v) for v in (best_pred_raw if best_pred_raw is not None else [])],
        "true_future": [float(v) for v in true_future],
        "mse_history": [float(v) for v in first_history],
    }


def exp_a1_window_size_mse() -> dict[str, object]:
    seqs = ["periodic", "arithmetic", "squares", "fibonacci", "harmonic"]
    windows = [2, 3, 4, 5, 6, 7]
    records: dict[str, list[dict[str, object]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D", "v"]

    for seq_name, marker in zip(seqs, markers, strict=True):
        series: list[dict[str, object]] = []
        tr_curve: list[float] = []
        fc_curve: list[float] = []
        for p in windows:
            ev = evaluate_config(seq_name, train_len=12, forecast_steps=3, window_size=p)
            series.append(
                {
                    "p": p,
                    "Q": ev["Q"],
                    "train_rmse": ev["train_rmse"],
                    "forecast_scaled_rmse": ev["forecast_scaled_rmse"],
                    "forecast_nrmse": ev["forecast_nrmse"],
                }
            )
            tr_curve.append(float(ev["train_rmse"]))
            fc_curve.append(float(ev["forecast_scaled_rmse"]))
        records[seq_name] = series
        label = SEQUENCE_LABELS_RU[seq_name]
        ax1.semilogy(windows, tr_curve, marker=marker, linewidth=1.7, label=label)
        ax2.plot(windows, fc_curve, marker=marker, linewidth=1.7, label=label)

    ax1.set_xlabel("Размер скользящего окна $p$ ($q = 12$)")
    ax1.set_ylabel("Ошибка обучения RMSE (норм.)")
    ax1.set_title("(а) Ошибка на обучающей выборке")
    ax1.grid(True, which="both")
    ax1.legend(fontsize=8.2)

    ax2.set_xlabel("Размер скользящего окна $p$ ($q = 12$)")
    ax2.set_ylabel("Ошибка прогноза RMSE (норм., $K=3$)")
    ax2.set_title("(б) Ошибка 3-шагового прогноза")
    ax2.grid(True)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    save_figure(fig, "exp_a1_window_size_mse")
    return {"windows": windows, "records": records}


def exp_a2_window_size_samples() -> dict[str, object]:
    lengths = [10, 12, 16, 20]
    windows = [2, 3, 4, 5, 6]
    records: dict[str, list[dict[str, object]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for q, marker in zip(lengths, markers, strict=True):
        series: list[dict[str, object]] = []
        q_curve: list[int] = []
        fc_curve: list[float] = []
        for p in windows:
            ev = evaluate_config("squares", train_len=q, forecast_steps=3, window_size=p)
            series.append(
                {
                    "p": p,
                    "Q": ev["Q"],
                    "train_rmse": ev["train_rmse"],
                    "forecast_scaled_rmse": ev["forecast_scaled_rmse"],
                    "forecast_nrmse": ev["forecast_nrmse"],
                }
            )
            q_curve.append(int(ev["Q"]))
            fc_curve.append(float(ev["forecast_scaled_rmse"]))
        records[str(q)] = series
        ax1.plot(windows, q_curve, marker=marker, linewidth=1.8, label=f"$q = {q}$")
        ax2.plot(windows, fc_curve, marker=marker, linewidth=1.8, label=f"$q = {q}$")

    ax1.set_xlabel("Размер скользящего окна $p$")
    ax1.set_ylabel("Число обучающих образов $Q = q - p$")
    ax1.set_title("(а) Число обучающих окон $Q(p, q)$")
    ax1.grid(True)
    ax1.legend()

    ax2.set_xlabel("Размер скользящего окна $p$")
    ax2.set_ylabel("Ошибка прогноза RMSE (норм., $n^2$)")
    ax2.set_title("(б) Прогнозная ошибка при разных $q$")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_a2_window_size_samples")
    return {"lengths": lengths, "windows": windows, "records": records}


def exp_b1_context_neurons() -> dict[str, object]:
    seqs = ["periodic", "squares", "fibonacci", "harmonic"]
    k_e_values = [0, 2, 4, 6, 8, 10, 12]
    elman_records: dict[str, list[dict[str, object]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for seq_name, marker in zip(seqs, markers, strict=True):
        series: list[dict[str, object]] = []
        fc_curve: list[float] = []
        for k_e in k_e_values:
            ev = evaluate_config(
                seq_name,
                train_len=12,
                forecast_steps=3,
                window_size=4,
                hidden_size=12,
                elman_context_size=k_e,
                jordan_context_size=1,
            )
            series.append(
                {
                    "k_e": k_e,
                    "k_j": 1,
                    "k_total": k_e + 1,
                    "train_rmse": ev["train_rmse"],
                    "forecast_scaled_rmse": ev["forecast_scaled_rmse"],
                    "forecast_nrmse": ev["forecast_nrmse"],
                }
            )
            fc_curve.append(float(ev["forecast_scaled_rmse"]))
        elman_records[seq_name] = series
        ax1.plot(
            [k + 1 for k in k_e_values],
            fc_curve,
            marker=marker,
            linewidth=1.7,
            label=SEQUENCE_LABELS_RU[seq_name],
        )

    arch_configs = [
        ("MLP\n(0+0)", 0, 0),
        ("Джордан\n(0+1)", 0, 1),
        ("Джордан-3\n(0+3)", 0, 3),
        ("Элман\n(12+0)", 12, 0),
        ("Дж.-Элм.\n(12+1)", 12, 1),
        ("Дж.-Элм.+\n(12+3)", 12, 3),
    ]
    arch_records: list[dict[str, object]] = []
    arch_means: list[float] = []
    for title, k_e, k_j in arch_configs:
        vals_fc: list[float] = []
        vals_nrmse: list[float] = []
        for seq_name in seqs:
            ev = evaluate_config(
                seq_name,
                train_len=12,
                forecast_steps=3,
                window_size=4,
                hidden_size=12,
                elman_context_size=k_e,
                jordan_context_size=k_j,
            )
            vals_fc.append(float(ev["forecast_scaled_rmse"]))
            vals_nrmse.append(float(ev["forecast_nrmse"]))
        mean_fc = float(np.mean(vals_fc))
        arch_means.append(mean_fc)
        arch_records.append(
            {
                "config": title.replace("\n", " "),
                "k_e": k_e,
                "k_j": k_j,
                "mean_forecast_rmse": round(mean_fc, 5),
                "mean_nrmse": round(float(np.mean(vals_nrmse)), 2),
            }
        )

    ax1.set_xlabel("Число контекстных нейронов $k_C = k_E + 1$ ($h = 12$)")
    ax1.set_ylabel("Ошибка прогноза RMSE (норм.)")
    ax1.set_title("(а) Влияние числа контекстных нейронов")
    ax1.grid(True)
    ax1.legend(fontsize=8.2)

    x_pos = np.arange(len(arch_configs))
    ax2.bar(x_pos, arch_means, width=0.58, color="#2a6f97", edgecolor="#1d3557")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([c[0] for c in arch_configs], fontsize=8.2)
    ax2.set_ylabel("Средняя ошибка прогноза RMSE (норм.)")
    ax2.set_title("(б) Сравнение конфигураций контекста")
    ax2.grid(True, axis="y")

    fig.tight_layout()
    save_figure(fig, "exp_b1_context_neurons")
    return {"elman_sweep": elman_records, "architectures": arch_records}


def exp_b2_hidden_neurons() -> dict[str, object]:
    seqs = ["periodic", "squares", "fibonacci", "harmonic"]
    hidden_sizes = [2, 4, 6, 8, 12, 16, 24]
    seq_records: dict[str, list[dict[str, object]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for seq_name, marker in zip(seqs, markers, strict=True):
        series: list[dict[str, object]] = []
        fc_curve: list[float] = []
        for h in hidden_sizes:
            ev = evaluate_config(
                seq_name,
                train_len=12,
                forecast_steps=3,
                window_size=4,
                hidden_size=h,
                elman_context_size=h,
                jordan_context_size=1,
            )
            series.append(
                {
                    "h": h,
                    "train_rmse": ev["train_rmse"],
                    "forecast_scaled_rmse": ev["forecast_scaled_rmse"],
                    "forecast_nrmse": ev["forecast_nrmse"],
                    "mean_time_ms": ev["mean_time_ms"],
                }
            )
            fc_curve.append(float(ev["forecast_scaled_rmse"]))
        seq_records[seq_name] = series
        ax1.plot(
            hidden_sizes,
            fc_curve,
            marker=marker,
            linewidth=1.7,
            label=SEQUENCE_LABELS_RU[seq_name],
        )

    eff_records: dict[str, list[dict[str, object]]] = {}
    for linear_out, label, marker in (
        (False, "Эффекторы Leaky ReLU", "o"),
        (True, "Линейные эффекторы", "s"),
    ):
        series_e: list[dict[str, object]] = []
        means: list[float] = []
        for h in hidden_sizes:
            rmses = [
                float(
                    evaluate_config(
                        s,
                        train_len=12,
                        forecast_steps=3,
                        window_size=4,
                        hidden_size=h,
                        linear_output=linear_out,
                    )["forecast_scaled_rmse"]
                )
                for s in seqs
            ]
            mean_val = float(np.mean(rmses))
            means.append(mean_val)
            series_e.append({"h": h, "mean_forecast_rmse": round(mean_val, 5)})
        eff_records["linear" if linear_out else "leaky_relu"] = series_e
        ax2.plot(hidden_sizes, means, marker=marker, linewidth=1.8, label=label)

    ax1.set_xlabel("Число нейронов скрытого слоя $h$")
    ax1.set_ylabel("Ошибка прогноза RMSE (норм.)")
    ax1.set_title("(а) Влияние $h$ на разных рядах")
    ax1.grid(True)
    ax1.legend(fontsize=8.2)

    ax2.set_xlabel("Число нейронов скрытого слоя $h$")
    ax2.set_ylabel("Средняя ошибка прогноза RMSE (норм.)")
    ax2.set_title("(б) Leaky ReLU vs. линейные эффекторы")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_b2_hidden_neurons")
    return {"hidden_sizes": hidden_sizes, "by_sequence": seq_records, "by_effector": eff_records}


def exp_c1_context_reset() -> dict[str, object]:
    seqs = ["periodic", "geom_decay", "harmonic", "arithmetic", "squares", "fibonacci"]
    comparison: list[dict[str, object]] = []

    hist_per_reset = evaluate_config(
        "periodic", reset_context_per_epoch=True, epochs=500, seeds=(13,)
    )["mse_history"]
    hist_per_keep = evaluate_config(
        "periodic", reset_context_per_epoch=False, epochs=500, seeds=(13,)
    )["mse_history"]
    hist_fib_reset = evaluate_config(
        "fibonacci", reset_context_per_epoch=True, epochs=500, seeds=(13,)
    )["mse_history"]
    hist_fib_keep = evaluate_config(
        "fibonacci", reset_context_per_epoch=False, epochs=500, seeds=(13,)
    )["mse_history"]

    for seq_name in seqs:
        ev_reset = evaluate_config(seq_name, reset_context_per_epoch=True, epochs=600)
        ev_keep = evaluate_config(seq_name, reset_context_per_epoch=False, epochs=600)
        comparison.append(
            {
                "sequence": seq_name,
                "label": SEQUENCE_LABELS_RU[seq_name],
                "reset_train_rmse": ev_reset["train_rmse"],
                "reset_forecast_rmse": ev_reset["forecast_scaled_rmse"],
                "reset_nrmse": ev_reset["forecast_nrmse"],
                "keep_train_rmse": ev_keep["train_rmse"],
                "keep_forecast_rmse": ev_keep["forecast_scaled_rmse"],
                "keep_nrmse": ev_keep["forecast_nrmse"],
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.semilogy(
        range(1, len(hist_per_reset) + 1),
        hist_per_reset,
        linewidth=1.7,
        label="Период. (с занулением)",
    )
    ax1.semilogy(
        range(1, len(hist_per_keep) + 1),
        hist_per_keep,
        linewidth=1.7,
        linestyle="--",
        label="Период. (без зануления)",
    )
    ax1.semilogy(
        range(1, len(hist_fib_reset) + 1),
        hist_fib_reset,
        linewidth=1.7,
        label="Фибоначчи (с занулением)",
    )
    ax1.semilogy(
        range(1, len(hist_fib_keep) + 1),
        hist_fib_keep,
        linewidth=1.7,
        linestyle="--",
        label="Фибоначчи (без зануления)",
    )
    ax1.set_xlabel("Эпоха обучения $t$")
    ax1.set_ylabel("Ошибка обучения MSE (лог. шкала)")
    ax1.set_title("(а) Кривые сходимости обучения")
    ax1.grid(True, which="both")
    ax1.legend(fontsize=8.0)

    x_pos = np.arange(len(seqs))
    width = 0.36
    ax2.bar(
        x_pos - width / 2,
        [row["reset_forecast_rmse"] for row in comparison],
        width=width,
        label="С занулением контекста",
        color="#2a6f97",
    )
    ax2.bar(
        x_pos + width / 2,
        [row["keep_forecast_rmse"] for row in comparison],
        width=width,
        label="Без зануления контекста",
        color="#e76f51",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        ["Период.", "Уб.геом", "Гармон.", "Арифм.", "Квадр.", "Фибон."],
        fontsize=8.5,
    )
    ax2.set_ylabel("Ошибка прогноза RMSE (норм.)")
    ax2.set_title("(б) Прогнозная ошибка по рядам")
    ax2.grid(True, axis="y")
    ax2.legend(fontsize=8.3)

    fig.tight_layout()
    save_figure(fig, "exp_c1_context_reset")
    return {"comparison": comparison}


def exp_c2_epochs_convergence() -> dict[str, object]:
    lrs = [0.002, 0.005, 0.01, 0.02]
    alphas = [0.01, 0.05, 0.1, 0.2]
    checkpoints = [50, 100, 200, 400, 600, 800]
    lr_records: dict[str, dict[str, float]] = {}
    alpha_records: dict[str, dict[str, float]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for lr in lrs:
        ev = evaluate_config(
            "squares",
            epochs=800,
            learning_rate=lr,
            leaky_alpha=0.05,
            seeds=(13,),
        )
        hist = ev["mse_history"]
        ax1.semilogy(range(1, len(hist) + 1), hist, linewidth=1.7, label=f"$\\eta = {lr}$")
        lr_records[str(lr)] = {
            str(cp): round(float(hist[min(cp, len(hist)) - 1]), 7) for cp in checkpoints
        }

    for alpha in alphas:
        ev = evaluate_config(
            "squares",
            epochs=800,
            learning_rate=0.01,
            leaky_alpha=alpha,
            seeds=(13,),
        )
        hist = ev["mse_history"]
        ax2.semilogy(range(1, len(hist) + 1), hist, linewidth=1.7, label=f"$\\alpha = {alpha}$")
        alpha_records[str(alpha)] = {
            str(cp): round(float(hist[min(cp, len(hist)) - 1]), 7) for cp in checkpoints
        }

    ax1.set_xlabel("Номер итерации (эпохи) обучения")
    ax1.set_ylabel("Ошибка обучения MSE (лог. шкала)")
    ax1.set_title("(а) Сходимость при различных $\\eta$ ($\\alpha=0{,}05$)")
    ax1.grid(True, which="both")
    ax1.legend()

    ax2.set_xlabel("Номер итерации (эпохи) обучения")
    ax2.set_ylabel("Ошибка обучения MSE (лог. шкала)")
    ax2.set_title("(б) Сходимость при различных $\\alpha$ ($\\eta=0{,}01$)")
    ax2.grid(True, which="both")
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_c2_epochs_convergence")
    return {"checkpoints": checkpoints, "by_lr": lr_records, "by_alpha": alpha_records}


def exp_d1_all_sequences_benchmark() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for seq_name in SEQUENCE_NAMES:
        ev_mm_leaky = evaluate_config(
            seq_name,
            train_len=12,
            forecast_steps=3,
            scaler_mode="minmax",
            linear_output=False,
            epochs=800,
        )
        ev_mm_lin = evaluate_config(
            seq_name,
            train_len=12,
            forecast_steps=3,
            scaler_mode="minmax",
            linear_output=True,
            epochs=800,
        )
        ev_log_leaky = evaluate_config(
            seq_name,
            train_len=12,
            forecast_steps=3,
            scaler_mode="log_minmax",
            linear_output=False,
            epochs=800,
        )
        rows.append(
            {
                "sequence": seq_name,
                "label": SEQUENCE_LABELS_RU[seq_name],
                "minmax_leaky_train_rmse": ev_mm_leaky["train_rmse"],
                "minmax_leaky_fc_rmse": ev_mm_leaky["forecast_scaled_rmse"],
                "minmax_leaky_nrmse": ev_mm_leaky["forecast_nrmse"],
                "minmax_leaky_time_ms": ev_mm_leaky["mean_time_ms"],
                "minmax_linear_nrmse": ev_mm_lin["forecast_nrmse"],
                "log_leaky_fc_rmse": ev_log_leaky["forecast_scaled_rmse"],
                "log_leaky_nrmse": ev_log_leaky["forecast_nrmse"],
                "best_pred_minmax": ev_mm_leaky["best_pred_raw"],
                "best_pred_log": ev_log_leaky["best_pred_raw"],
                "true_future": ev_mm_leaky["true_future"],
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    y_pos = np.arange(len(rows))
    h_bar = 0.38
    short_labels = [row["label"] for row in rows]

    mm_vals = [min(float(r["minmax_leaky_nrmse"]), 120.0) for r in rows]
    log_vals = [min(float(r["log_leaky_nrmse"]), 120.0) for r in rows]

    ax1.barh(
        y_pos - h_bar / 2,
        mm_vals,
        height=h_bar,
        label="Аффинное [0.1; 0.9] (Leaky ReLU)",
        color="#2a6f97",
    )
    ax1.barh(
        y_pos + h_bar / 2,
        log_vals,
        height=h_bar,
        label="Лог.-аффинное (Leaky ReLU)",
        color="#e76f51",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Нормированная ошибка прогноза NRMSE, % (отсечка 120%)")
    ax1.set_title("(а) Сравнение отображений на 10 рядах")
    ax1.grid(True, axis="x")
    ax1.legend(fontsize=8.0, loc="lower right")

    best_nrmse = [min(float(r["minmax_leaky_nrmse"]), float(r["log_leaky_nrmse"])) for r in rows]
    ranked = sorted(
        zip(rows, best_nrmse, strict=True),
        key=lambda pair: pair[1],
    )
    y_sorted = np.arange(len(ranked))
    colors = ["#2a9d8f" if val < 5.0 else "#d62828" for _, val in ranked]
    ax2.barh(
        y_sorted,
        [val for _, val in ranked],
        height=0.58,
        color=colors,
    )
    ax2.set_yticks(y_sorted)
    ax2.set_yticklabels([r["label"] for r, _ in ranked], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Лучшая ошибка 3-шагового прогноза NRMSE, %")
    ax2.set_title("(б) Рейтинг точности прогнозирования")
    ax2.grid(True, axis="x")

    fig.tight_layout()
    save_figure(fig, "exp_d1_all_sequences_benchmark")
    return {"rows": rows}


def exp_d2_forecast_trajectories() -> dict[str, object]:
    showcase = [
        ("periodic", "minmax"),
        ("arithmetic", "minmax"),
        ("squares", "minmax"),
        ("fibonacci", "log_minmax"),
        ("aperiodic", "minmax"),
        ("factorial", "log_minmax"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.4))
    traj_records: list[dict[str, object]] = []

    for ax, (seq_name, mode) in zip(axes.flat, showcase, strict=True):
        train_len = 12
        fc_steps = 4
        full = generate_sequence(seq_name, length=train_len + fc_steps)
        ev = evaluate_config(
            seq_name,
            train_len=train_len,
            forecast_steps=fc_steps,
            window_size=4,
            hidden_size=8,
            scaler_mode=mode,
            epochs=900,
            seeds=(13, 29, 47),
        )
        pred_raw = np.array(ev["best_pred_raw"], dtype=np.float64)
        idx_train = np.arange(1, train_len + 1)
        idx_fc = np.arange(train_len + 1, train_len + fc_steps + 1)

        if mode == "log_minmax":
            ax.semilogy(idx_train, full[:train_len], "o-", color="#264653", label="Обучение")
            ax.semilogy(idx_fc, full[train_len:], "s-", color="#2a9d8f", label="Истина")
            ax.semilogy(
                idx_fc,
                np.maximum(pred_raw, 1e-6),
                "x--",
                color="#e63946",
                linewidth=1.8,
                markersize=7,
                label="Прогноз",
            )
        else:
            ax.plot(idx_train, full[:train_len], "o-", color="#264653", label="Обучение")
            ax.plot(idx_fc, full[train_len:], "s-", color="#2a9d8f", label="Истина")
            ax.plot(
                idx_fc,
                pred_raw,
                "x--",
                color="#e63946",
                linewidth=1.8,
                markersize=7,
                label="Прогноз",
            )
        ax.axvline(train_len + 0.5, color="#888888", linestyle=":", linewidth=1.0)
        title = f"{SEQUENCE_LABELS_RU[seq_name]} (NRMSE={ev['forecast_nrmse']:.2f}%)"
        ax.set_title(title, fontsize=9.3)
        ax.set_xlabel("Индекс $n$")
        ax.grid(True)
        ax.legend(fontsize=7.5)

        traj_records.append(
            {
                "sequence": seq_name,
                "scaler": mode,
                "true_future": [round(float(v), 4) for v in full[train_len:]],
                "pred_future": [round(float(v), 4) for v in pred_raw],
                "nrmse": ev["forecast_nrmse"],
            }
        )

    fig.tight_layout()
    save_figure(fig, "exp_d2_forecast_trajectories")

    multi_eff_records: list[dict[str, object]] = []
    for m in (1, 2, 3):
        ev_sq = evaluate_config(
            "squares",
            train_len=12,
            forecast_steps=3,
            window_size=4,
            output_size=m,
            jordan_context_size=m,
            epochs=700,
        )
        ev_per = evaluate_config(
            "periodic",
            train_len=12,
            forecast_steps=3,
            window_size=4,
            output_size=m,
            jordan_context_size=m,
            epochs=700,
        )
        multi_eff_records.append(
            {
                "output_size": m,
                "Q": ev_sq["Q"],
                "squares_nrmse": ev_sq["forecast_nrmse"],
                "squares_fc_rmse": ev_sq["forecast_scaled_rmse"],
                "periodic_nrmse": ev_per["forecast_nrmse"],
                "periodic_fc_rmse": ev_per["forecast_scaled_rmse"],
            }
        )

    return {"trajectories": traj_records, "multi_effector": multi_eff_records}


def main() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-mrzvis")
    configure_matplotlib()
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()
    timings: dict[str, float] = {}
    results: dict[str, object] = {}

    experiments = [
        ("exp_a1_window_size_mse", exp_a1_window_size_mse),
        ("exp_a2_window_size_samples", exp_a2_window_size_samples),
        ("exp_b1_context_neurons", exp_b1_context_neurons),
        ("exp_b2_hidden_neurons", exp_b2_hidden_neurons),
        ("exp_c1_context_reset", exp_c1_context_reset),
        ("exp_c2_epochs_convergence", exp_c2_epochs_convergence),
        ("exp_d1_all_sequences_benchmark", exp_d1_all_sequences_benchmark),
        ("exp_d2_forecast_trajectories", exp_d2_forecast_trajectories),
    ]

    for name, fn in experiments:
        t0 = time.perf_counter()
        results[name] = fn()
        dt = time.perf_counter() - t0
        timings[name] = round(dt, 3)
        print(f"[OK] {name} ({dt:.2f} s)")

    results["timings_seconds"] = timings
    results["total_elapsed_seconds"] = round(time.perf_counter() - total_start, 3)

    with TABLES_JSON.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"Saved tables data to {TABLES_JSON} (total {results['total_elapsed_seconds']:.2f} s)")


if __name__ == "__main__":
    main()
