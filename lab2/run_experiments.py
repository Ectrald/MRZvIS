from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from hopfield import ContinuousHopfieldNetwork
from patterns import (
    apply_erasure_noise,
    apply_flip_noise,
    build_correlated_patterns,
    generate_random_patterns,
    load_standard_patterns,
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
            "legend.fontsize": 9.0,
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


def exp_a1_train_vs_m_n() -> dict[str, object]:
    sizes = [25, 36, 49, 64]
    m_values = [2, 4, 6, 8, 10, 12, 14, 16]
    trials = 5
    rng = np.random.default_rng(101)
    records: dict[str, list[dict[str, float]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for size, marker in zip(sizes, markers, strict=True):
        series: list[dict[str, float]] = []
        valid_m: list[int] = []
        valid_load: list[float] = []
        mean_epochs: list[float] = []
        for m in m_values:
            if m > int(size * 0.55):
                continue
            ep_list: list[int] = []
            upd_list: list[int] = []
            t_list: list[float] = []
            conv_count = 0
            for _ in range(trials):
                pats = generate_random_patterns(m, size, rng)
                net = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
                res = net.train_delta_projection(
                    pats,
                    learning_rate=0.4,
                    max_epochs=400,
                    target_tol=0.05,
                    use_multiplicity=False,
                )
                ep_list.append(res.epochs)
                upd_list.append(res.weight_updates)
                t_list.append(res.elapsed_seconds * 1000.0)
                if res.converged:
                    conv_count += 1
            mean_ep = float(np.mean(ep_list))
            series.append(
                {
                    "M": m,
                    "load": round(m / size, 4),
                    "mean_epochs": round(mean_ep, 2),
                    "mean_updates": round(float(np.mean(upd_list)), 1),
                    "mean_time_ms": round(float(np.mean(t_list)), 2),
                    "converged_ratio": round(conv_count / trials, 2),
                }
            )
            valid_m.append(m)
            valid_load.append(m / size)
            mean_epochs.append(mean_ep)
        records[str(size)] = series
        ax1.plot(valid_m, mean_epochs, marker=marker, linewidth=1.8, label=f"$N = {size}$")
        ax2.plot(valid_load, mean_epochs, marker=marker, linewidth=1.8, label=f"$N = {size}$")

    ax1.set_xlabel("Количество эталонных образов $M$")
    ax1.set_ylabel("Число эпох обучения $T_{\\mathrm{train}}$")
    ax1.set_title("(а) Зависимость $T_{\\mathrm{train}}(M)$")
    ax1.grid(True)
    ax1.legend()

    ax2.set_xlabel("Относительная загрузка сети $M / N$")
    ax2.set_ylabel("Число эпох обучения $T_{\\mathrm{train}}$")
    ax2.set_title("(б) Зависимость $T_{\\mathrm{train}}(M / N)$")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_a1_train_vs_m_n")
    return {"sizes": sizes, "records": records}


def exp_a2_train_vs_m_lr() -> dict[str, object]:
    size = 49
    m_values = [2, 4, 6, 8, 10, 12, 14, 16, 18]
    lrs = [0.2, 0.4, 0.6, 0.8]
    trials = 5
    rng = np.random.default_rng(202)
    pattern_sets = {
        m: [generate_random_patterns(m, size, rng) for _ in range(trials)] for m in m_values
    }
    records: dict[str, list[dict[str, float]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for lr, marker in zip(lrs, markers, strict=True):
        series: list[dict[str, float]] = []
        ep_curve: list[float] = []
        upd_curve: list[float] = []
        for m in m_values:
            ep_list: list[int] = []
            upd_list: list[int] = []
            t_list: list[float] = []
            for pats in pattern_sets[m]:
                net = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
                res = net.train_delta_projection(
                    pats,
                    learning_rate=lr,
                    max_epochs=400,
                    target_tol=0.05,
                    use_multiplicity=False,
                )
                ep_list.append(res.epochs)
                upd_list.append(res.weight_updates)
                t_list.append(res.elapsed_seconds * 1000.0)
            mean_ep = float(np.mean(ep_list))
            mean_upd = float(np.mean(upd_list))
            series.append(
                {
                    "M": m,
                    "mean_epochs": round(mean_ep, 2),
                    "mean_updates": round(mean_upd, 1),
                    "mean_time_ms": round(float(np.mean(t_list)), 2),
                }
            )
            ep_curve.append(mean_ep)
            upd_curve.append(mean_upd)
        records[str(lr)] = series
        ax1.plot(m_values, ep_curve, marker=marker, linewidth=1.8, label=f"$\\eta = {lr}$")
        ax2.plot(m_values, upd_curve, marker=marker, linewidth=1.8, label=f"$\\eta = {lr}$")

    ax1.set_xlabel("Количество эталонных образов $M$ ($N = 49$)")
    ax1.set_ylabel("Число эпох обучения $T_{\\mathrm{train}}$")
    ax1.set_title("(а) Эпохи обучения при различных $\\eta$")
    ax1.grid(True)
    ax1.legend()

    ax2.set_xlabel("Количество эталонных образов $M$ ($N = 49$)")
    ax2.set_ylabel("Суммарное число коррекций весов")
    ax2.set_title("(б) Общее число обновлений матрицы $W$")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_a2_train_vs_m_lr")
    return {"size": size, "lrs": lrs, "records": records}


def exp_b1_relax_vs_noise_m() -> dict[str, object]:
    size = 49
    m_values = [3, 6, 9, 12]
    noise_levels = [round(x * 0.05, 2) for x in range(21)]
    samples_per_pattern = 8
    rng = np.random.default_rng(303)
    records: dict[str, list[dict[str, float]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for m, marker in zip(m_values, markers, strict=True):
        pats = generate_random_patterns(m, size, rng)
        net = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
        net.train_delta_projection(pats, learning_rate=0.4, max_epochs=500, target_tol=0.05)

        series: list[dict[str, float]] = []
        sweeps_curve: list[float] = []
        acc_curve: list[float] = []

        for noise in noise_levels:
            sweeps_list: list[int] = []
            updates_list: list[int] = []
            exact_hits = 0
            neg_hits = 0
            total = m * samples_per_pattern
            for idx in range(m):
                for _ in range(samples_per_pattern):
                    query = apply_flip_noise(pats[idx], noise, rng)
                    res, matched, kind = net.recognize(query, pats)
                    sweeps_list.append(res.sweeps)
                    updates_list.append(res.neuron_updates)
                    if matched == idx and kind == "exact":
                        exact_hits += 1
                    elif matched == idx and kind == "negative":
                        neg_hits += 1
            mean_sw = float(np.mean(sweeps_list))
            exact_rate = 100.0 * exact_hits / total
            neg_rate = 100.0 * neg_hits / total
            series.append(
                {
                    "noise_pct": round(noise * 100.0, 1),
                    "mean_sweeps": round(mean_sw, 2),
                    "mean_neuron_updates": round(float(np.mean(updates_list)), 1),
                    "exact_pct": round(exact_rate, 1),
                    "negative_pct": round(neg_rate, 1),
                }
            )
            sweeps_curve.append(mean_sw)
            acc_curve.append(exact_rate)

        records[str(m)] = series
        x_pct = [n * 100.0 for n in noise_levels]
        ax1.plot(
            x_pct, sweeps_curve, marker=marker, markersize=4.5, linewidth=1.7, label=f"$M = {m}$"
        )
        ax2.plot(x_pct, acc_curve, marker=marker, markersize=4.5, linewidth=1.7, label=f"$M = {m}$")

    ax1.set_xlabel("Уровень инверсионного шума, %")
    ax1.set_ylabel("Среднее число проходов релаксации $T_{\\mathrm{relax}}$")
    ax1.set_title("(а) Итерации релаксации от уровня шума")
    ax1.grid(True)
    ax1.legend()

    ax2.set_xlabel("Уровень инверсионного шума, %")
    ax2.set_ylabel("Точность восстановления $+\\mathbf{x}^{(k)}$, %")
    ax2.set_title("(б) Точность прямого распознавания")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_b1_relax_vs_noise_m")
    return {"size": size, "m_values": m_values, "records": records}


def exp_b2_relax_vs_noise_beta() -> dict[str, object]:
    size = 49
    m = 6
    betas = [1.5, 2.0, 3.0, 5.0]
    flip_levels = [round(x * 0.1, 2) for x in range(11)]
    erase_levels = [round(x * 0.1, 2) for x in range(10)]
    samples_per_pattern = 8
    rng = np.random.default_rng(404)
    pats = generate_random_patterns(m, size, rng)

    base_net = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
    base_net.train_delta_projection(pats, learning_rate=0.4, max_epochs=500, target_tol=0.05)
    trained_weights = base_net.weights.copy()

    flip_records: dict[str, list[dict[str, float]]] = {}
    erase_records: dict[str, list[dict[str, float]]] = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D"]

    for beta, marker in zip(betas, markers, strict=True):
        net = ContinuousHopfieldNetwork(size=size, beta=beta, relax_tol=1e-4)
        net.weights = trained_weights.copy()

        f_series: list[dict[str, float]] = []
        f_sweeps: list[float] = []
        for noise in flip_levels:
            sw_list: list[int] = []
            for idx in range(m):
                for _ in range(samples_per_pattern):
                    query = apply_flip_noise(pats[idx], noise, rng)
                    res = net.relax(query)
                    sw_list.append(res.sweeps)
            mean_sw = float(np.mean(sw_list))
            f_series.append(
                {"noise_pct": round(noise * 100.0, 1), "mean_sweeps": round(mean_sw, 2)}
            )
            f_sweeps.append(mean_sw)
        flip_records[str(beta)] = f_series

        e_series: list[dict[str, float]] = []
        e_sweeps: list[float] = []
        for erase in erase_levels:
            sw_list = []
            for idx in range(m):
                for _ in range(samples_per_pattern):
                    query = apply_erasure_noise(pats[idx], erase, rng)
                    res = net.relax(query)
                    sw_list.append(res.sweeps)
            mean_sw = float(np.mean(sw_list))
            e_series.append(
                {"erasure_pct": round(erase * 100.0, 1), "mean_sweeps": round(mean_sw, 2)}
            )
            e_sweeps.append(mean_sw)
        erase_records[str(beta)] = e_series

        ax1.plot(
            [n * 100.0 for n in flip_levels],
            f_sweeps,
            marker=marker,
            linewidth=1.8,
            label=f"$\\beta = {beta}$",
        )
        ax2.plot(
            [n * 100.0 for n in erase_levels],
            e_sweeps,
            marker=marker,
            linewidth=1.8,
            label=f"$\\beta = {beta}$",
        )

    ax1.set_xlabel("Инверсионный шум ($+1 \\leftrightarrow -1$), %")
    ax1.set_ylabel("Среднее число проходов релаксации $T_{\\mathrm{relax}}$")
    ax1.set_title("(а) Инверсионный шум при различных $\\beta$")
    ax1.grid(True)
    ax1.legend()

    ax2.set_xlabel("Доля стёртых компонент (значение $0$), %")
    ax2.set_ylabel("Среднее число проходов релаксации $T_{\\mathrm{relax}}$")
    ax2.set_title("(б) Шум стирания (нули) при различных $\\beta$")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_b2_relax_vs_noise_beta")
    return {"size": size, "M": m, "betas": betas, "flip": flip_records, "erasure": erase_records}


def exp_c1_capacity_comparison() -> dict[str, object]:
    size = 49
    m_values = [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32]
    trials = 4
    rng = np.random.default_rng(505)
    methods = ["hebb", "projection", "delta_projection"]
    method_labels = {
        "hebb": "Правило Хебба",
        "projection": "Метод проекций ($w_{ii}=0$)",
        "delta_projection": "Метод дельта-проекций ($w_{ii}=0$)",
    }
    records: dict[str, list[dict[str, float]]] = {m_name: [] for m_name in methods}

    for m in m_values:
        clean_acc = {name: [] for name in methods}
        noisy_acc = {name: [] for name in methods}
        for _ in range(trials):
            pats = generate_random_patterns(m, size, rng)
            for name in methods:
                net = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
                if name == "hebb":
                    res = net.train_hebb(pats)
                elif name == "projection":
                    res = net.train_projection(pats)
                else:
                    res = net.train_delta_projection(
                        pats,
                        learning_rate=0.4,
                        max_epochs=350,
                        target_tol=0.05,
                        use_multiplicity=False,
                    )
                clean_acc[name].append(100.0 * res.recalled_count / m)
                hits = 0
                probes = 3
                for idx in range(m):
                    for _ in range(probes):
                        query = apply_flip_noise(pats[idx], 0.15, rng)
                        _, matched, kind = net.recognize(query, pats)
                        if matched == idx and kind == "exact":
                            hits += 1
                noisy_acc[name].append(100.0 * hits / (m * probes))

        for name in methods:
            records[name].append(
                {
                    "M": m,
                    "load": round(m / size, 3),
                    "clean_pct": round(float(np.mean(clean_acc[name])), 1),
                    "noisy15_pct": round(float(np.mean(noisy_acc[name])), 1),
                }
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^"]
    loads = [m / size for m in m_values]

    for name, marker in zip(methods, markers, strict=True):
        c_vals = [row["clean_pct"] for row in records[name]]
        n_vals = [row["noisy15_pct"] for row in records[name]]
        ax1.plot(loads, c_vals, marker=marker, linewidth=1.8, label=method_labels[name])
        ax2.plot(loads, n_vals, marker=marker, linewidth=1.8, label=method_labels[name])

    ax1.axvline(
        0.138, color="#888888", linestyle=":", linewidth=1.2, label="Предел Хебба ($0.138$)"
    )
    ax1.set_xlabel("Относительная загрузка $M / N$ ($N = 49$)")
    ax1.set_ylabel("Доля запомненных эталонов, %")
    ax1.set_title("(а) Точное запоминание чистых образов")
    ax1.set_ylim(-5, 105)
    ax1.grid(True)
    ax1.legend(loc="lower left")

    ax2.axvline(
        0.138, color="#888888", linestyle=":", linewidth=1.2, label="Предел Хебба ($0.138$)"
    )
    ax2.set_xlabel("Относительная загрузка $M / N$ ($N = 49$)")
    ax2.set_ylabel("Точность распознавания при 15% шума, %")
    ax2.set_title("(б) Помехоустойчивость при 15% шума")
    ax2.set_ylim(-5, 105)
    ax2.grid(True)
    ax2.legend(loc="lower left")

    fig.tight_layout()
    save_figure(fig, "exp_c1_capacity_comparison")
    return {"size": size, "m_values": m_values, "records": records}


def exp_c2_negatives_and_erasure() -> dict[str, object]:
    size = 49
    rng = np.random.default_rng(606)
    m_neg = 6
    pats_neg = generate_random_patterns(m_neg, size, rng)
    net_neg = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
    net_neg.train_delta_projection(pats_neg, learning_rate=0.4, max_epochs=500, target_tol=0.05)

    flip_levels = [round(x * 0.05, 2) for x in range(21)]
    samples = 12
    neg_records: list[dict[str, float]] = []

    for noise in flip_levels:
        exact_cnt = 0
        neg_cnt = 0
        other_cnt = 0
        total = m_neg * samples
        for idx in range(m_neg):
            for _ in range(samples):
                query = apply_flip_noise(pats_neg[idx], noise, rng)
                _, matched, kind = net_neg.recognize(query, pats_neg)
                if matched == idx and kind == "exact":
                    exact_cnt += 1
                elif matched == idx and kind == "negative":
                    neg_cnt += 1
                else:
                    other_cnt += 1
        neg_records.append(
            {
                "noise_pct": round(noise * 100.0, 1),
                "exact_pct": round(100.0 * exact_cnt / total, 1),
                "negative_pct": round(100.0 * neg_cnt / total, 1),
                "other_pct": round(100.0 * other_cnt / total, 1),
            }
        )

    m_list = [3, 6, 9, 12]
    erase_levels = [round(x * 0.1, 2) for x in range(10)]
    erase_records: dict[str, list[dict[str, float]]] = {}

    for m in m_list:
        pats = generate_random_patterns(m, size, rng)
        net = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
        net.train_delta_projection(pats, learning_rate=0.4, max_epochs=500, target_tol=0.05)
        series: list[dict[str, float]] = []
        for erase in erase_levels:
            hits = 0
            total = m * 10
            for idx in range(m):
                for _ in range(10):
                    query = apply_erasure_noise(pats[idx], erase, rng)
                    _, matched, kind = net.recognize(query, pats)
                    if matched == idx and kind == "exact":
                        hits += 1
            series.append(
                {
                    "erasure_pct": round(erase * 100.0, 1),
                    "exact_pct": round(100.0 * hits / total, 1),
                }
            )
        erase_records[str(m)] = series

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x_flip = [row["noise_pct"] for row in neg_records]
    ax1.plot(
        x_flip,
        [row["exact_pct"] for row in neg_records],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="Эталон $+\\mathbf{x}^{(k)}$",
    )
    ax1.plot(
        x_flip,
        [row["negative_pct"] for row in neg_records],
        marker="s",
        markersize=4,
        linewidth=1.8,
        label="Негатив $-\\mathbf{x}^{(k)}$",
    )
    ax1.plot(
        x_flip,
        [row["other_pct"] for row in neg_records],
        marker="^",
        markersize=4,
        linewidth=1.6,
        linestyle="--",
        label="Другой / ложный аттрактор",
    )
    ax1.axvline(50.0, color="#888888", linestyle=":", linewidth=1.2)
    ax1.set_xlabel("Доля инвертированных компонент, %")
    ax1.set_ylabel("Вероятность исхода релаксации, %")
    ax1.set_title("(а) Сходимость к эталонам и их негативам ($M=6$)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True)
    ax1.legend()

    markers = ["o", "s", "^", "D"]
    x_erase = [e * 100.0 for e in erase_levels]
    for m, marker in zip(m_list, markers, strict=True):
        ax2.plot(
            x_erase,
            [row["exact_pct"] for row in erase_records[str(m)]],
            marker=marker,
            linewidth=1.8,
            label=f"$M = {m}$",
        )
    ax2.set_xlabel("Доля стёртых компонент (значение $0$), %")
    ax2.set_ylabel("Точность восстановления $+\\mathbf{x}^{(k)}$, %")
    ax2.set_title("(б) Устойчивость к шуму стирания (нули)")
    ax2.set_ylim(-5, 105)
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_c2_negatives_and_erasure")
    return {"negatives": neg_records, "erasure": erase_records}


def exp_d1_energy_dynamics() -> dict[str, object]:
    labels, patterns = load_standard_patterns(["E", "H", "O", "T", "X", "Z"])
    net = ContinuousHopfieldNetwork(size=patterns.shape[1], beta=3.0, relax_tol=1e-4)
    train_res = net.train_delta_projection(patterns, learning_rate=0.4, max_epochs=500)
    rng = np.random.default_rng(707)

    target = patterns[0]
    cases = [
        ("0% (эталон E)", target),
        ("15% инверсии", apply_flip_noise(target, 0.15, rng)),
        ("30% инверсии", apply_flip_noise(target, 0.30, rng)),
        ("45% инверсии", apply_flip_noise(target, 0.45, rng)),
        ("85% инверсии (близко к -E)", apply_flip_noise(target, 0.85, rng)),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "^", "D", "v"]
    records: list[dict[str, object]] = []

    for (title, query), marker in zip(cases, markers, strict=True):
        res = net.relax(query, track_history=True)
        steps_e = list(range(len(res.energy_history)))
        steps_d = list(range(1, len(res.delta_history) + 1))
        ax1.plot(
            steps_e, res.energy_history, marker=marker, markersize=4, linewidth=1.7, label=title
        )
        ax2.semilogy(
            steps_d,
            res.delta_history,
            marker=marker,
            markersize=4,
            linewidth=1.7,
            label=title,
        )
        monotonic = all(
            res.energy_history[i + 1] <= res.energy_history[i] + 1e-10
            for i in range(len(res.energy_history) - 1)
        )
        records.append(
            {
                "case": title,
                "sweeps": res.sweeps,
                "neuron_updates": res.neuron_updates,
                "initial_energy": round(res.energy_history[0], 4),
                "final_energy": round(res.final_energy, 4),
                "monotonic_energy": monotonic,
                "stop_reason": res.stop_reason,
            }
        )

    ax1.set_xlabel("Номер асинхронного прохода $t$")
    ax1.set_ylabel("Энергия Ляпунова $E(\\mathbf{y}(t))$")
    ax1.set_title("(а) Монотонное убывание функции энергии")
    ax1.grid(True)
    ax1.legend(fontsize=8.2)

    ax2.axhline(
        1e-4, color="#cc3333", linestyle=":", linewidth=1.2, label="Порог $\\varepsilon = 10^{-4}$"
    )
    ax2.set_xlabel("Номер асинхронного прохода $t$")
    ax2.set_ylabel("$\\max_i |y_i(t) - y_i(t-1)|$")
    ax2.set_title("(б) Сходимость вектора состояний")
    ax2.grid(True, which="both")
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    save_figure(fig, "exp_d1_energy_dynamics")
    return {
        "glyphs": labels,
        "train_epochs": train_res.epochs,
        "train_time_ms": round(train_res.elapsed_seconds * 1000.0, 2),
        "cases": records,
    }


def exp_d2_visual_gallery() -> dict[str, object]:
    labels, patterns = load_standard_patterns(["E", "H", "O", "T", "X", "Z"])
    net = ContinuousHopfieldNetwork(size=patterns.shape[1], beta=3.0, relax_tol=1e-4)
    net.train_delta_projection(patterns, learning_rate=0.4, max_epochs=500)
    rng = np.random.default_rng(808)

    show_glyphs = ["E", "H", "O", "X"]
    col_titles = [
        "Эталон",
        "Шум 20%",
        "Восст. (шум)",
        "Стирание 35%",
        "Восст. (0)",
        "Негатив",
        "Восст. (-1)",
    ]
    cmap = ListedColormap(["#f4f4f4", "#9aa5b1", "#1d3557"])

    fig, axes = plt.subplots(len(show_glyphs), len(col_titles), figsize=(11.5, 6.2))
    gallery_summary: list[dict[str, object]] = []

    for r_idx, glyph in enumerate(show_glyphs):
        p_idx = labels.index(glyph)
        orig = patterns[p_idx]
        noisy_flip = apply_flip_noise(orig, 0.20, rng)
        rec_flip, m_flip, k_flip = net.recognize(noisy_flip, patterns)
        noisy_erase = apply_erasure_noise(orig, 0.35, rng)
        rec_erase, m_erase, k_erase = net.recognize(noisy_erase, patterns)
        neg_in = -orig
        rec_neg, m_neg, k_neg = net.recognize(neg_in, patterns)

        row_vectors = [
            orig,
            noisy_flip,
            rec_flip.bipolar_state,
            noisy_erase,
            rec_erase.bipolar_state,
            neg_in,
            rec_neg.bipolar_state,
        ]
        for c_idx, vec in enumerate(row_vectors):
            ax = axes[r_idx, c_idx]
            ax.imshow(vec.reshape(7, 7), cmap=cmap, vmin=-1.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.7)
                spine.set_color("#555555")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.2)
            if c_idx == 0:
                ax.set_ylabel(f"«{glyph}»", fontsize=10, rotation=0, labelpad=18, va="center")

        gallery_summary.append(
            {
                "glyph": glyph,
                "flip_matched": labels[m_flip] if m_flip is not None else "None",
                "flip_kind": k_flip,
                "flip_sweeps": rec_flip.sweeps,
                "erasure_matched": labels[m_erase] if m_erase is not None else "None",
                "erasure_kind": k_erase,
                "erasure_sweeps": rec_erase.sweeps,
                "negative_matched": labels[m_neg] if m_neg is not None else "None",
                "negative_kind": k_neg,
                "negative_sweeps": rec_neg.sweeps,
            }
        )

    fig.tight_layout()
    save_figure(fig, "exp_d2_visual_gallery")
    return {"gallery": gallery_summary}


def exp_d3_multiplicity() -> dict[str, object]:
    labels, corr_patterns = build_correlated_patterns(size=49, seed=13)
    epoch_budgets = [2, 3, 4, 5, 6, 8, 12, 20]
    without_mult: list[dict[str, object]] = []
    with_mult: list[dict[str, object]] = []

    for budget in epoch_budgets:
        net_no = ContinuousHopfieldNetwork(size=49, beta=3.0, relax_tol=1e-4)
        res_no = net_no.train_delta_projection(
            corr_patterns,
            learning_rate=0.4,
            max_epochs=budget,
            target_tol=0.05,
            use_multiplicity=False,
        )
        without_mult.append(
            {
                "budget": budget,
                "epochs": res_no.epochs,
                "recalled": res_no.recalled_count,
                "total": res_no.total_patterns,
                "recall_pct": round(100.0 * res_no.recalled_count / res_no.total_patterns, 1),
                "max_field_error": round(res_no.max_field_error, 4),
            }
        )

        net_yes = ContinuousHopfieldNetwork(size=49, beta=3.0, relax_tol=1e-4)
        res_yes = net_yes.train_delta_projection(
            corr_patterns,
            learning_rate=0.4,
            max_epochs=budget,
            target_tol=0.05,
            use_multiplicity=True,
            max_multiplicity=5,
        )
        with_mult.append(
            {
                "budget": budget,
                "epochs": res_yes.epochs,
                "recalled": res_yes.recalled_count,
                "total": res_yes.total_patterns,
                "recall_pct": round(100.0 * res_yes.recalled_count / res_yes.total_patterns, 1),
                "max_field_error": round(res_yes.max_field_error, 4),
                "multiplicities": list(res_yes.multiplicities),
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(
        epoch_budgets,
        [r["recall_pct"] for r in without_mult],
        marker="o",
        linewidth=1.8,
        label="Без кратных вхождений",
    )
    ax1.plot(
        epoch_budgets,
        [r["recall_pct"] for r in with_mult],
        marker="s",
        linewidth=1.8,
        label="С кратными вхождениями",
    )
    ax1.set_xlabel("Базовый бюджет эпох $T_{\\mathrm{base}}$")
    ax1.set_ylabel("Доля запомненных образов, %")
    ax1.set_title("(а) Полнота запоминания коррелированной выборки")
    ax1.set_ylim(-5, 108)
    ax1.grid(True)
    ax1.legend()

    ax2.plot(
        epoch_budgets,
        [r["max_field_error"] for r in without_mult],
        marker="o",
        linewidth=1.8,
        label="Без кратных вхождений",
    )
    ax2.plot(
        epoch_budgets,
        [r["max_field_error"] for r in with_mult],
        marker="s",
        linewidth=1.8,
        label="С кратными вхождениями",
    )
    ax2.set_xlabel("Базовый бюджет эпох $T_{\\mathrm{base}}$")
    ax2.set_ylabel("Максимальная невязка поля $\\max |x_i - s_i|$")
    ax2.set_title("(б) Ошибка локального поля")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "exp_d3_multiplicity")
    return {
        "labels": labels,
        "without_multiplicity": without_mult,
        "with_multiplicity": with_mult,
    }


def main() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-mrzvis")
    configure_matplotlib()
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()
    timings: dict[str, float] = {}
    results: dict[str, object] = {}

    experiments = [
        ("exp_a1_train_vs_m_n", exp_a1_train_vs_m_n),
        ("exp_a2_train_vs_m_lr", exp_a2_train_vs_m_lr),
        ("exp_b1_relax_vs_noise_m", exp_b1_relax_vs_noise_m),
        ("exp_b2_relax_vs_noise_beta", exp_b2_relax_vs_noise_beta),
        ("exp_c1_capacity_comparison", exp_c1_capacity_comparison),
        ("exp_c2_negatives_and_erasure", exp_c2_negatives_and_erasure),
        ("exp_d1_energy_dynamics", exp_d1_energy_dynamics),
        ("exp_d2_visual_gallery", exp_d2_visual_gallery),
        ("exp_d3_multiplicity", exp_d3_multiplicity),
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
