from __future__ import annotations

import json
import math
import os
import time
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bmp_io import read_bmp, write_bmp
from image_data import (
    compute_compression_ratio,
    create_training_blocks,
    reconstruct_image_from_blocks,
)
from network import LinearRecirculationNetwork, NumpyRecirculationNetwork


def setup_plotting_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "figure.titlesize": 13,
        "grid.color": "#dcdcdc",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })


def run_baseline_timings(
    image_dict_raw: dict[str, tuple[int, int, list]],
    p: int = 16,
    lr: float = 0.001,
    target_sse: float = 200.0,
    max_epochs: int = 200,
) -> dict:
    """Measures baseline training and reconstruction times for Section 8."""
    print("[*] Running Baseline Timing Measurements...")
    results = {}

    for name, (w, h, pixels) in image_dict_raw.items():
        vectors, meta, q, n = create_training_blocks(pixels, 4, 4)
        z = compute_compression_ratio(q, n, p)

        # NumPy backend timing
        net_np = NumpyRecirculationNetwork(input_size=n, hidden_size=p, learning_rate=lr, seed=42)
        t0 = time.perf_counter()
        res_np = net_np.train(vectors, max_epochs=max_epochs, target_error=target_sse)
        t_train_np = time.perf_counter() - t0

        t1 = time.perf_counter()
        _, recon_xx = net_np.predict_all(vectors)
        _ = reconstruct_image_from_blocks(recon_xx, meta, h, w, 3)
        t_recon_np = time.perf_counter() - t1

        # Pure Python backend timing (for reference comparison on smooth & texture, or all if fast)
        net_py = LinearRecirculationNetwork(input_size=n, hidden_size=p, learning_rate=lr, seed=42)
        t2 = time.perf_counter()
        res_py = net_py.train(vectors, max_epochs=max_epochs, target_error=target_sse)
        t_train_py = time.perf_counter() - t2

        t3 = time.perf_counter()
        _, recon_xx_py = net_py.predict_all(vectors)
        _ = reconstruct_image_from_blocks(recon_xx_py, meta, h, w, 3)
        t_recon_py = time.perf_counter() - t3

        print(
            f"    {name}.bmp: epochs={res_np['epochs']}, E={res_np['final_sse']:.2f}, "
            f"t_np={t_train_np:.3f}s (rec {t_recon_np:.3f}s), "
            f"t_py={t_train_py:.3f}s (rec {t_recon_py:.3f}s)"
        )
        results[name] = {
            "q": q,
            "n": n,
            "p": p,
            "z_ratio": z,
            "epochs": res_np["epochs"],
            "reached": res_np["reached_target"],
            "final_sse": res_np["final_sse"],
            "final_rmse": res_np["final_rmse"],
            "final_psnr": res_np["final_psnr"],
            "t_train_np": t_train_np,
            "t_recon_np": t_recon_np,
            "t_train_py": t_train_py,
            "t_recon_py": t_recon_py,
            "py_epochs": res_py["epochs"],
            "py_final_sse": res_py["final_sse"],
        }

    return results


def experiment_1_learning_rate(
    image_dict: dict[str, list[list[float]]],
    n: int,
    p: int = 16,
    target_sse: float = 200.0,
    max_epochs: int = 250,
) -> dict:
    """Family A: Iterations vs Learning Rate alpha across all 3 image types."""
    print("[*] Running Experiment 1 (Family A): Learning Rate study...")
    rates = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03]
    results = []

    for lr in rates:
        row: dict[str, object] = {"alpha": lr}
        summary_parts = []
        for name, vectors in image_dict.items():
            net = NumpyRecirculationNetwork(input_size=n, hidden_size=p, learning_rate=lr, seed=42)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = net.train(vectors, max_epochs=max_epochs, target_error=target_sse)
            sse = float(res["final_sse"])
            diverged = (not math.isfinite(sse)) or sse > 1e8
            reached = bool(res["reached_target"]) and not diverged
            row[name] = {
                "epochs": int(res["epochs"]),
                "reached": reached,
                "diverged": diverged,
                "final_sse": None if diverged else sse,
                "final_psnr": None if diverged else float(res["final_psnr"]),
            }
            if diverged:
                summary_parts.append(f"{name}=div")
            elif reached:
                summary_parts.append(f"{name}={res['epochs']}")
            else:
                summary_parts.append(f"{name}=>{res['epochs']}")
        print(f"    alpha={lr:0.4f} -> " + ", ".join(summary_parts))
        results.append(row)

    return {
        "target_sse": target_sse,
        "max_epochs": max_epochs,
        "results": results,
    }


def experiment_2_compression_ratio(
    image_dict: dict[str, list[list[float]]],
    q: int,
    n: int,
    lr: float = 0.001,
    target_sse: float = 200.0,
    max_epochs: int = 250,
) -> dict:
    """Family B: Iterations and Final Error vs Compression Ratio Z (hidden size p)."""
    print("[*] Running Experiment 2 (Family B): Compression Ratio Z (p) study...")
    p_values = [4, 8, 12, 16, 20, 24, 32]
    results = []

    for p in p_values:
        z = compute_compression_ratio(q, n, p)
        row: dict[str, object] = {"p": p, "z_ratio": z}
        summary_parts = []
        for name, vectors in image_dict.items():
            net = NumpyRecirculationNetwork(input_size=n, hidden_size=p, learning_rate=lr, seed=42)
            res = net.train(vectors, max_epochs=max_epochs, target_error=target_sse)
            row[name] = {
                "epochs": int(res["epochs"]),
                "reached": bool(res["reached_target"]),
                "final_sse": float(res["final_sse"]),
                "final_psnr": float(res["final_psnr"]),
            }
            status = str(res["epochs"]) if res["reached_target"] else f"—(E={res['final_sse']:.1f})"
            summary_parts.append(f"{name}={status}")
        print(f"    p={p:2d}, Z={z:5.2f} -> " + ", ".join(summary_parts))
        results.append(row)

    return {
        "target_sse": target_sse,
        "max_epochs": max_epochs,
        "results": results,
    }


def experiment_3_image_types(
    image_dict: dict[str, list[list[float]]],
    n: int,
    p: int = 16,
    lr: float = 0.001,
    max_epochs: int = 100,
    target_sse: float = 200.0,
) -> dict:
    """Family C: Iterations and Error Dynamics vs Image Type."""
    print("[*] Running Experiment 3 (Family C): Image Types study...")
    results = {}

    for name, vecs in image_dict.items():
        net = NumpyRecirculationNetwork(input_size=n, hidden_size=p, learning_rate=lr, seed=42)
        res = net.train(vecs, max_epochs=max_epochs, target_error=target_sse)
        print(
            f"    image='{name}' -> epochs={res['epochs']}, reached={res['reached_target']}, "
            f"SSE={res['final_sse']:.2f}, PSNR={res['final_psnr']:.2f}dB"
        )
        results[name] = {
            "epochs": res["epochs"],
            "reached": res["reached_target"],
            "final_sse": res["final_sse"],
            "final_rmse": res["final_rmse"],
            "final_psnr": res["final_psnr"],
            "history_sse": res["history_sse"],
            "history_psnr": res["history_psnr"],
        }

    return {
        "target_sse": target_sse,
        "results": results,
    }


def experiment_4_target_error(
    image_dict: dict[str, list[list[float]]],
    n: int,
    p: int = 16,
    lr: float = 0.001,
    max_epochs: int = 250,
) -> dict:
    """Family D: Iterations vs Target Error E_max across all 3 image types."""
    print("[*] Running Experiment 4 (Family D): Target Error E_max study...")
    e_targets = [2000.0, 1000.0, 600.0, 400.0, 300.0, 200.0, 150.0, 100.0, 50.0, 25.0]
    results = []

    for e_max in e_targets:
        row: dict[str, object] = {"e_max": e_max}
        summary_parts = []
        for name, vectors in image_dict.items():
            net = NumpyRecirculationNetwork(input_size=n, hidden_size=p, learning_rate=lr, seed=42)
            res = net.train(vectors, max_epochs=max_epochs, target_error=e_max)
            row[name] = {
                "epochs": int(res["epochs"]),
                "reached": bool(res["reached_target"]),
                "final_sse": float(res["final_sse"]),
            }
            status = str(res["epochs"]) if res["reached_target"] else "—"
            summary_parts.append(f"{name}={status}")
        print(f"    E_max={e_max:6.1f} -> " + ", ".join(summary_parts))
        results.append(row)

    return {
        "max_epochs": max_epochs,
        "results": results,
    }


def generate_plots(
    exp1: dict,
    exp2: dict,
    exp3: dict,
    exp4: dict,
    output_dir: str = "doc/figures",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    styles = {
        "smooth": ("Гладкое (smooth.bmp)", "#1f77b4", "o", "-"),
        "texture": ("Текстурированное (texture.bmp)", "#2ca02c", "^", "-."),
        "geometric": ("Геометрическое (geometric.bmp)", "#d62728", "s", "--"),
    }

    # 1. Family A: Iterations vs Learning Rate alpha
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    for key, (label, color, marker, ls) in styles.items():
        xs = []
        ys = []
        for r in exp1["results"]:
            info = r[key]
            if info["reached"]:
                xs.append(r["alpha"])
                ys.append(info["epochs"])
        ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, linewidth=2, markersize=5.5, label=label)
    ax.set_xlabel(r"Коэффициент обучения $\alpha$")
    ax.set_ylabel(r"Число эпох до достижения $E_{\max}$")
    ax.set_title(rf"Семейство A: зависимость числа эпох $T$ от $\alpha$ ($E_{{\max}} = {int(exp1['target_sse'])}$)")
    ax.set_yscale("log")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q1_learning_rate.pdf"))
    fig.savefig(os.path.join(output_dir, "q1_learning_rate.png"))
    plt.close(fig)

    # 2a. Family B (plot 1): Iterations vs Compression Ratio Z
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    for key, (label, color, marker, ls) in styles.items():
        xs = []
        ys = []
        for r in exp2["results"]:
            info = r[key]
            if info["reached"]:
                xs.append(r["z_ratio"])
                ys.append(info["epochs"])
        ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, linewidth=2, markersize=5.5, label=label)
    ax.set_xlabel(r"Коэффициент сжатия $Z$")
    ax.set_ylabel(r"Число эпох до достижения $E_{\max}$")
    ax.set_title(rf"Семейство B: зависимость $T$ от $Z$ ($E_{{\max}} = {int(exp2['target_sse'])}$)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q2_compression_ratio.pdf"))
    fig.savefig(os.path.join(output_dir, "q2_compression_ratio.png"))
    plt.close(fig)

    # 2b. Family B (plot 2): Final SSE vs Compression Ratio Z
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    for key, (label, color, marker, ls) in styles.items():
        xs = [r["z_ratio"] for r in exp2["results"]]
        ys = [r[key]["final_sse"] for r in exp2["results"]]
        ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, linewidth=2, markersize=5.5, label=label)
    ax.axhline(y=exp2["target_sse"], color="#555555", linestyle=":", linewidth=1.4, label=rf"Порог $E_{{\max}} = {int(exp2['target_sse'])}$")
    ax.set_xlabel(r"Коэффициент сжатия $Z$")
    ax.set_ylabel(r"Итоговая суммарная ошибка $E$ (SSE)")
    ax.set_title(r"Зависимость итоговой ошибки $E$ от коэффициента сжатия $Z$")
    ax.set_yscale("log")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q2_error_vs_z.pdf"))
    fig.savefig(os.path.join(output_dir, "q2_error_vs_z.png"))
    plt.close(fig)

    # 3. Family C: Image Types (Bar chart of epochs + Convergence curves)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=300)

    order = ["smooth", "texture", "geometric"]
    bar_labels = ["smooth.bmp", "texture.bmp", "geometric.bmp"]
    bar_colors = [styles[k][1] for k in order]
    bar_epochs = [exp3["results"][k]["epochs"] for k in order]

    bars = ax1.bar(bar_labels, bar_epochs, color=bar_colors, width=0.55)
    for bar, val in zip(bars, bar_epochs):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.8, str(val), ha="center", va="bottom", fontsize=10)
    ax1.set_ylabel(r"Число эпох $T$")
    ax1.set_title(rf"(а) Число эпох до порога $E_{{\max}} = {int(exp3['target_sse'])}$")
    ax1.set_ylim(0, max(bar_epochs) * 1.15)
    ax1.grid(True, axis="y")

    for key in order:
        label, color, _, ls = styles[key]
        history = exp3["results"][key]["history_sse"]
        ax2.plot(range(1, len(history) + 1), history, label=label, color=color, linestyle=ls, linewidth=2)
    ax2.axhline(y=exp3["target_sse"], color="#555555", linestyle=":", linewidth=1.2, label=rf"Порог $E_{{\max}} = {int(exp3['target_sse'])}$")
    ax2.set_xlabel(r"Номер эпохи обучения $t$")
    ax2.set_ylabel(r"Суммарная ошибка $E$ (SSE)")
    ax2.set_yscale("log")
    ax2.set_title(r"(б) Динамика снижения ошибки $E(t)$")
    ax2.grid(True, which="both")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q3_image_types.pdf"))
    fig.savefig(os.path.join(output_dir, "q3_image_types.png"))
    plt.close(fig)

    # 4. Family D: Iterations vs Target Error E_max
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    for key, (label, color, marker, ls) in styles.items():
        xs = []
        ys = []
        for r in exp4["results"]:
            info = r[key]
            if info["reached"]:
                xs.append(r["e_max"])
                ys.append(info["epochs"])
        ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, linewidth=2, markersize=5.5, label=label)
    ax.set_xlabel(r"Порог допустимой ошибки $E_{\max}$ (SSE)")
    ax.set_ylabel(r"Число эпох до достижения $E_{\max}$")
    ax.set_title(r"Семейство D: зависимость числа эпох $T$ от порога ошибки $E_{\max}$")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q4_target_error.pdf"))
    fig.savefig(os.path.join(output_dir, "q4_target_error.png"))
    plt.close(fig)

    print(f"[+] All dependency plots generated in {output_dir}/")


def save_visual_reconstructions(
    image_dict_raw: dict[str, tuple[int, int, list]],
    output_dir: str = "doc/figures",
) -> dict:
    """Generates visual reconstructed images, composite comparison figure, and exact metrics."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("data/reconstructions", exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(8, 11), dpi=300)
    visual_metrics = {}

    row_idx = 0
    for name, (w, h, pixels) in image_dict_raw.items():
        vectors, meta, q, n = create_training_blocks(pixels, 4, 4)
        z = compute_compression_ratio(q, n, 16)
        net = NumpyRecirculationNetwork(input_size=n, hidden_size=16, learning_rate=0.001, seed=42)
        res = net.train(vectors, max_epochs=70)
        _, recon_xx = net.predict_all(vectors)
        recon_pixels = reconstruct_image_from_blocks(recon_xx, meta, h, w, 3)

        out_bmp_path = f"data/reconstructions/{name}_recon_p16.bmp"
        write_bmp(out_bmp_path, recon_pixels)

        visual_metrics[name] = {
            "file_size_bytes": os.path.getsize(f"data/{name}.bmp"),
            "z_ratio": z,
            "epochs": res["epochs"],
            "final_sse": res["final_sse"],
            "final_rmse": res["final_rmse"],
            "final_psnr": res["final_psnr"],
        }

        axes[row_idx, 0].imshow(pixels)
        axes[row_idx, 0].set_title(f"Исходное ({name}.bmp)")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(recon_pixels)
        axes[row_idx, 1].set_title(f"Восстановленное (PSNR={res['final_psnr']:.2f} дБ, Z={z:.2f})")
        axes[row_idx, 1].axis("off")

        row_idx += 1

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "visual_comparison.pdf"))
    fig.savefig(os.path.join(output_dir, "visual_comparison.png"))
    plt.close(fig)
    print(f"[+] Composite visual comparison saved to {output_dir}/visual_comparison.pdf")
    return visual_metrics


def main() -> None:
    print("=== Running Complete Research Experiments Suite ===")
    w_s, h_s, pix_smooth = read_bmp("data/smooth.bmp")
    w_g, h_g, pix_geom = read_bmp("data/geometric.bmp")
    w_t, h_t, pix_tex = read_bmp("data/texture.bmp")

    vec_smooth, _, q_s, n_s = create_training_blocks(pix_smooth, 4, 4)
    vec_geom, _, _, _ = create_training_blocks(pix_geom, 4, 4)
    vec_tex, _, _, _ = create_training_blocks(pix_tex, 4, 4)

    image_dict = {
        "smooth": vec_smooth,
        "geometric": vec_geom,
        "texture": vec_tex,
    }
    raw_dict = {
        "smooth": (w_s, h_s, pix_smooth),
        "geometric": (w_g, h_g, pix_geom),
        "texture": (w_t, h_t, pix_tex),
    }

    baseline = run_baseline_timings(raw_dict, p=16, lr=0.001, target_sse=200.0, max_epochs=200)
    exp1 = experiment_1_learning_rate(image_dict, n=n_s, p=16, target_sse=200.0, max_epochs=250)
    exp2 = experiment_2_compression_ratio(image_dict, q=q_s, n=n_s, lr=0.001, target_sse=200.0, max_epochs=250)
    exp3 = experiment_3_image_types(image_dict, n=n_s, p=16, lr=0.001, max_epochs=100, target_sse=200.0)
    exp4 = experiment_4_target_error(image_dict, n=n_s, p=16, lr=0.001, max_epochs=250)
    visual_metrics = save_visual_reconstructions(raw_dict, output_dir="doc/figures")

    all_data = {
        "q": q_s,
        "n": n_s,
        "baseline": baseline,
        "exp1": exp1,
        "exp2": exp2,
        "exp3": {
            "target_sse": exp3["target_sse"],
            "results": {
                k: {kk: vv for kk, vv in v.items() if kk not in ["history_sse", "history_psnr"]}
                for k, v in exp3["results"].items()
            },
        },
        "exp4": exp4,
        "visual_metrics": visual_metrics,
    }
    with open("doc/tables_data.json", "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    print("[+] Saved doc/tables_data.json")

    generate_plots(exp1, exp2, exp3, exp4, output_dir="doc/figures")
    print("=== All Research Experiments COMPLETED Successfully! ===")


if __name__ == "__main__":
    main()
