from __future__ import annotations

import argparse
import os
import sys
import tempfile

from bmp_io import read_bmp, write_bmp
from image_data import (
    compute_compression_ratio,
    create_training_blocks,
    get_max_hidden_size_for_compression,
    reconstruct_image_from_blocks,
)
from network import LinearRecirculationNetwork, NumpyRecirculationNetwork


def run_compression_pipeline(
    input_path: str,
    output_path: str,
    block_r: int = 4,
    block_m: int = 4,
    hidden_size: int = 16,
    learning_rate: float = 0.001,
    max_epochs: int = 100,
    target_error: float | None = None,
    backend: str = "pure",
    seed: int = 13,
    verbose: bool = True,
) -> dict[str, object]:
    """Runs end-to-end image compression and reconstruction pipeline."""
    # 1. Read input BMP
    width, height, pixels = read_bmp(input_path)
    if verbose:
        print(f"[*] Loaded image: {input_path} ({width}x{height}, 24-bit)")

    # 2. Extract training blocks
    vectors, metadata, q, n = create_training_blocks(pixels, block_r=block_r, block_m=block_m)
    z_ratio = compute_compression_ratio(q, n, hidden_size)
    p_max = get_max_hidden_size_for_compression(q, n)

    if verbose:
        print(f"[*] Partitioned into Q={q} blocks of size {block_r}x{block_m}")
        print(f"[*] Network architecture: input n={n}, hidden p={hidden_size}, output n={n}")
        print(f"[*] Compression ratio Z(Q, n, p) = {z_ratio:.3f} (condition Z > 1: {'PASS' if z_ratio > 1 else 'FAIL'})")
        print(f"[*] Theoretical maximum p for Z > 1: p_max = {p_max}")
        print(f"[*] Variant 13: Constant learning rate alpha={learning_rate}, unnormalized weights")
        print(f"[*] Engine backend: {backend}")

    # 3. Instantiate model
    if backend == "numpy":
        network = NumpyRecirculationNetwork(
            input_size=n,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            seed=seed,
        )
    else:
        network = LinearRecirculationNetwork(
            input_size=n,
            hidden_size=hidden_size,
            learning_rate=learning_rate,
            seed=seed,
        )

    # 4. Train
    if verbose:
        print(f"[*] Starting training (max_epochs={max_epochs}, target_error={target_error})...")
    results = network.train(
        vectors,
        max_epochs=max_epochs,
        target_error=target_error,
    )

    epochs_trained = int(results["epochs"])
    final_sse = float(results["final_sse"])
    final_rmse = float(results["final_rmse"])
    final_psnr = float(results["final_psnr"])

    if verbose:
        print(f"[*] Training finished after {epochs_trained} epochs.")
        print(f"    - Target error reached: {results['reached_target']}")
        print(f"    - Final SSE E = {final_sse:.4f}")
        print(f"    - Final RMSE = {final_rmse:.5f}")
        print(f"    - PSNR = {final_psnr:.2f} dB")

    # 5. Predict and reconstruct image
    compressed_y, reconstructed_xx = network.predict_all(vectors)
    reconstructed_pixels = reconstruct_image_from_blocks(
        vectors=reconstructed_xx,
        metadata=metadata,
        image_height=height,
        image_width=width,
        num_channels=3,
    )

    # 6. Save reconstructed BMP
    write_bmp(output_path, reconstructed_pixels)
    if verbose:
        print(f"[*] Reconstructed image saved to: {output_path}")

    return {
        "width": width,
        "height": height,
        "q": q,
        "n": n,
        "p": hidden_size,
        "z_ratio": z_ratio,
        "p_max": p_max,
        "epochs": epochs_trained,
        "reached_target": results["reached_target"],
        "final_sse": final_sse,
        "final_rmse": final_rmse,
        "final_psnr": final_psnr,
        "history_sse": results["history_sse"],
        "history_rmse": results["history_rmse"],
        "history_psnr": results["history_psnr"],
    }


def run_self_test() -> None:
    """Comprehensive verification test suite."""
    print("=== Running Self-Test Suite ===")

    # 1. Test image generation & roundtrip BMP
    test_width, test_height = 8, 8
    test_pixels = [
        [[(x * 30) % 256, (y * 30) % 256, ((x + y) * 20) % 256] for x in range(test_width)]
        for y in range(test_height)
    ]
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
        tmp_in = f.name
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
        tmp_out = f.name

    try:
        write_bmp(tmp_in, test_pixels)
        w, h, loaded = read_bmp(tmp_in)
        assert (w, h) == (8, 8), f"Expected 8x8, got {w}x{h}"
        assert loaded == test_pixels, "BMP read/write mismatch"

        # 2. Test block creation and vectorization
        vectors, meta, q, n = create_training_blocks(loaded, block_r=4, block_m=4)
        assert q == 4, f"Expected 4 blocks, got {q}"
        assert n == 4 * 4 * 3, f"Expected n=48, got {n}"
        assert len(vectors[0]) == 48, f"Vector length mismatch: {len(vectors[0])}"

        # 3. Test compression ratio formula
        # Q=4, n=48, p=8 -> Z = (4 * 48) / (2 + (48 + 4) * 8) = 192 / (2 + 416) = 192 / 418 < 1 (due to small image)
        # Check formula accuracy
        z = compute_compression_ratio(4, 48, 8)
        assert abs(z - (192.0 / 418.0)) < 1e-6

        # 4. Test network training convergence (pure Python)
        net_pure = LinearRecirculationNetwork(input_size=48, hidden_size=12, learning_rate=0.005, seed=42)
        res_pure = net_pure.train(vectors, max_epochs=20)
        history = res_pure["history_sse"]
        assert len(history) == 20
        assert history[-1] < history[0], f"Loss did not decrease: {history[0]} -> {history[-1]}"

        # 5. Test reconstruction
        _, reconstructed_xx = net_pure.predict_all(vectors)
        recon_pixels = reconstruct_image_from_blocks(reconstructed_xx, meta, h, w, 3)
        assert len(recon_pixels) == 8 and len(recon_pixels[0]) == 8

        # 6. Test NumPy network consistency
        try:
            net_np = NumpyRecirculationNetwork(input_size=48, hidden_size=12, learning_rate=0.005, seed=42)
            res_np = net_np.train(vectors, max_epochs=20)
            assert res_np["history_sse"][-1] < res_np["history_sse"][0]
            print("[+] NumPy backend test passed.")
        except ImportError:
            print("[-] NumPy not installed, skipping numpy test.")

        print("[+] Pure Python math and network test passed.")
        print("[+] Block vectorization and reconstruction test passed.")
        print("[+] All Self-Tests PASSED successfully!")
    finally:
        if os.path.exists(tmp_in):
            os.remove(tmp_in)
        if os.path.exists(tmp_out):
            os.remove(tmp_out)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Linear Recirculation Neural Network (Variant 13: Constant learning rate, unnormalized weights)"
    )
    parser.add_argument("--input", "-i", type=str, help="Path to input 24-bit uncompressed BMP image")
    parser.add_argument("--output", "-o", type=str, default="reconstructed.bmp", help="Path for reconstructed BMP")
    parser.add_argument("--block-r", "-r", type=int, default=4, help="Block height r (default: 4)")
    parser.add_argument("--block-m", "-m", type=int, default=4, help="Block width m (default: 4)")
    parser.add_argument("--hidden", "-p", type=int, default=16, help="Hidden layer size p (default: 16)")
    parser.add_argument("--rate", "-a", type=float, default=0.001, help="Constant learning rate alpha (default: 0.001)")
    parser.add_argument("--epochs", "-e", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument("--emax", type=float, default=None, help="Target SSE stopping threshold E_max")
    parser.add_argument(
        "--backend",
        choices=["pure", "numpy"],
        default="pure",
        help="Computational backend: 'pure' (pure Python, no libraries) or 'numpy' (accelerated)",
    )
    parser.add_argument("--seed", type=int, default=13, help="Random seed for reproducibility")
    parser.add_argument("--self-test", action="store_true", help="Run comprehensive internal self-tests")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        sys.exit(0)

    if not args.input:
        parser.print_help()
        print("\nError: Please provide --input <image.bmp> or use --self-test", file=sys.stderr)
        sys.exit(1)

    run_compression_pipeline(
        input_path=args.input,
        output_path=args.output,
        block_r=args.block_r,
        block_m=args.block_m,
        hidden_size=args.hidden,
        learning_rate=args.rate,
        max_epochs=args.epochs,
        target_error=args.emax,
        backend=args.backend,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
