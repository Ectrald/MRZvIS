from __future__ import annotations

import argparse

import numpy as np

from jordan_elman import JordanElmanNetwork
from sequences import (
    SEQUENCE_NAMES,
    SequenceScaler,
    build_sliding_windows,
    compute_mae,
    compute_nrmse,
    compute_rmse,
    generate_sequence,
)


def _check_bptt_gradients(linear_output: bool) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.5, size=(6, 3))
    y = rng.normal(0.0, 0.5, size=(6, 2))
    init_c_e = rng.normal(0.0, 0.3, size=3)
    init_c_j = rng.normal(0.0, 0.3, size=2)

    net = JordanElmanNetwork(
        window_size=3,
        hidden_size=4,
        output_size=2,
        elman_context_size=3,
        jordan_context_size=2,
        leaky_alpha=0.15,
        linear_output=linear_output,
        jordan_decay=0.25,
        seed=42,
    )
    _, gw_h, gb_h, gw_y, gb_y, _, _ = net.compute_bptt_gradients(x, y, init_c_e, init_c_j)
    eps = 1e-6

    for param, analytic in (
        (net.w_h, gw_h),
        (net.b_h, gb_h),
        (net.w_y, gw_y),
        (net.b_y, gb_y),
    ):
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(param[idx])
            param[idx] = orig + eps
            p_plus, _, _ = net.forward_sequence(x, init_c_e, init_c_j)
            loss_plus = float(np.mean((p_plus - y) ** 2))
            param[idx] = orig - eps
            p_minus, _, _ = net.forward_sequence(x, init_c_e, init_c_j)
            loss_minus = float(np.mean((p_minus - y) ** 2))
            param[idx] = orig
            numeric[idx] = (loss_plus - loss_minus) / (2.0 * eps)
            it.iternext()
        max_diff = float(np.max(np.abs(analytic - numeric)))
        assert max_diff < 1e-5, f"Gradient mismatch ({linear_output=}): {max_diff}"


def run_self_tests() -> None:
    _check_bptt_gradients(linear_output=False)
    _check_bptt_gradients(linear_output=True)

    for seq_name in SEQUENCE_NAMES:
        seq = generate_sequence(seq_name, length=15)
        assert seq.shape == (15,)
        for mode in ("minmax", "log_minmax"):
            scaler = SequenceScaler(mode=mode)
            scaled = scaler.fit_transform(seq)
            restored = scaler.inverse_transform(scaled)
            tol = 1e-3 if (mode == "minmax" and np.max(np.abs(seq)) > 1e6) else 1e-7
            assert np.allclose(seq, restored, rtol=1e-6, atol=tol)

    sample_seq = generate_sequence("arithmetic", length=14)
    for window_size in (2, 3, 5):
        for output_size in (1, 2, 3):
            xw, yt = build_sliding_windows(sample_seq, window_size, output_size)
            expected_q = 14 - window_size - output_size + 1
            assert xw.shape == (expected_q, window_size)
            assert yt.shape == (expected_q, output_size)

    for seq_name, mode, tol_nrmse in (
        ("arithmetic", "minmax", 3.0),
        ("periodic", "minmax", 3.0),
        ("geom_decay", "minmax", 3.0),
        ("fibonacci", "log_minmax", 3.0),
    ):
        full = generate_sequence(seq_name, length=16)
        train_vals = full[:12]
        true_future = full[12:15]
        scaler = SequenceScaler(mode=mode)
        train_scaled = scaler.fit_transform(train_vals)
        true_future_scaled = scaler.transform(true_future)
        xw, yt = build_sliding_windows(train_scaled, window_size=4, output_size=1)
        net = JordanElmanNetwork(
            window_size=4,
            hidden_size=8,
            output_size=1,
            leaky_alpha=0.05,
            linear_output=False,
            reset_context_per_epoch=True,
            seed=13,
        )
        res = net.train(xw, yt, epochs=900, learning_rate=0.01, target_mse=1e-8)
        forecast_res = net.forecast(
            train_scaled[-4:],
            steps=3,
            initial_elman_ctx=res.final_elman_context,
            initial_jordan_ctx=res.final_jordan_context,
        )
        nrmse = compute_nrmse(true_future_scaled, forecast_res.predictions)
        assert nrmse < tol_nrmse, f"High forecast NRMSE on {seq_name}: {nrmse:.2f}%"

    multi_seq = generate_sequence("arithmetic", length=16)
    scaler_m = SequenceScaler(mode="minmax")
    scaled_m = scaler_m.fit_transform(multi_seq[:12])
    xw_m, yt_m = build_sliding_windows(scaled_m, window_size=4, output_size=3)
    net_m = JordanElmanNetwork(
        window_size=4,
        hidden_size=10,
        output_size=3,
        elman_context_size=6,
        jordan_context_size=3,
        leaky_alpha=0.05,
        linear_output=True,
        reset_context_per_epoch=False,
        seed=13,
    )
    res_m = net_m.train(xw_m, yt_m, epochs=500, learning_rate=0.01)
    fc_m = net_m.forecast(scaled_m[-4:], steps=3)
    assert fc_m.predictions.shape == (3,)
    assert res_m.final_mse < 1e-3

    print("All self-tests passed successfully (including BPTT finite-difference gradient check).")


def run_demo(seed: int = 13) -> None:
    print("Jordan-Elman (Leaky ReLU) benchmark on all 10 sequences (q=12 train, K=3 forecast):")
    log_seqs = {"fibonacci", "geom_grow", "bell", "factorial"}
    for seq_name in SEQUENCE_NAMES:
        full = generate_sequence(seq_name, length=15)
        train_vals = full[:12]
        true_future = full[12:15]
        mode = "log_minmax" if seq_name in log_seqs else "minmax"
        scaler = SequenceScaler(mode=mode)
        train_scaled = scaler.fit_transform(train_vals)
        true_future_scaled = scaler.transform(true_future)
        xw, yt = build_sliding_windows(train_scaled, window_size=4, output_size=1)
        net = JordanElmanNetwork(
            window_size=4,
            hidden_size=8,
            output_size=1,
            leaky_alpha=0.05,
            linear_output=False,
            reset_context_per_epoch=True,
            seed=seed,
        )
        res = net.train(xw, yt, epochs=900, learning_rate=0.01, target_mse=1e-8)
        fc = net.forecast(
            train_scaled[-4:],
            steps=3,
            initial_elman_ctx=res.final_elman_context,
            initial_jordan_ctx=res.final_jordan_context,
        )
        pred_raw = scaler.inverse_transform(fc.predictions)
        nrmse = compute_nrmse(true_future_scaled, fc.predictions)
        print(
            f"  {seq_name:11s} [{mode:10s}] epochs={res.epochs:3d} "
            f"train_rmse={res.final_rmse:.5f} NRMSE={nrmse:6.2f}% "
            f"pred={np.round(pred_raw, 3).tolist()} true={np.round(true_future, 3).tolist()}"
        )


def run_predict(args: argparse.Namespace) -> None:
    total_len = args.train_length + args.forecast_steps
    full = generate_sequence(args.sequence, length=total_len)
    train_vals = full[: args.train_length]
    true_future = full[args.train_length : total_len]

    scaler = SequenceScaler(mode=args.scaler)
    train_scaled = scaler.fit_transform(train_vals)
    true_future_scaled = scaler.transform(true_future)
    xw, yt = build_sliding_windows(train_scaled, args.window_size, args.output_size)

    net = JordanElmanNetwork(
        window_size=args.window_size,
        hidden_size=args.hidden_size,
        output_size=args.output_size,
        elman_context_size=args.elman_context,
        jordan_context_size=args.jordan_context,
        leaky_alpha=args.leaky_alpha,
        linear_output=args.linear_output,
        reset_context_per_epoch=not args.no_reset_context,
        seed=args.seed,
    )
    res = net.train(xw, yt, epochs=args.epochs, learning_rate=args.lr, target_mse=1e-8)
    fc = net.forecast(
        train_scaled[-args.window_size :],
        steps=args.forecast_steps,
        initial_elman_ctx=res.final_elman_context,
        initial_jordan_ctx=res.final_jordan_context,
    )
    pred_raw = scaler.inverse_transform(fc.predictions)
    print(
        f"Sequence={args.sequence}, Q={xw.shape[0]}, p={args.window_size}, h={args.hidden_size}, "
        f"k_E={net.elman_context_size}, k_J={net.jordan_context_size}, m={args.output_size}"
    )
    print(
        f"Training: epochs={res.epochs}, train_rmse={res.final_rmse:.6f}, "
        f"time={res.elapsed_seconds * 1000:.2f} ms"
    )
    print(f"True future : {np.round(true_future, 5).tolist()}")
    print(f"Predicted   : {np.round(pred_raw, 5).tolist()}")
    print(
        f"Forecast RMSE={compute_rmse(true_future, pred_raw):.5f}, "
        f"MAE={compute_mae(true_future, pred_raw):.5f}, "
        f"NRMSE={compute_nrmse(true_future_scaled, fc.predictions):.2f}%"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jordan-Elman recurrent network with Leaky ReLU (Lab 5, Variant 13)"
    )
    parser.add_argument("--mode", choices=["demo", "self-test", "predict"], default="demo")
    parser.add_argument("--sequence", choices=list(SEQUENCE_NAMES), default="fibonacci")
    parser.add_argument("--train-length", type=int, default=12)
    parser.add_argument("--forecast-steps", type=int, default=3)
    parser.add_argument("--window-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=8)
    parser.add_argument("--elman-context", type=int, default=None)
    parser.add_argument("--jordan-context", type=int, default=None)
    parser.add_argument("--output-size", type=int, default=1)
    parser.add_argument("--leaky-alpha", type=float, default=0.05)
    parser.add_argument("--linear-output", action="store_true")
    parser.add_argument("--no-reset-context", action="store_true")
    parser.add_argument("--scaler", choices=["minmax", "log_minmax", "identity"], default="minmax")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self-test":
        run_self_tests()
    elif args.mode == "predict":
        run_predict(args)
    else:
        run_demo(seed=args.seed)


if __name__ == "__main__":
    main()
