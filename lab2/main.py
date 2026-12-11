from __future__ import annotations

import argparse
import math

import numpy as np

from hopfield import ContinuousHopfieldNetwork
from patterns import (
    apply_erasure_noise,
    apply_flip_noise,
    build_correlated_patterns,
    format_pattern_grid,
    hamming_distance,
    load_standard_patterns,
)

DEMO_GLYPHS = ["E", "H", "O", "T", "X", "Z"]


def run_self_tests() -> None:
    rng = np.random.default_rng(13)
    labels, patterns = load_standard_patterns(DEMO_GLYPHS)
    size = patterns.shape[1]

    net_delta = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
    res_delta = net_delta.train_delta_projection(
        patterns,
        learning_rate=0.4,
        max_epochs=500,
        target_tol=0.05,
        use_multiplicity=True,
    )
    assert res_delta.converged, "Delta-projection training did not converge"
    assert res_delta.recalled_count == len(labels), "Not all reference patterns recalled"
    assert np.allclose(net_delta.weights, net_delta.weights.T, atol=1e-12), "Weights not symmetric"
    assert np.allclose(np.diag(net_delta.weights), 0.0, atol=1e-12), "Diagonal not zero"

    net_proj = ContinuousHopfieldNetwork(size=size, beta=3.0, relax_tol=1e-4)
    res_proj = net_proj.train_projection(patterns)
    assert res_proj.recalled_count == len(labels), "Projection training failed clean recall"
    assert np.allclose(net_proj.weights, net_proj.weights.T, atol=1e-12), "Projection not symmetric"

    for idx in range(len(labels)):
        noisy = apply_flip_noise(patterns[idx], 0.18, rng)
        state = noisy.copy()
        prev_energy = net_delta.energy(state)
        for _ in range(5):
            for neuron in range(size):
                net_in = float(np.dot(net_delta.weights[neuron], state))
                state[neuron] = math.tanh(net_delta.beta * net_in)
                cur_energy = net_delta.energy(state)
                assert cur_energy <= prev_energy + 1e-10, (
                    f"Energy increased: {prev_energy} -> {cur_energy}"
                )
                prev_energy = cur_energy

    for idx in range(len(labels)):
        clean_res, matched, kind = net_delta.recognize(patterns[idx], patterns)
        assert clean_res.converged and matched == idx and kind == "exact"

        neg_res, neg_idx, neg_kind = net_delta.recognize(-patterns[idx], patterns)
        assert neg_res.converged and neg_idx == idx and neg_kind == "negative"
        assert math.isclose(
            net_delta.energy(patterns[idx]),
            net_delta.energy(-patterns[idx]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

        flipped = apply_flip_noise(patterns[idx], 0.20, rng)
        flip_res, flip_idx, flip_kind = net_delta.recognize(flipped, patterns)
        assert flip_res.converged and flip_idx == idx and flip_kind == "exact"

        erased = apply_erasure_noise(patterns[idx], 0.30, rng)
        erase_res, erase_idx, erase_kind = net_delta.recognize(erased, patterns)
        assert erase_res.converged and erase_idx == idx and erase_kind == "exact"

    cycle_net = ContinuousHopfieldNetwork(
        size=2,
        beta=5.0,
        relax_tol=1e-4,
        max_relax_sweeps=50,
    )
    cycle_net.weights = np.array([[0.0, 2.0], [-2.0, 0.0]], dtype=np.float64)
    cycle_res = cycle_net.relax(np.array([1.0, 1.0], dtype=np.float64))
    assert cycle_res.stop_reason in {"cycle_detected", "max_sweeps"}
    assert not cycle_res.converged

    _, corr_patterns = build_correlated_patterns(size=49, seed=13)
    corr_net_no = ContinuousHopfieldNetwork(size=49, beta=3.0, relax_tol=1e-4)
    corr_res_no = corr_net_no.train_delta_projection(
        corr_patterns,
        learning_rate=0.4,
        max_epochs=4,
        target_tol=0.05,
        use_multiplicity=False,
    )
    assert corr_res_no.recalled_count < corr_patterns.shape[0]
    corr_net = ContinuousHopfieldNetwork(size=49, beta=3.0, relax_tol=1e-4)
    corr_res = corr_net.train_delta_projection(
        corr_patterns,
        learning_rate=0.4,
        max_epochs=4,
        target_tol=0.05,
        use_multiplicity=True,
        max_multiplicity=5,
    )
    assert any(m > 1 for m in corr_res.multiplicities)
    assert corr_res.recalled_count == corr_patterns.shape[0], (
        "Multiplicity training failed on correlated patterns"
    )

    print("All self-tests passed successfully.")
    print(
        f"Delta-projection: epochs={res_delta.epochs}, updates={res_delta.weight_updates}, "
        f"max_err={res_delta.max_field_error:.5f}, time={res_delta.elapsed_seconds * 1000:.2f} ms"
    )
    print(
        f"Projection: updates={res_proj.weight_updates}, "
        f"max_err={res_proj.max_field_error:.5f}, time={res_proj.elapsed_seconds * 1000:.2f} ms"
    )
    print(
        f"Correlated with multiplicity: "
        f"recalled={corr_res.recalled_count}/{corr_res.total_patterns}, "
        f"multiplicities={corr_res.multiplicities}"
    )


def run_demo(seed: int = 13) -> None:
    rng = np.random.default_rng(seed)
    labels, patterns = load_standard_patterns(DEMO_GLYPHS)
    net = ContinuousHopfieldNetwork(size=patterns.shape[1], beta=3.0, relax_tol=1e-4)
    train_res = net.train_delta_projection(patterns, learning_rate=0.4, max_epochs=500)

    print(
        f"Trained on {len(labels)} patterns ({', '.join(labels)}), N={patterns.shape[1]}, "
        f"epochs={train_res.epochs}, updates={train_res.weight_updates}, "
        f"max_field_error={train_res.max_field_error:.5f}, "
        f"time={train_res.elapsed_seconds * 1000:.2f} ms"
    )

    sample_idx = 0
    target = patterns[sample_idx]
    cases = [
        ("Clean", target),
        ("Flip 15%", apply_flip_noise(target, 0.15, rng)),
        ("Erasure 35% (0-masked)", apply_erasure_noise(target, 0.35, rng)),
        ("Negative (-100%)", -target),
    ]

    for title, query in cases:
        relax_res, matched_idx, match_kind = net.recognize(query, patterns)
        matched_label = labels[matched_idx] if matched_idx is not None else "None"
        dist = hamming_distance(relax_res.bipolar_state, target)
        print(f"\n[{title}] -> matched={matched_label} ({match_kind}), Hamming(target)={dist}")
        print(
            f"sweeps={relax_res.sweeps}, neuron_updates={relax_res.neuron_updates}, "
            f"stop={relax_res.stop_reason}, E={relax_res.final_energy:.4f}"
        )
        print("Input:")
        print(format_pattern_grid(query))
        print("Output:")
        print(format_pattern_grid(relax_res.bipolar_state))


def run_recognize(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    labels, patterns = load_standard_patterns(DEMO_GLYPHS)
    if args.glyph not in labels:
        raise ValueError(f"Glyph must be one of {labels}")
    target_idx = labels.index(args.glyph)
    target = patterns[target_idx]

    net = ContinuousHopfieldNetwork(size=patterns.shape[1], beta=args.beta, relax_tol=1e-4)
    if args.method == "delta_projection":
        train_res = net.train_delta_projection(patterns)
    elif args.method == "projection":
        train_res = net.train_projection(patterns)
    else:
        train_res = net.train_hebb(patterns)

    if args.noise_type == "flip":
        query = apply_flip_noise(target, args.noise, rng)
    elif args.noise_type == "erasure":
        query = apply_erasure_noise(target, args.noise, rng)
    else:
        query = -target

    relax_res, matched_idx, match_kind = net.recognize(query, patterns)
    matched_label = labels[matched_idx] if matched_idx is not None else "None"
    print(
        f"Method={train_res.method}, epochs={train_res.epochs}, "
        f"recalled={train_res.recalled_count}/{train_res.total_patterns}"
    )
    print(
        f"Glyph={args.glyph}, noise={args.noise_type}({args.noise:.2f}) -> "
        f"matched={matched_label} ({match_kind}), sweeps={relax_res.sweeps}, "
        f"updates={relax_res.neuron_updates}, E={relax_res.final_energy:.4f}"
    )
    print("Query:")
    print(format_pattern_grid(query))
    print("Recognized:")
    print(format_pattern_grid(relax_res.bipolar_state))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous-state discrete-time asynchronous Hopfield network (Lab 4, Var 13)"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "self-test", "recognize"],
        default="demo",
    )
    parser.add_argument("--glyph", default="E")
    parser.add_argument(
        "--noise-type",
        choices=["flip", "erasure", "negative"],
        default="flip",
    )
    parser.add_argument("--noise", type=float, default=0.20)
    parser.add_argument(
        "--method",
        choices=["delta_projection", "projection", "hebb"],
        default="delta_projection",
    )
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self-test":
        run_self_tests()
    elif args.mode == "recognize":
        run_recognize(args)
    else:
        run_demo(seed=args.seed)


if __name__ == "__main__":
    main()
