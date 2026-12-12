"""Reproducible low-dimensional experiments for certified state transfer.

The script evaluates algebraic closure and low-rank feasibility. It does not
reproduce the private large-language-model experiments in TransMamba.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from rank_selection import select_mechanics_rank, measure_factor_cost
from experiment_settings import MECHANICS_CORRECTION_RIDGE, write_protocol


SEEDS = (0, 1, 2)
OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def configure_plotting() -> None:
    """Apply a compact, colorblind-safe publication style."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def stable_matrix(rng: np.random.Generator, dim: int, rho: float) -> np.ndarray:
    """Return a dense matrix with spectral norm exactly rho."""
    matrix = rng.normal(size=(dim, dim))
    return matrix * (rho / np.linalg.norm(matrix, ord=2))


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Return a deterministic percentile bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(2000, values.size), replace=True).mean(axis=1)
    low, high = np.quantile(samples, (0.025, 0.975))
    return float(low), float(high)


def experiment_rank(output_root: Path) -> list[dict[str, float]]:
    """Evaluate oracle truncated-SVD corrections and split calibration."""
    rows: list[dict[str, float]] = []
    ranks = (0, 1, 2, 4, 8)
    rhos = (0.70, 0.85, 0.95)
    for seed in SEEDS:
        # 为每个 seed 创建独立的 SeedSequence
        base_ss = np.random.SeedSequence(seed)
        for rho in rhos:
            # 每个 (seed, rho) 得到独立的 child seed
            child_ss = base_ss.spawn(1)[0]
            rng = np.random.default_rng(child_ss)

            state_dim = value_dim = 16
            transition = stable_matrix(rng, state_dim, rho)
            readout = rng.normal(size=(8, state_dim))
            readout /= np.linalg.norm(readout, ord=2)

            sample_errors = {rank: [] for rank in ranks}
            output_errors = {rank: [] for rank in ranks}

            for _ in range(120):
                baseline = rng.normal(scale=0.2, size=(state_dim, value_dim))
                left = rng.normal(size=(state_dim, 4))
                right = rng.normal(size=(value_dim, 4))
                residual = left @ np.diag([1.0, 0.5, 0.2, 0.08]) @ right.T
                residual += rng.normal(scale=0.02, size=residual.shape)
                target = baseline + residual

                u_mat, singular, vt_mat = np.linalg.svd(residual, full_matrices=False)
                for rank in ranks:
                    if rank == 0:
                        corrected = baseline
                    else:
                        correction = (u_mat[:, :rank] * singular[:rank]) @ vt_mat[:rank]
                        corrected = baseline + correction

                    state_error = np.linalg.norm(corrected - target, ord="fro")
                    boundary_error = np.linalg.norm(
                        readout @ transition @ (corrected - target), ord="fro"
                    )
                    sample_errors[rank].append(state_error)
                    output_errors[rank].append(boundary_error)

            for rank in ranks:
                errors = np.asarray(sample_errors[rank])
                calibration = errors[:60]
                test = errors[60:]
                order = int(np.ceil((calibration.size + 1) * 0.95)) - 1
                radius = float(np.sort(calibration)[min(order, calibration.size - 1)])

                rows.append(
                    {
                        "seed": seed,
                        "rho": rho,
                        "rank": rank,
                        "state_error": float(test.mean()),
                        "boundary_error": float(np.mean(output_errors[rank][60:])),
                        "certificate_radius": radius,
                        "coverage": float(np.mean(test <= radius)),
                    }
                )

    csv_path = output_root / "results" / "rank_sensitivity.csv"
    write_csv(csv_path, rows)
    plot_rank(output_root, rows)
    return rows


def plot_rank(output_root: Path, rows: list[dict[str, float]]) -> None:
    """Plot rank sensitivity with seed confidence intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    for idx, rho in enumerate((0.70, 0.85, 0.95)):
        color = OKABE_ITO[idx]
        subset = [row for row in rows if row["rho"] == rho]
        ranks = sorted({int(row["rank"]) for row in subset})
        for ax, field, label in (
            (axes[0], "state_error", "State error (Frobenius norm)"),
            (axes[1], "boundary_error", "Boundary output error (AU)"),
        ):
            means, lows, highs = [], [], []
            for rank in ranks:
                vals = np.array([row[field] for row in subset if row["rank"] == rank])
                low, high = bootstrap_ci(vals, np.random.default_rng(1000 + rank + idx))
                means.append(vals.mean())
                lows.append(low)
                highs.append(high)
            means_arr = np.asarray(means)
            ax.plot(ranks, means_arr, "o-", color=color, label=rf"$\rho={rho:.2f}$")
            ax.fill_between(ranks, lows, highs, color=color, alpha=0.18)
            ax.set_xlabel("Correction rank, r")
            ax.set_ylabel(label)
            ax.set_yscale("log")
    axes[0].text(-0.15, 1.05, "A", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.15, 1.05, "B", transform=axes[1].transAxes, fontweight="bold")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure1_error_rank")


def experiment_propagation(output_root: Path) -> list[dict[str, float]]:
    """Test the conditional propagation bound with bounded perturbations."""
    rows: list[dict[str, float]] = []
    for seed in SEEDS:
        base_ss = np.random.SeedSequence(200 + seed)
        for rho in (0.70, 0.85, 0.95):
            child_ss = base_ss.spawn(1)[0]
            rng = np.random.default_rng(child_ss)
            dim = 16
            error = rng.normal(size=dim)
            initial_error = float(np.linalg.norm(error))
            readout = rng.normal(size=(8, dim))
            readout *= 1.5 / np.linalg.norm(readout, ord=2)
            accumulated_bound = 0.0
            for step in range(65):
                actual = float(np.linalg.norm(readout @ error))
                bound = 1.5 * ((rho**step) * initial_error + accumulated_bound)
                rows.append(
                    {
                        "seed": seed,
                        "rho": rho,
                        "step": step,
                        "actual_error": actual,
                        "upper_bound": bound,
                        "ratio": actual / max(bound, 1e-15),
                    }
                )
                transition = stable_matrix(rng, dim, rho)
                perturbation = rng.normal(size=dim)
                perturbation *= 1e-4 / np.linalg.norm(perturbation)
                error = transition @ error + perturbation
                accumulated_bound = rho * accumulated_bound + 1e-4
    write_csv(output_root / "results" / "propagation.csv", rows)
    plot_propagation(output_root, rows)
    return rows


def plot_propagation(output_root: Path, rows: list[dict[str, float]]) -> None:
    """Plot actual error and certified bound."""
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for idx, rho in enumerate((0.70, 0.85, 0.95)):
        color = OKABE_ITO[idx]
        subset = [row for row in rows if row["rho"] == rho and row["seed"] == 0]
        steps = [row["step"] for row in subset]
        actual = [row["actual_error"] for row in subset]
        bound = [row["upper_bound"] for row in subset]
        ax.plot(steps, actual, color=color, label=rf"Actual, $\rho={rho:.2f}$")
        ax.plot(steps, bound, "--", color=color, alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Suffix step, k")
    ax.set_ylabel("Output error / upper bound (AU)")
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure2_propagation")


def experiment_delta(output_root: Path) -> list[dict[str, float]]:
    """Measure current-key contraction and non-target interference."""
    rows: list[dict[str, float]] = []
    for seed in SEEDS:
        rng = np.random.default_rng(400 + seed)
        for coherence in (0.0, 0.3, 0.6, 0.9):
            for eta in (0.25, 0.5, 1.0, 1.5):
                current_residuals, interference = [], []
                for _ in range(100):
                    dim, value_dim = 12, 4
                    key = rng.normal(size=dim)
                    key /= np.linalg.norm(key)
                    orth = rng.normal(size=dim)
                    orth -= key * (key @ orth)
                    orth /= np.linalg.norm(orth)
                    other_key = coherence * key + np.sqrt(1 - coherence**2) * orth
                    state = rng.normal(scale=0.1, size=(dim, value_dim))
                    value = rng.normal(size=value_dim)
                    gamma = 0.9
                    decayed = gamma * state
                    before_other = decayed.T @ other_key
                    residual = value - decayed.T @ key
                    updated = decayed + eta * np.outer(key, residual)
                    after = value - updated.T @ key
                    after_other = updated.T @ other_key
                    current_residuals.append(
                        np.linalg.norm(after - (1 - eta) * residual)
                    )
                    interference.append(np.linalg.norm(after_other - before_other))
                rows.append(
                    {
                        "seed": seed,
                        "coherence": coherence,
                        "eta": eta,
                        "identity_error": float(np.mean(current_residuals)),
                        "interference": float(np.mean(interference)),
                    }
                )
    write_csv(output_root / "results" / "delta_conflict.csv", rows)
    return rows


def time_call(
    function,
    repeats: int = 15,
    warmup: int = 3,
) -> tuple[float, float]:
    """Return (median, IQR) elapsed wall time in milliseconds.

    Parameters
    ----------
    function : callable
        Zero-argument callable to time.
    repeats : int
        Number of measured repetitions. Default 15.
    warmup : int
        Number of unmeasured warmup calls. Default 3.

    Returns
    -------
    median_ms : float
        Median wall time in milliseconds.
    iqr_ms : float
        Interquartile range (Q75 - Q25) in milliseconds.
    """
    for _ in range(warmup):
        function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000.0)
    times_arr = np.asarray(times)
    median_ms = float(np.median(times_arr))
    iqr_ms = float(np.quantile(times_arr, 0.75) - np.quantile(times_arr, 0.25))
    return median_ms, iqr_ms


def experiment_scaling(output_root: Path) -> list[dict[str, float]]:
    """Compare dense attention, scan, and low-rank correction CPU scaling."""
    rows: list[dict[str, float]] = []
    rng = np.random.default_rng(600)
    dim, rank = 32, 8
    for length in (256, 512, 1024, 2048, 4096):
        values = rng.normal(size=(length, dim))
        keys = rng.normal(size=(length, dim))
        query = rng.normal(size=(length, dim))
        transition = np.linspace(0.80, 0.98, dim)
        left = rng.normal(size=(dim, rank))
        right = rng.normal(size=(dim, rank))

        def scan() -> np.ndarray:
            state = np.zeros((dim, dim))
            for key, value in zip(keys, values):
                state *= transition[:, None]
                state += np.outer(key, value)
            return state

        def correction() -> np.ndarray:
            projected_values = values @ left
            summary = keys.T @ projected_values
            return summary @ right.T

        def attention() -> np.ndarray:
            """Full dense attention: T queries against T keys."""
            scores = query @ keys.T / np.sqrt(dim)
            scores -= scores.max(axis=1, keepdims=True)
            weights = np.exp(scores)
            weights /= weights.sum(axis=1, keepdims=True)
            return weights @ values

        attention_median, attention_iqr = time_call(attention)
        scan_median, scan_iqr = time_call(scan)
        correction_median, correction_iqr = time_call(correction)

        rows.extend(
            [
                {
                    "length": length,
                    "method": "Dense attention",
                    "time_ms": attention_median,
                    "time_iqr_ms": attention_iqr,
                    "operation_proxy": length * length * dim,
                },
                {
                    "length": length,
                    "method": "SSM prefix scan",
                    "time_ms": scan_median,
                    "time_iqr_ms": scan_iqr,
                    "operation_proxy": length * dim * dim,
                },
                {
                    "length": length,
                    "method": "Rank-r correction",
                    "time_ms": correction_median,
                    "time_iqr_ms": correction_iqr,
                    "operation_proxy": 2 * length * dim * rank + dim * dim * rank,
                },
            ]
        )
    write_csv(output_root / "results" / "scaling.csv", rows)
    plot_scaling(output_root, rows)
    return rows


def shear_chain_matrices(
    dof: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Discretize a damped shear chain and return its physical matrices."""
    mass = np.eye(dof)
    stiffness = np.zeros((dof, dof))
    spring = 120.0
    stiffness[0, 0] = spring
    for index in range(1, dof):
        stiffness[index, index] += spring
        stiffness[index - 1, index - 1] += spring
        stiffness[index, index - 1] -= spring
        stiffness[index - 1, index] -= spring
    damping = 0.08 * mass + 0.006 * stiffness
    zeros = np.zeros_like(mass)
    continuous = np.block(
        [[zeros, np.eye(dof)], [-np.linalg.solve(mass, stiffness),
                         -np.linalg.solve(mass, damping)]]
    )
    load_shape = np.zeros((2 * dof, 1))
    load_shape[dof:, 0] = np.linspace(1.0, 0.35, dof)
    augmented = np.block(
        [
            [continuous, load_shape],
            [np.zeros((1, 2 * dof)), np.zeros((1, 1))],
        ]
    )
    discrete = expm(augmented * dt)
    return discrete[:-1, :-1], discrete[:-1, -1:], mass, stiffness


def energy_state_norm(
    error: np.ndarray,
    mass: np.ndarray,
    stiffness: np.ndarray,
    dof: int,
) -> np.ndarray:
    """Return the mechanical-energy norm for [displacement, velocity] states."""
    displacement = error[..., :dof]
    velocity = error[..., dof:]
    potential = np.einsum(
        "...i,ij,...j->...", displacement, stiffness, displacement
    )
    kinetic = np.einsum("...i,ij,...j->...", velocity, mass, velocity)
    return np.sqrt(np.maximum(potential + kinetic, 0.0))


def split_conformal_radius(scores: np.ndarray, coverage: float = 0.95) -> float:
    """Return the split-conformal radius for non-negative residual scores."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("scores must be finite and non-negative")
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("coverage must lie strictly between zero and one")
    order = int(np.ceil((scores.size + 1) * coverage)) - 1
    return float('inf') if order >= scores.size else float(np.sort(scores)[order])


def fit_energy_weighted_low_rank_map(
    features: np.ndarray,
    residual: np.ndarray,
    training: slice,
    energy_factor: np.ndarray,
    rank: int,
    ridge: float,
) -> np.ndarray:
    """Fit a rank-constrained residual map in whitened energy coordinates."""
    training_features = features[training]
    whitened_residual = residual @ energy_factor
    gram = training_features.T @ training_features
    gram += ridge * np.eye(gram.shape[0])
    full_map = np.linalg.solve(
        gram, training_features.T @ whitened_residual[training]
    )
    if not isinstance(rank, (int, np.integer)) or rank < 0:
        raise ValueError("rank must be a non-negative integer")
    if rank == 0:
        return np.zeros_like(full_map)
    left, singular, right = np.linalg.svd(full_map, full_matrices=False)
    if rank > singular.size:
        raise ValueError(f"rank {rank} exceeds the fitted-map rank {singular.size}")
    return (left[:, :rank] * singular[:rank]) @ right[:rank]


def low_rank_parameter_count(feature_dim: int, state_dim: int, rank: int) -> int:
    """Return the degrees of freedom of a rank-r feature-to-state map."""
    return rank * (feature_dim + state_dim - rank)


def energy_contraction_report(
    transition: np.ndarray,
    mass: np.ndarray,
    stiffness: np.ndarray,
    suffix_steps: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Measure exact transition-power norms in Euclidean and energy metrics."""
    dof = mass.shape[0]
    metric = np.block(
        [
            [stiffness, np.zeros_like(mass)],
            [np.zeros_like(mass), mass],
        ]
    )
    factor = np.linalg.cholesky(metric)
    inverse_factor_transpose = np.linalg.inv(factor.T)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
    euclidean_power_norms = []
    energy_power_norms = []
    power = np.eye(2 * dof)
    for _ in range(suffix_steps + 1):
        euclidean_power_norms.append(float(np.linalg.norm(power, ord=2)))
        weighted_power = factor.T @ power @ inverse_factor_transpose
        energy_power_norms.append(float(np.linalg.norm(weighted_power, ord=2)))
        power = transition @ power
    one_step_energy_norm = energy_power_norms[1]
    dissipation_eigenvalue = float(
        np.max(np.linalg.eigvalsh(transition.T @ metric @ transition - metric))
    )
    report = {
        "spectral_radius": spectral_radius,
        "euclidean_induced_2_norm": euclidean_power_norms[1],
        "energy_induced_norm": one_step_energy_norm,
        "energy_power_norm_at_suffix": energy_power_norms[-1],
        "euclidean_power_norm_at_suffix": euclidean_power_norms[-1],
        "euclidean_power_norm_peak": float(np.max(euclidean_power_norms)),
        "euclidean_power_norm_peak_step": float(
            np.argmax(euclidean_power_norms)
        ),
        "max_energy_increment_eigenvalue": dissipation_eigenvalue,
        "energy_metric_condition_number": float(np.linalg.cond(metric)),
    }
    return report, np.asarray(euclidean_power_norms), np.asarray(energy_power_norms)


def euclidean_norm_report(transition: np.ndarray) -> dict[str, float | bool]:
    """Report spectral stability and raw-coordinate Euclidean contraction."""
    eigenvalues = np.linalg.eigvals(transition)
    singular_values = np.linalg.svd(transition, compute_uv=False)
    spectral_radius = float(np.max(np.abs(eigenvalues)))
    induced_2_norm = float(np.max(singular_values))

    result: dict[str, float | bool] = {
        "spectral_radius": spectral_radius,
        "induced_2_norm": induced_2_norm,
        "is_spectrally_stable": spectral_radius < 1.0,
        "is_euclidean_contractive": induced_2_norm < 1.0,
        "ratio_sigma_over_rho": (
            induced_2_norm / spectral_radius if spectral_radius > 0 else float("inf")
        ),
    }

    return result


def experiment_mechanics(
    output_root: Path,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Validate a calibrated converter on a damped shear-chain transient."""
    rng = np.random.default_rng(800)
    dof, prefix, suffix, samples = 8, 40, 60, 420
    dt = 0.02
    transition, input_matrix, mass, stiffness = shear_chain_matrices(dof, dt)
    contraction_report = euclidean_norm_report(transition)
    energy_report, euclidean_power_norms, energy_power_norms = (
        energy_contraction_report(transition, mass, stiffness, suffix)
    )
    print("Mechanics contraction report:")
    for key, value in {**contraction_report, **energy_report}.items():
        print(f"  {key}: {value}")
    plot_contraction_metrics(
        output_root, euclidean_power_norms, energy_power_norms
    )
    states = np.zeros((samples, prefix + suffix + 1, 2 * dof))
    forces = np.zeros((samples, prefix + suffix))
    initial_state_scale = 0.025
    ar_coefficient = 0.92
    innovation_weight = 0.08
    innovation_scale = 0.7
    for sample in range(samples):
        states[sample, 0] = rng.normal(
            scale=initial_state_scale, size=2 * dof
        )
        # f_t = 0.92 f_{t-1} + 0.08 eps_t, eps_t ~ N(0, 0.7^2), with f_0 = eps_0.
        innovations = rng.normal(
            scale=innovation_scale, size=prefix + suffix
        )
        excitation = np.empty_like(innovations)
        excitation[0] = innovations[0]
        for step in range(1, excitation.size):
            excitation[step] = (
                ar_coefficient * excitation[step - 1]
                + innovation_weight * innovations[step]
            )
        forces[sample] = excitation
        for step in range(prefix + suffix):
            states[sample, step + 1] = (
                transition @ states[sample, step]
                + input_matrix[:, 0] * excitation[step]
            )

    displacements = states[:, :, :dof]
    features = displacements[:, prefix - 3:prefix + 1].reshape(samples, -1)
    features = np.column_stack((np.ones(samples), features))
    baseline = np.column_stack(
        (
            displacements[:, prefix],
            (displacements[:, prefix] - displacements[:, prefix - 1]) / dt,
        )
    )
    target = states[:, prefix]
    residual = target - baseline
    train = slice(0, 260)
    calibration = slice(260, 340)
    test = slice(340, 420)
    ridge = MECHANICS_CORRECTION_RIDGE
    energy_metric = np.block(
        [
            [stiffness, np.zeros_like(mass)],
            [np.zeros_like(mass), mass],
        ]
    )
    energy_factor = np.linalg.cholesky(energy_metric)
    inverse_energy_factor = np.linalg.inv(energy_factor)
    ranks = tuple(range(9))
    selected_rank = select_mechanics_rank(
        output_root, features[train], residual[train], energy_factor, transition, ranks
    )
    cost_coefficients = fit_energy_weighted_low_rank_map(
        features, residual, train, energy_factor, 8, ridge
    ) @ inverse_energy_factor
    measure_factor_cost(output_root, 'mechanics', cost_coefficients[:, dof:], ranks)
    corrected_by_rank: dict[int, np.ndarray] = {}
    rank_certificate_rows: list[dict[str, float | int]] = []
    for rank in ranks:
        whitened_low_rank = fit_energy_weighted_low_rank_map(
            features, residual, train, energy_factor, rank, ridge
        )
        low_rank = whitened_low_rank @ inverse_energy_factor
        factor_left, factor_singular, factor_right = np.linalg.svd(whitened_low_rank, full_matrices=False)
        factor_left = factor_left[:, :rank] * factor_singular[:rank]
        factor_right = factor_right[:rank] @ inverse_energy_factor
        corrected = baseline.copy()
        if rank * (features.shape[1] + dof) < features.shape[1] * dof:
            corrected[:, dof:] += (features @ factor_left) @ factor_right[:, dof:]
        else:
            corrected[:, dof:] += features @ low_rank[:, dof:]
        corrected_by_rank[rank] = corrected
        calibration_error = energy_state_norm(
            corrected[calibration] - target[calibration], mass, stiffness, dof
        )
        certificate_radius = split_conformal_radius(calibration_error)
        test_error = energy_state_norm(
            corrected[test] - target[test], mass, stiffness, dof
        )
        propagated_error = corrected[test] - target[test]
        switch_window_errors = []
        for _ in range(10):
            propagated_error = propagated_error @ transition.T
            switch_window_errors.append(
                np.linalg.norm(propagated_error[:, :dof], axis=1).mean()
            )
        rank_certificate_rows.append(
            {
                "rank": rank,
                "map_parameters": min(rank * (features.shape[1] + dof), features.shape[1] * dof),
                "mean_test_energy_error": float(test_error.mean()),
                "certificate_radius": certificate_radius,
                "empirical_coverage": float(np.mean(test_error <= certificate_radius)),
                "covered_test_trajectories": int(np.count_nonzero(test_error <= certificate_radius)),
                "test_trajectories": int(test_error.size),
                "switch_window_displacement_error": float(
                    np.mean(switch_window_errors)
                ),
            }
        )
    write_csv(
        output_root / "results" / "mechanics_rank_certificates.csv",
        rank_certificate_rows,
    )
    write_mechanics_rank_certificate_table(
        output_root, rank_certificate_rows
    )
    plot_mechanics_rank_certificates(output_root, rank_certificate_rows)
    selected_row = next(row for row in rank_certificate_rows if row["rank"] == selected_rank)
    corrected = corrected_by_rank[selected_rank]
    energy_radius = float(selected_row["certificate_radius"])
    energy_coverage = float(selected_row["empirical_coverage"])
    selected_method = f'Rank-{selected_rank} calibrated converter'

    baseline_trajectory = baseline[test].copy()
    corrected_trajectory = corrected[test].copy()
    exact_trajectory = target[test].copy()
    rows: list[dict[str, float]] = []
    for step in range(suffix + 1):
        baseline_error = np.linalg.norm(
            baseline_trajectory[:, :dof] - exact_trajectory[:, :dof], axis=1
        )
        corrected_error = np.linalg.norm(
            corrected_trajectory[:, :dof] - exact_trajectory[:, :dof], axis=1
        )
        baseline_state_error = np.linalg.norm(
            baseline_trajectory - exact_trajectory, axis=1
        )
        corrected_state_error = np.linalg.norm(
            corrected_trajectory - exact_trajectory, axis=1
        )
        baseline_energy_error = energy_state_norm(
            baseline_trajectory - exact_trajectory, mass, stiffness, dof
        )
        corrected_energy_error = energy_state_norm(
            corrected_trajectory - exact_trajectory, mass, stiffness, dof
        )
        for method, displacement_values, state_values, energy_values in (
            (
                "Finite-difference reset",
                baseline_error,
                baseline_state_error,
                baseline_energy_error,
            ),
            (
                selected_method,
                corrected_error,
                corrected_state_error,
                corrected_energy_error,
            ),
        ):
            rows.append(
                {
                    "step": step,
                    "time_s": step * dt,
                    "method": method,
                    "mean_error": float(displacement_values.mean()),
                    "q95_error": float(
                        np.quantile(displacement_values, 0.95)
                    ),
                    "mean_euclidean_state_error": float(state_values.mean()),
                    "q95_euclidean_state_error": float(
                        np.quantile(state_values, 0.95)
                    ),
                    "mean_energy_state_error": float(energy_values.mean()),
                    "q95_energy_state_error": float(
                        np.quantile(energy_values, 0.95)
                    ),
                }
            )
        if step < suffix:
            future_force = forces[test, prefix + step, None]
            baseline_trajectory = (
                baseline_trajectory @ transition.T
                + future_force * input_matrix[:, 0]
            )
            corrected_trajectory = (
                corrected_trajectory @ transition.T
                + future_force * input_matrix[:, 0]
            )
            exact_trajectory = (
                exact_trajectory @ transition.T
                + future_force * input_matrix[:, 0]
            )

    write_csv(output_root / "results" / "mechanics_transient.csv", rows)
    plot_mechanics(output_root, rows)
    plot_mechanics_state_errors(output_root, rows)
    baseline_window = np.mean(
        [row["mean_error"] for row in rows
         if row["method"] == "Finite-difference reset"
         and 1 <= row["step"] <= 10]
    )
    corrected_window = np.mean(
        [row["mean_error"] for row in rows
         if row["method"] == selected_method
         and 1 <= row["step"] <= 10]
    )
    metrics = {
    "selected_rank": selected_rank,
    "energy_state_radius_coverage": energy_coverage,
    "energy_state_radius": energy_radius,
    "baseline_window": float(baseline_window),
    "corrected_window": float(corrected_window),
    "spectral_radius": contraction_report["spectral_radius"],
    "euclidean_induced_2_norm": contraction_report["induced_2_norm"],
    "energy_induced_norm": energy_report["energy_induced_norm"],
    "euclidean_power_norm_at_suffix": energy_report[
        "euclidean_power_norm_at_suffix"
    ],
    "energy_power_norm_at_suffix": energy_report[
        "energy_power_norm_at_suffix"
    ],
    "euclidean_power_norm_peak": energy_report[
        "euclidean_power_norm_peak"
    ],
    "euclidean_power_norm_peak_step": energy_report[
        "euclidean_power_norm_peak_step"
    ],
    "max_energy_increment_eigenvalue": energy_report[
        "max_energy_increment_eigenvalue"
    ],
}
    return rows, metrics


def write_mechanics_rank_certificate_table(
    output_root: Path, rows: list[dict[str, float | int]]
) -> None:
    """Write the mechanics rank-sweep and certificate table for the manuscript."""
    body = "\n".join(
        "{} & {} & {:.3e} & {:.4f} & {:.3f} & {:.3e} \\\\".format(
            int(row["rank"]),
            int(row["map_parameters"]),
            float(row["mean_test_energy_error"]),
            float(row["certificate_radius"]),
            float(row["empirical_coverage"]),
            float(row["switch_window_displacement_error"]),
        )
        for row in rows
    )
    table = rf"""\begin{{table}}[t]
\centering
\caption{{Calibrated rank sweep for the shear-chain handoff. Each rank is fitted on 260 training trajectories, calibrated on its own 80 energy residuals, and evaluated on 80 separate test trajectories. Stored scalars count the cheaper of velocity-only factors and the dense velocity map: $\min\{{41r,264\}}$.}}
\label{{tab:mechanics_rank_certificate}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{rrrrrr}}
\toprule
Rank & Stored scalars & Test energy error & Certificate radius & Coverage & Switch-window displacement error (m) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
}}
\end{{table}}
"""
    (output_root / "tables" / "mechanics_rank_certificate.tex").write_text(
        table, encoding="utf-8"
    )


def plot_mechanics_rank_certificates(
    output_root: Path, rows: list[dict[str, float | int]]
) -> None:
    """Show the accuracy, certificate tightness, and size trade-off by rank."""
    ranks = np.asarray([int(row["rank"]) for row in rows])
    energy_error = np.asarray(
        [float(row["mean_test_energy_error"]) for row in rows]
    )
    radius = np.asarray([float(row["certificate_radius"]) for row in rows])
    coverage = np.asarray([float(row["empirical_coverage"]) for row in rows])
    parameters = np.asarray([int(row["map_parameters"]) for row in rows])
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.8))
    axes[0].plot(ranks, energy_error, "o-", color=OKABE_ITO[0])
    axes[0].plot(ranks, radius, "s--", color=OKABE_ITO[1])
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"Energy norm $\|e\|_G$ ($\sqrt{\mathrm{J}}$)")
    axes[0].legend(("Test error", "0.95 certificate radius"), frameon=False)
    axes[1].plot(ranks, coverage, "o-", color=OKABE_ITO[2])
    axes[1].axhline(0.95, color="0.5", linewidth=0.8, linestyle=":")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Empirical marginal coverage")
    axes[2].plot(ranks, parameters, "o-", color=OKABE_ITO[3])
    axes[2].set_ylabel("Stored velocity-map coefficients")
    for index, axis in enumerate(axes):
        axis.set_xlabel("Correction rank, r")
        axis.set_xticks(ranks)
        axis.text(
            -0.16,
            1.05,
            "ABC"[index],
            transform=axis.transAxes,
            fontweight="bold",
        )
    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure7_mechanics_rank_certificates")


def plot_mechanics(output_root: Path, rows: list[dict[str, float]]) -> None:
    """Plot switch-boundary displacement error for the mechanics example."""
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for index, method in enumerate(dict.fromkeys(row['method'] for row in rows)):
        subset = [
            row for row in rows
            if row["method"] == method and row["step"] > 0
        ]
        ax.plot(
            [row["time_s"] for row in subset],
            [row["mean_error"] for row in subset],
            color=OKABE_ITO[index],
            label=method,
        )
        ax.fill_between(
            [row["time_s"] for row in subset],
            [row["mean_error"] for row in subset],
            [row["q95_error"] for row in subset],
            color=OKABE_ITO[index],
            alpha=0.16,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Time after switch (s)")
    ax.set_ylabel("Displacement error (m)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure4_mechanics")


def plot_mechanics_state_errors(
    output_root: Path, rows: list[dict[str, float]]
) -> None:
    """Compare energy-weighted and raw Euclidean state-error trajectories."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    methods = tuple(dict.fromkeys(row['method'] for row in rows))
    for index, method in enumerate(methods):
        subset = [
            row for row in rows
            if row["method"] == method and row["step"] > 0
        ]
        times = [row["time_s"] for row in subset]
        for axis, mean_key, q95_key in (
            (axes[0], "mean_energy_state_error", "q95_energy_state_error"),
            (
                axes[1],
                "mean_euclidean_state_error",
                "q95_euclidean_state_error",
            ),
        ):
            means = [row[mean_key] for row in subset]
            q95 = [row[q95_key] for row in subset]
            axis.plot(
                times,
                means,
                color=OKABE_ITO[index],
                label=method,
            )
            axis.fill_between(
                times,
                means,
                q95,
                color=OKABE_ITO[index],
                alpha=0.16,
            )
    axes[0].set_ylabel(r"Energy state error, $\|e\|_G$ ($\sqrt{\mathrm{J}}$)")
    axes[1].set_ylabel("Raw Euclidean state error (coordinate-dependent)")
    for index, axis in enumerate(axes):
        axis.set_yscale("log")
        axis.set_xlabel("Time after switch (s)")
        axis.legend(frameon=False, fontsize=6)
        axis.text(-0.15, 1.05, "AB"[index], transform=axis.transAxes,
                  fontweight="bold")
    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure6_mechanics_state_errors")


def plot_contraction_metrics(
    output_root: Path,
    euclidean_power_norms: np.ndarray,
    energy_power_norms: np.ndarray,
) -> None:
    """Plot exact transition-power norms in raw and energy coordinates."""
    steps = np.arange(euclidean_power_norms.size)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    axes[0].plot(steps, energy_power_norms, color=OKABE_ITO[2],
                 label=r"Energy norm $\|A_d^k\|_G$", linewidth=1.2)
    axes[0].axhline(1.0, color="0.5", linewidth=0.8, linestyle=":")
    axes[0].set_xlabel("Suffix step, k")
    axes[0].set_ylabel(r"Induced energy norm $\|A_d^k\|_G$")
    axes[0].legend(frameon=False, loc="lower left")
    axes[0].text(-0.15, 1.05, "A", transform=axes[0].transAxes, fontweight="bold")
    axes[1].plot(
        steps,
        euclidean_power_norms,
        color=OKABE_ITO[1],
        label=r"Raw Euclidean norm $\|A_d^k\|_2$",
        linewidth=1.2,
    )
    axes[1].axhline(1.0, color="0.5", linewidth=0.8, linestyle=":")
    axes[1].set_xlabel("Suffix step, k")
    axes[1].set_ylabel(r"Induced Euclidean norm $\|A_d^k\|_2$")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].text(-0.15, 1.05, "B", transform=axes[1].transAxes, fontweight="bold")

    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure5_contraction_metrics")


def plot_scaling(output_root: Path, rows: list[dict[str, float]]) -> None:
    """Plot CPU timing and analytical operation proxy."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    methods = ("Dense attention", "SSM prefix scan", "Rank-r correction")
    markers = ("o", "s", "^")

    for idx, method in enumerate(methods):
        subset = [row for row in rows if row["method"] == method]
        lengths = [row["length"] for row in subset]

        # Panel A: CPU wall time
        axes[0].plot(
            lengths,
            [row["time_ms"] for row in subset],
            marker=markers[idx],
            color=OKABE_ITO[idx],
            label=method,
            linewidth=1.0,
        )

        # Panel B: analytical operation proxy
        axes[1].plot(
            lengths,
            [row["operation_proxy"] for row in subset],
            marker=markers[idx],
            color=OKABE_ITO[idx],
            label=method,
            linewidth=1.0,
        )

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Sequence length, T")

    axes[0].set_ylabel("CPU wall time (ms)")
    axes[1].set_ylabel("Operation-count proxy")
    axes[0].text(-0.15, 1.05, "A", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.15, 1.05, "B", transform=axes[1].transAxes, fontweight="bold")

    axes[0].legend(frameon=False, loc="upper left")
    axes[1].legend(frameon=False, loc="upper left")

    fig.tight_layout()
    save_figure(fig, output_root / "figures" / "figure3_scaling")


def write_summary(
    output_root: Path,
    rank_rows: list[dict[str, float]],
    propagation_rows: list[dict[str, float]],
    delta_rows: list[dict[str, float]],
    scaling_rows: list[dict[str, float]],
    mechanics_metrics: dict[str, float],
) -> None:
    """Create a three-line LaTeX summary table from generated results."""
    rank0 = np.mean([row["state_error"] for row in rank_rows if row["rank"] == 0])
    rank4 = np.mean([row["state_error"] for row in rank_rows if row["rank"] == 4])
    coverage = np.mean([row["coverage"] for row in rank_rows if row["rank"] == 4])
    max_ratio = max(row["ratio"] for row in propagation_rows)
    identity = max(row["identity_error"] for row in delta_rows)
    attention_last = next(
        row["time_ms"]
        for row in scaling_rows
        if row["length"] == 4096 and row["method"] == "Dense attention"
    )
    correction_last = next(
        row["time_ms"]
        for row in scaling_rows
        if row["length"] == 4096 and row["method"] == "Rank-r correction"
    )
    table = rf"""\begin{{table}}[t]
\centering
\caption{{Summary of Examples 1--5. The synthetic rank-sensitivity result is an oracle truncated-SVD feasibility prototype; the mechanics rank sweep uses fitted energy-weighted ridge maps. The direct continuation-reference experiment is reported separately.}}
\label{{tab:summary}}
\begin{{tabular}}{{lcc}}
\toprule
Quantity & Baseline/reference & Result \\
\midrule
Oracle mean state error & {rank0:.3e} & {rank4:.3e} (rank 4) \\
Rank-4 marginal coverage (oracle SVD) & -- & {coverage:.3f} \\
Maximum actual/bound ratio & -- & {max_ratio:.3f} \\
Max. mean delta identity residual & -- & {identity:.3e} \\
CPU time at $T=4096$ (ms) & {attention_last:.2f} (attention) & {correction_last:.2f} (rank correction) \\
Mechanics switch-window error (m) & {mechanics_metrics['baseline_window']:.3e} & {mechanics_metrics['corrected_window']:.3e} \\
Mechanics energy-state radius & -- & {mechanics_metrics['energy_state_radius']:.4f} \\
Selected mechanics rank & -- & {mechanics_metrics['selected_rank']} \\
Mechanics energy-radius coverage & -- & {mechanics_metrics['energy_state_radius_coverage']:.3f} \\
Spectral radius of $A_d$ & -- & {mechanics_metrics['spectral_radius']:.6f} \\
Euclidean norm $\|A_d\|_2$ & -- & {mechanics_metrics['euclidean_induced_2_norm']:.4f} \\
Peak Euclidean norm $\|A_d^k\|_2$ & -- & {mechanics_metrics['euclidean_power_norm_peak']:.4f} at $k={mechanics_metrics['euclidean_power_norm_peak_step']:.0f}$ \\
Energy norm $\|A_d\|_G$ & -- & {mechanics_metrics['energy_induced_norm']:.7f} \\
Energy norm $\|A_d^{{60}}\|_G$ & -- & {mechanics_metrics['energy_power_norm_at_suffix']:.7f} \\
Euclidean norm $\|A_d^{{60}}\|_2$ & -- & {mechanics_metrics['euclidean_power_norm_at_suffix']:.4f} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (output_root / "tables" / "results_summary.tex").write_text(table, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows to a deterministic CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig: plt.Figure, path_without_suffix: Path) -> None:
    """Save a vector PDF and a 600 dpi PNG inspection copy."""
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(path_without_suffix.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project directory containing figures/, tables/, and results/.",
    )
    parser.add_argument('--include-eth', action='store_true',
                        help='Also run the downloaded ETH record-separated experiment.')
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    for directory in ("figures", "tables", "results"):
        (output_root / directory).mkdir(parents=True, exist_ok=True)
    configure_plotting()
    write_protocol(output_root)
    from continuation_reference import run as run_continuation_reference
    run_continuation_reference(output_root)
    rank_rows = experiment_rank(output_root)
    propagation_rows = experiment_propagation(output_root)
    delta_rows = experiment_delta(output_root)
    scaling_rows = experiment_scaling(output_root)
    _, mechanics_metrics = experiment_mechanics(output_root)
    write_summary(
        output_root,
        rank_rows,
        propagation_rows,
        delta_rows,
        scaling_rows,
        mechanics_metrics,
    )
    print(f"Generated reproducible artifacts under {output_root}")
    if args.include_eth:
        from eth_experiment import run as run_eth
        run_eth(output_root)
        from rank_selection_report import report
        report(output_root)
    from qualification_audit import run as run_qualification
    run_qualification(output_root)


if __name__ == "__main__":
    main()
