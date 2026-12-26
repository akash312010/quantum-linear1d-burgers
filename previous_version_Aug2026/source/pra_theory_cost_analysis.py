"""Theory and end-to-end resource audit for the PRA manuscript.

This module is intentionally independent of Qiskit.  It reconstructs the
implemented semidiscrete operators, measures spatial consistency and local
splitting defects, records spectral support, and produces transparent resource
estimates.  It complements (and does not overwrite) Studies A--G in the
notebook.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.linalg import expm, norm


@dataclass(frozen=True)
class AuditConfig:
    length: float = 1.0
    velocity_base: float = 1.0
    velocity_amplitude: float = 0.3
    velocity_wavenumber: int = 1
    viscosity: float = 0.008
    forcing_amplitude: float = 0.5
    gaussian_width: float = 60.0
    gaussian_center: float = 0.5
    final_time: float = 1.0
    production_dt: float = 1.0e-3
    spectral_threshold: float = 1.0e-10
    measurement_tvd_target: float = 1.0e-2


def commutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b - b @ a


def grid_fields(nq: int, cfg: AuditConfig):
    n = 2**nq
    h = cfg.length / n
    x = np.arange(n) * h
    u_vel = cfg.velocity_base + cfg.velocity_amplitude * np.sin(
        2.0 * np.pi * cfg.velocity_wavenumber * x / cfg.length
    )
    forcing = cfg.forcing_amplitude * np.sin(2.0 * np.pi * x / cfg.length)
    u0 = np.exp(-cfg.gaussian_width * (x - cfg.gaussian_center) ** 2)
    u0 = u0.astype(complex) / np.linalg.norm(u0)
    return x, h, u_vel, forcing.astype(complex), u0


def semidiscrete_operators(nq: int, cfg: AuditConfig):
    """Return K, D, even/odd K blocks and the signed Fourier wavenumbers."""
    x, h, velocity, forcing, u0 = grid_fields(nq, cfg)
    n = len(x)
    dc = np.zeros((n, n), dtype=complex)
    for i in range(n):
        dc[i, (i + 1) % n] = 1.0 / (2.0 * h)
        dc[i, (i - 1) % n] = -1.0 / (2.0 * h)

    raw_advection = -np.diag(velocity) @ dc
    k = 0.5 * (raw_advection - raw_advection.conj().T)

    k_even = np.zeros_like(k)
    k_odd = np.zeros_like(k)
    for i in range(0, n, 2):
        j = (i + 1) % n
        k_even[i, j], k_even[j, i] = k[i, j], k[j, i]
    for i in range(1, n, 2):
        j = (i + 1) % n
        k_odd[i, j], k_odd[j, i] = k[i, j], k[j, i]

    kappa = 2.0 * np.pi * np.fft.fftfreq(n, d=h)
    fourier = np.exp(-1j * np.outer(np.arange(n), np.arange(n)) * 2.0 * np.pi / n)
    fourier /= np.sqrt(n)
    d = fourier.conj().T @ np.diag(-cfg.viscosity * kappa**2) @ fourier
    return x, h, velocity, forcing, u0, k, d, k_even, k_odd, kappa


def augment(generator: np.ndarray, source: np.ndarray | None = None) -> np.ndarray:
    """Embed a linear or affine generator in one extra homogeneous coordinate."""
    n = generator.shape[0]
    out = np.zeros((n + 1, n + 1), dtype=complex)
    out[:n, :n] = generator
    if source is not None:
        out[:n, n] = source
    return out


def strang_commutator_proxy(nq: int, cfg: AuditConfig) -> dict[str, float]:
    """Leading nested-commutator norm proxy for the three symmetric splittings."""
    _, _, _, source, _, k, d, ke, ko, _ = semidiscrete_operators(nq, cfg)
    zero = np.zeros_like(k)
    s_aug = augment(zero, source)
    d_aug = augment(d)
    k_aug = augment(k)
    ke_aug = augment(ke)
    ko_aug = augment(ko)
    h_aug = d_aug + k_aug

    def pair_proxy(a: np.ndarray, b: np.ndarray) -> float:
        # Leading BCH coefficients for exp(dt*A/2) exp(dt*B) exp(dt*A/2).
        return (
            norm(commutator(a, commutator(a, b)), 2) / 24.0
            + norm(commutator(b, commutator(b, a)), 2) / 12.0
        )

    source_outer = pair_proxy(s_aug, h_aug)
    diffusion_advection = pair_proxy(d_aug, k_aug)
    even_odd_advection = pair_proxy(ke_aug, ko_aug)
    return {
        "nq": nq,
        "N": 2**nq,
        "source_outer_proxy": source_outer,
        "diffusion_advection_proxy": diffusion_advection,
        "even_odd_advection_proxy": even_odd_advection,
        "total_proxy": source_outer + diffusion_advection + even_odd_advection,
        "K_skew_defect_2": norm(k + k.conj().T, 2),
        "D_hermitian_defect_2": norm(d - d.conj().T, 2),
        "D_largest_eigenvalue": float(np.max(np.linalg.eigvalsh(d)).real),
    }


def exact_and_split_maps(nq: int, dt: float, cfg: AuditConfig):
    _, _, _, source, _, k, d, ke, ko, _ = semidiscrete_operators(nq, cfg)
    n = k.shape[0]
    identity_aug = np.eye(n + 1, dtype=complex)
    source_half = identity_aug.copy()
    source_half[:n, n] = 0.5 * dt * source
    diff_half = augment(expm(0.5 * dt * d))
    diff_half[-1, -1] = 1.0
    adv_second = expm(0.5 * dt * ke) @ expm(dt * ko) @ expm(0.5 * dt * ke)
    adv_aug = augment(adv_second)
    adv_aug[-1, -1] = 1.0
    split = source_half @ diff_half @ adv_aug @ diff_half @ source_half
    exact = expm(augment(k + d, source) * dt)
    return exact, split


def temporal_defect_rows(
    nq_values: Iterable[int], dt_values: Iterable[float], cfg: AuditConfig
):
    rows: list[dict[str, float]] = []
    for nq in nq_values:
        previous = None
        for dt in sorted(dt_values, reverse=True):
            exact, split = exact_and_split_maps(nq, dt, cfg)
            defect = norm(split - exact, 2)
            order = np.nan
            if previous is not None:
                dt_prev, err_prev = previous
                order = np.log(err_prev / defect) / np.log(dt_prev / dt)
            rows.append(
                {
                    "nq": nq,
                    "N": 2**nq,
                    "dt": dt,
                    "one_step_operator_defect_2": defect,
                    "observed_local_order": order,
                    "defect_over_dt_cubed": defect / dt**3,
                }
            )
            previous = (dt, defect)
    return rows


def scaled_temporal_defect_rows(nq_values: Iterable[int], cfg: AuditConfig):
    """Resolve the local asymptotic regime while the diffusive norm grows as N^2."""
    rows: list[dict[str, float]] = []
    for nq in nq_values:
        n = 2**nq
        dt_n_squared_values = [0.64, 0.32, 0.16, 0.08]
        dt_values = [value / n**2 for value in dt_n_squared_values]
        for row in temporal_defect_rows([nq], dt_values, cfg):
            row["dt_times_N_squared"] = row["dt"] * n**2
            rows.append(row)
    return rows


def spatial_consistency_rows(nq_values: Iterable[int], cfg: AuditConfig):
    """Test K_h against -0.5*(U*u_x + (U*u)_x) for a periodic smooth field."""
    rows: list[dict[str, float]] = []
    previous = None
    for nq in sorted(nq_values):
        x, _, velocity, _, _, k, _, _, _, _ = semidiscrete_operators(nq, cfg)
        alpha = 2.0 * np.pi / cfg.length
        test = np.sin(2.0 * alpha * x) + 0.2 * np.cos(3.0 * alpha * x)
        test_x = 2.0 * alpha * np.cos(2.0 * alpha * x) - 0.6 * alpha * np.sin(
            3.0 * alpha * x
        )
        velocity_x = (
            cfg.velocity_amplitude
            * cfg.velocity_wavenumber
            * alpha
            * np.cos(cfg.velocity_wavenumber * alpha * x)
        )
        exact = -velocity * test_x - 0.5 * velocity_x * test
        rel = np.linalg.norm(k @ test - exact) / np.linalg.norm(exact)
        order = np.nan
        if previous is not None:
            rel_previous = previous
            order = np.log2(rel_previous / rel)
        rows.append({"nq": nq, "N": 2**nq, "relative_L2_error": rel, "order": order})
        previous = rel
    return rows


def spectral_support_rows(nq_values: Iterable[int], cfg: AuditConfig):
    """Track support of the actual source-corrected state, not the source alone."""
    rows: list[dict[str, float]] = []
    for nq in nq_values:
        _, _, _, source, u, _, d, ke, ko, _ = semidiscrete_operators(nq, cfg)
        dt = cfg.production_dt
        diff_half = expm(0.5 * dt * d)
        adv = expm(0.5 * dt * ke) @ expm(dt * ko) @ expm(0.5 * dt * ke)
        counts: list[int] = []
        discarded: list[float] = []
        for _ in range(round(cfg.final_time / dt)):
            prepared = u + 0.5 * dt * source
            coeff = np.fft.fft(prepared / np.linalg.norm(prepared)) / np.sqrt(len(u))
            keep = np.abs(coeff) > cfg.spectral_threshold
            counts.append(int(np.count_nonzero(keep)))
            discarded.append(float(np.linalg.norm(coeff[~keep])))
            u = diff_half @ prepared
            u = adv @ u
            u = diff_half @ u
            u = u + 0.5 * dt * source
        rows.append(
            {
                "nq": nq,
                "N": 2**nq,
                "threshold": cfg.spectral_threshold,
                "K_min": min(counts),
                "K_median": float(np.median(counts)),
                "K_max": max(counts),
                "K_final": counts[-1],
                "discarded_norm_max": max(discarded),
                "discarded_norm_sum": sum(discarded),
            }
        )
    return rows


def resource_rows(nq_values: Iterable[int], cfg: AuditConfig):
    """Logical operation counts and measurement lower-bound proxies."""
    rows: list[dict[str, float]] = []
    steps = round(cfg.final_time / cfg.production_dt)
    for nq in nq_values:
        n = 2**nq
        # E[TVD] <= 0.5*sqrt((N-1)/shots) for a multinomial histogram.
        shots_tvd = int(np.ceil((n - 1) / (4.0 * cfg.measurement_tvd_target**2)))
        rows.append(
            {
                "nq": nq,
                "N": n,
                "peak_qubits_kernel": nq + 1,
                "advection_multicontrolled_Ry": 3 * n // 2,
                "controls_per_advection_rotation": nq - 1,
                "diffusion_UCRY_blocks": 2,
                "diffusion_mode_rotations_logical": 2 * n,
                "Fourier_transforms": 3,
                "Fourier_two_qubit_gates_idealized": 3 * nq * (nq - 1) // 2,
                "velocity_parameters_loaded": n,
                "worst_case_prep_scaling_Kn_times_nq": n * nq,
                "time_steps": steps,
                "histogram_shots_for_expected_TVD_target": shots_tvd,
                "generic_amplitude_tomography_copy_proxy_N_over_eps2": int(
                    np.ceil(n / cfg.measurement_tvd_target**2)
                ),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("paper_results_run") / "StudyH_TheoryCost",
    )
    parser.add_argument("--max-nq", type=int, default=6)
    args = parser.parse_args()
    cfg = AuditConfig()
    nq_values = list(range(3, args.max_nq + 1))
    # The finer values are needed to reach the asymptotic local-error regime
    # after the even--odd commutator constant grows under grid refinement.
    dt_values = [
        0.02,
        0.01,
        0.005,
        0.0025,
        0.00125,
        0.000625,
        0.0003125,
    ]

    outputs = {
        "commutator_bounds.csv": [strang_commutator_proxy(nq, cfg) for nq in nq_values],
        "temporal_local_defects.csv": temporal_defect_rows(nq_values, dt_values, cfg),
        "temporal_scaled_defects.csv": scaled_temporal_defect_rows(nq_values, cfg),
        "spatial_consistency.csv": spatial_consistency_rows(nq_values, cfg),
        "spectral_support.csv": spectral_support_rows(nq_values, cfg),
        "resource_estimates.csv": resource_rows(range(3, max(12, args.max_nq) + 1), cfg),
    }
    for filename, rows in outputs.items():
        write_csv(args.outdir / filename, rows)

    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "audit_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(cfg), handle, indent=2)
    print(f"Wrote {len(outputs)} audit tables to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
