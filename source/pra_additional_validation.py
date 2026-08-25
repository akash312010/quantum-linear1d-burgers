"""Independent final validations for the PRA advection--diffusion manuscript.

The studies in this file complement, rather than overwrite, notebook Studies
A--H.  They provide:

* a manufactured-solution grid-convergence test for the full PDE;
* a measured remainder for the ancilla-loss/dissipation asymptotic identity;
* a velocity-amplitude and velocity-wavenumber robustness sweep; and
* a threshold sweep for the actual source-corrected state preparation.

The implementation is independent of Qiskit so that every reported number can
be checked directly from the semidiscrete matrices.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, norm


@dataclass(frozen=True)
class ValidationConfig:
    length: float = 1.0
    velocity_base: float = 1.0
    velocity_amplitude: float = 0.3
    velocity_wavenumber: int = 1
    viscosity: float = 0.008
    forcing_amplitude: float = 0.5
    gaussian_width: float = 60.0
    gaussian_center: float = 0.5
    production_dt: float = 1.0e-3
    final_time: float = 1.0
    threshold: float = 1.0e-10


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows were produced for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def centered_advection(n: int, cfg: ValidationConfig, amplitude: float, wavenumber: int):
    h = cfg.length / n
    x = np.arange(n) * h
    velocity = cfg.velocity_base + amplitude * np.sin(
        2.0 * np.pi * wavenumber * x / cfg.length
    )
    dc = np.zeros((n, n), dtype=float)
    for i in range(n):
        dc[i, (i + 1) % n] = 1.0 / (2.0 * h)
        dc[i, (i - 1) % n] = -1.0 / (2.0 * h)
    raw = -np.diag(velocity) @ dc
    k = 0.5 * (raw - raw.T)
    return x, h, velocity, k


def spectral_diffusion_matrix(n: int, cfg: ValidationConfig):
    h = cfg.length / n
    kappa = 2.0 * np.pi * np.fft.fftfreq(n, d=h)
    identity = np.eye(n, dtype=complex)
    transformed = np.fft.fft(identity, axis=0)
    d = np.fft.ifft(
        (-cfg.viscosity * kappa**2)[:, None] * transformed, axis=0
    )
    return np.real_if_close(d, tol=1000), kappa


def even_odd_blocks(k: np.ndarray):
    n = k.shape[0]
    k_even = np.zeros_like(k)
    k_odd = np.zeros_like(k)
    for i in range(0, n, 2):
        j = (i + 1) % n
        k_even[i, j], k_even[j, i] = k[i, j], k[j, i]
    for i in range(1, n, 2):
        j = (i + 1) % n
        k_odd[i, j], k_odd[j, i] = k[i, j], k[j, i]
    return k_even, k_odd


def physical_case(
    n: int,
    cfg: ValidationConfig,
    amplitude: float | None = None,
    wavenumber: int | None = None,
):
    amp = cfg.velocity_amplitude if amplitude is None else amplitude
    wave = cfg.velocity_wavenumber if wavenumber is None else wavenumber
    x, h, velocity, k = centered_advection(n, cfg, amp, wave)
    d, kappa = spectral_diffusion_matrix(n, cfg)
    k_even, k_odd = even_odd_blocks(k)
    forcing = cfg.forcing_amplitude * np.sin(2.0 * np.pi * x / cfg.length)
    u0 = np.exp(-cfg.gaussian_width * (x - cfg.gaussian_center) ** 2)
    u0 = u0.astype(complex) / np.linalg.norm(u0)
    return x, h, velocity, forcing.astype(complex), u0, k, d, k_even, k_odd, kappa


def split_components(k_even, k_odd, d, dt: float):
    diffusion_half = expm(0.5 * dt * d)
    advection = (
        expm(0.5 * dt * k_even)
        @ expm(dt * k_odd)
        @ expm(0.5 * dt * k_even)
    )
    return diffusion_half, advection


def diffusion_success(before: np.ndarray, after: np.ndarray) -> float:
    denominator = float(np.vdot(before, before).real)
    if denominator <= 0.0:
        return 1.0
    return float(np.vdot(after, after).real / denominator)


def spectral_dissipation(u: np.ndarray, h: float, kappa: np.ndarray, viscosity: float):
    derivative = np.fft.ifft(1j * kappa * np.fft.fft(u))
    energy = 0.5 * h * float(np.vdot(u, u).real)
    epsilon = viscosity * h * float(np.vdot(derivative, derivative).real)
    return energy, epsilon


def exact_affine_final(k, d, forcing, u0, final_time: float):
    n = len(u0)
    augmented = np.zeros((n + 1, n + 1), dtype=complex)
    augmented[:n, :n] = k + d
    augmented[:n, n] = forcing
    state = np.concatenate([u0, np.ones(1, dtype=complex)])
    return (expm(final_time * augmented) @ state)[:n]


def rel_l2(value: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def manufactured_fields(x: np.ndarray, t: float, cfg: ValidationConfig):
    alpha = 2.0 * np.pi / cfg.length
    decay = np.exp(-t)
    u = decay * (np.sin(2.0 * alpha * x) + 0.2 * np.cos(3.0 * alpha * x))
    ux = decay * (
        2.0 * alpha * np.cos(2.0 * alpha * x)
        - 0.6 * alpha * np.sin(3.0 * alpha * x)
    )
    uxx = decay * (
        -(2.0 * alpha) ** 2 * np.sin(2.0 * alpha * x)
        - 0.2 * (3.0 * alpha) ** 2 * np.cos(3.0 * alpha * x)
    )
    velocity = cfg.velocity_base + cfg.velocity_amplitude * np.sin(alpha * x)
    velocity_x = cfg.velocity_amplitude * alpha * np.cos(alpha * x)
    forcing = (
        -u
        + velocity * ux
        + 0.5 * velocity_x * u
        - cfg.viscosity * uxx
    )
    return u, forcing


def manufactured_convergence(cfg: ValidationConfig):
    rows: list[dict] = []
    previous_error = None
    final_time = 0.1
    for nq in range(4, 9):
        n = 2**nq
        x, _, _, k = centered_advection(
            n, cfg, cfg.velocity_amplitude, cfg.velocity_wavenumber
        )
        _, kappa = spectral_diffusion_matrix(n, cfg)
        u_initial, _ = manufactured_fields(x, 0.0, cfg)

        def rhs(t, u):
            _, forcing = manufactured_fields(x, t, cfg)
            diffusion = np.fft.ifft(
                -cfg.viscosity * kappa**2 * np.fft.fft(u)
            )
            return k @ u + diffusion + forcing

        solution = solve_ivp(
            rhs,
            (0.0, final_time),
            u_initial.astype(complex),
            method="DOP853",
            rtol=1.0e-11,
            atol=1.0e-13,
        )
        if not solution.success:
            raise RuntimeError(f"Manufactured solve failed at N={n}: {solution.message}")
        exact, _ = manufactured_fields(x, final_time, cfg)
        error = rel_l2(solution.y[:, -1], exact)
        order = np.nan
        if previous_error is not None:
            order = np.log2(previous_error / error)
        rows.append(
            {
                "nq": nq,
                "N": n,
                "final_time": final_time,
                "relative_L2_error": error,
                "observed_spatial_order": order,
                "nfev": solution.nfev,
                "rtol": 1.0e-11,
                "atol": 1.0e-13,
            }
        )
        previous_error = error
    return rows


def postselection_remainder(cfg: ValidationConfig):
    rows: list[dict] = []
    previous = None
    n = 16
    for dt in [0.004, 0.002, 0.001, 0.0005]:
        (
            _,
            h,
            _,
            forcing,
            u,
            _,
            d,
            k_even,
            k_odd,
            kappa,
        ) = physical_case(n, cfg)
        diffusion_half, advection = split_components(k_even, k_odd, d, dt)
        losses: list[float] = []
        predictions: list[float] = []
        remainders: list[float] = []
        nsteps = round(cfg.final_time / dt)
        for _ in range(nsteps):
            energy_before, epsilon_before = spectral_dissipation(
                u, h, kappa, cfg.viscosity
            )
            prepared = u + 0.5 * dt * forcing
            first = diffusion_half @ prepared
            p_first = diffusion_success(prepared, first)
            advected = advection @ first
            second = diffusion_half @ advected
            p_second = diffusion_success(advected, second)
            u_new = second + 0.5 * dt * forcing
            energy_after, epsilon_after = spectral_dissipation(
                u_new, h, kappa, cfg.viscosity
            )
            probability = p_first * p_second
            loss = 1.0 - probability
            prediction = dt * (
                0.5 * (epsilon_before + epsilon_after)
                / (0.5 * (energy_before + energy_after))
            )
            losses.append(loss)
            predictions.append(prediction)
            remainders.append(loss - prediction)
            u = u_new

        max_remainder = float(np.max(np.abs(remainders)))
        observed_order = np.nan
        if previous is not None:
            previous_dt, previous_remainder = previous
            observed_order = np.log(previous_remainder / max_remainder) / np.log(
                previous_dt / dt
            )
        rows.append(
            {
                "N": n,
                "dt": dt,
                "steps": nsteps,
                "max_loss": float(np.max(losses)),
                "mean_loss": float(np.mean(losses)),
                "max_abs_remainder": max_remainder,
                "rms_remainder": float(np.sqrt(np.mean(np.square(remainders)))),
                "max_remainder_over_dt_squared": max_remainder / dt**2,
                "observed_remainder_order": observed_order,
                "correlation": float(np.corrcoef(losses, predictions)[0, 1]),
            }
        )
        previous = (dt, max_remainder)
    return rows


def robustness_sweep(cfg: ValidationConfig):
    rows: list[dict] = []
    n = 32
    dt = cfg.production_dt
    final_time = cfg.final_time
    for amplitude in [0.0, 0.3, 0.6, 0.9]:
        for wavenumber in [1, 2, 4]:
            (
                _,
                _,
                velocity,
                forcing,
                u,
                k,
                d,
                k_even,
                k_odd,
                _,
            ) = physical_case(n, cfg, amplitude, wavenumber)
            exact = exact_affine_final(k, d, forcing, u, final_time)
            diffusion_half, advection = split_components(k_even, k_odd, d, dt)
            probabilities: list[float] = []
            for _ in range(round(final_time / dt)):
                prepared = u + 0.5 * dt * forcing
                first = diffusion_half @ prepared
                p_first = diffusion_success(prepared, first)
                advected = advection @ first
                second = diffusion_half @ advected
                p_second = diffusion_success(advected, second)
                probabilities.append(p_first * p_second)
                u = second + 0.5 * dt * forcing
            rows.append(
                {
                    "N": n,
                    "velocity_amplitude": amplitude,
                    "velocity_wavenumber": wavenumber,
                    "velocity_min": float(np.min(velocity)),
                    "velocity_max": float(np.max(velocity)),
                    "relative_L2_error_vs_exact_semidiscrete": rel_l2(u, exact),
                    "mean_P_DAD": float(np.mean(probabilities)),
                    "min_P_DAD": float(np.min(probabilities)),
                    "cumulative_log10_P": float(
                        np.sum(np.log10(np.maximum(probabilities, 1.0e-300)))
                    ),
                }
            )
    return rows


def threshold_sweep(cfg: ValidationConfig):
    n = 64
    (
        _,
        _,
        _,
        forcing,
        u,
        _,
        d,
        k_even,
        k_odd,
        _,
    ) = physical_case(n, cfg)
    dt = cfg.production_dt
    diffusion_half, advection = split_components(k_even, k_odd, d, dt)
    thresholds = [1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12]
    counts = {threshold: [] for threshold in thresholds}
    discarded = {threshold: [] for threshold in thresholds}
    for _ in range(round(cfg.final_time / dt)):
        prepared = u + 0.5 * dt * forcing
        coeff = np.fft.fft(prepared / np.linalg.norm(prepared)) / np.sqrt(n)
        for threshold in thresholds:
            keep = np.abs(coeff) > threshold
            counts[threshold].append(int(np.count_nonzero(keep)))
            discarded[threshold].append(float(np.linalg.norm(coeff[~keep])))
        u = diffusion_half @ prepared
        u = advection @ u
        u = diffusion_half @ u
        u = u + 0.5 * dt * forcing

    rows: list[dict] = []
    for threshold in thresholds:
        eta_max = max(discarded[threshold])
        rows.append(
            {
                "N": n,
                "threshold": threshold,
                "K_min": min(counts[threshold]),
                "K_median": float(np.median(counts[threshold])),
                "K_max": max(counts[threshold]),
                "K_final": counts[threshold][-1],
                "discarded_norm_max": eta_max,
                "discarded_norm_sum": sum(discarded[threshold]),
                "normalized_one_step_error_bound_at_eta_max": (
                    2.0 * eta_max / np.sqrt(max(1.0 - eta_max**2, 1.0e-30))
                ),
            }
        )
    return rows


def structure_checks(cfg: ValidationConfig):
    rows: list[dict] = []
    for nq in range(3, 9):
        n = 2**nq
        _, _, _, k = centered_advection(
            n, cfg, cfg.velocity_amplitude, cfg.velocity_wavenumber
        )
        d, _ = spectral_diffusion_matrix(n, cfg)
        rows.append(
            {
                "nq": nq,
                "N": n,
                "K_skew_defect_2": float(norm(k + k.conj().T, 2)),
                "D_hermitian_defect_2": float(norm(d - d.conj().T, 2)),
                "D_max_eigenvalue": float(np.max(np.linalg.eigvalsh(d)).real),
                "D_min_eigenvalue": float(np.min(np.linalg.eigvalsh(d)).real),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("paper_results_run") / "StudyI_AdditionalValidation",
    )
    args = parser.parse_args()
    cfg = ValidationConfig()

    outputs = {
        "manufactured_spatial_convergence.csv": manufactured_convergence(cfg),
        "postselection_remainder.csv": postselection_remainder(cfg),
        "velocity_robustness.csv": robustness_sweep(cfg),
        "threshold_sweep.csv": threshold_sweep(cfg),
        "structure_checks.csv": structure_checks(cfg),
    }
    for filename, rows in outputs.items():
        write_csv(args.outdir / filename, rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "validation_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(cfg), handle, indent=2)
    print(f"Wrote {len(outputs)} validation tables to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
