"""One-dimensional split map of the method in matrix form (caseA) and its exact semidiscrete solution (caseA_exact).

U = 1 + 0.3 sin(2 pi x), nu = 0.008, f = 0.5 sin(2 pi x), Gaussian initial field (sigma = 60) with unit
root-mean-square amplitude, T = 1. Used by trotter_steps_vs_N.py.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.linalg import expm
import model_1d as B


def ic_pos(N):
    x = np.arange(N) / N
    d = (x - B.XC + 0.5) % 1 - 0.5
    u0 = np.exp(-B.SIG * d**2)
    return x, u0 / np.sqrt(np.sum(u0**2) / N), B.F_AMP * np.sin(2 * np.pi * x)


def fd_parts(N):
    h = 1.0 / N; x = np.arange(N) * h
    Ux = B.U0 + B.U1 * np.sin(2 * np.pi * x)
    K = np.zeros((N, N)); Ke = np.zeros((N, N)); Ko = np.zeros((N, N))
    for m in range(N):
        p = (m + 1) % N; a = -(Ux[m] + Ux[p]) / (4 * h)
        for M_ in (K, Ke if m % 2 == 0 else Ko):
            M_[m, p] += a; M_[p, m] -= a
    F = B.dft(N)
    Lap = F.conj().T @ np.diag(-B.NU * B.kappa_signed(N) ** 2) @ F
    return K, Ke, Ko, F, Lap


def caseA(N, dt):
    K, Ke, Ko, F, Lap = fd_parts(N)
    lam = np.exp(-B.NU * B.kappa_signed(N) ** 2 * dt / 2)
    Dh = F.conj().T @ np.diag(lam) @ F
    step = Dh @ expm(Ke * dt / 2) @ expm(Ko * dt) @ expm(Ke * dt / 2) @ Dh
    _, u, f = ic_pos(N); u = u.astype(complex)
    for _ in range(int(round(B.T_END / dt))):
        u = step @ (u + dt / 2 * f) + dt / 2 * f
    return u


def caseA_exact(N):
    K, Ke, Ko, F, Lap = fd_parts(N)
    _, u0, f = ic_pos(N)
    Aug = np.zeros((N + 1, N + 1), complex); Aug[:N, :N] = K + Lap; Aug[:N, N] = f
    return (expm(B.T_END * Aug) @ np.concatenate([u0, [1]]))[:N]
