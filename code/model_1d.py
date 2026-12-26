"""One-dimensional model: parameters, unitary DFT and signed wavenumbers.

u_t = -1/2 [U u_x + (U u)_x] + nu u_xx + f on [0, 1), U = U0 + U1 sin(2 pi x), f = F_AMP sin(2 pi x),
Gaussian initial field exp(-SIG (x - XC)^2), final time T_END.
"""
import numpy as np

L_, U0, U1, SIG, XC = 1.0, 1.0, 0.3, 60.0, 0.5
NU, T_END, F_AMP = 0.008, 1.0, 0.5


def kappa_signed(N):
    k = np.arange(N)
    return 2 * np.pi * np.where(k < N // 2, k, k - N)


def dft(N):
    return np.fft.fft(np.eye(N)) / np.sqrt(N)
