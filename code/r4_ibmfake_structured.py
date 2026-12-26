"""Input state, readout bases and distance used by the one-step noise-model study (r4_caseA_structured.py).

Input (Fourier modes, 4x4 grid): v = (|0,0> + |1,0> + |0,1> + |1,1>) / 2.
Readout: "fourier" measures the data register directly; "position" applies one QFT per axis first.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import circuit_tools_2d as QB
import ibm_fake_device as IF

DT = IF.DT


def structured_input(n):
    N = 2 ** n; v = np.zeros(N * N, complex)
    for kx, ky in ((0, 0), (1, 0), (0, 1), (1, 1)):
        v[kx * N + ky] = 0.5            # index = kx * N + ky (x register = high bits)
    return v / np.linalg.norm(v)


def add_basis_change(qc, n, basis):
    from qiskit.circuit.library import QFTGate
    if basis == "position":
        qc.append(QFTGate(n), QB.reg(n, "y")); qc.append(QFTGate(n), QB.reg(n, "x"))


def tvd(p, q): return float(0.5 * np.sum(np.abs(p - q)))
