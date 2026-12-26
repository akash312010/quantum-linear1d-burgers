"""Classical reference of the long 1D run (Fig. 6(c), Fig. 14, Table IV): steady state, slowest mode, field at T = 50.

Semidiscrete system u' = A u + f with A = K + D (theory_cost_analysis.semidiscrete_operators), n_q = 4. No circuit.
  steady state       A u_s = -f
  slowest mode       eigenvalue of A with the largest real part; timescale = -1 / real part
  approach           ||u(t) - u_s|| / ||u_s|| at 400 times up to 8 timescales
  field at T = 50    DOP853, relative tolerance 1e-12
The result is compared with the stored tables in results/14_long_run_classical. Run: python long_run_classical.py
"""
import csv, os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import theory_cost_analysis as T

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "14_long_run_classical")


def table(name):
    with open(os.path.join(D, name), newline="") as f: r = list(csv.reader(f))
    return r[0], np.array(r[1:], float)


x, _, _, f, u0, K, Dm, _, _, _ = T.semidiscrete_operators(4, T.AuditConfig()); f, u0 = f.real, u0.real
A = (K + Dm); assert np.abs(A.imag).max() < 1e-9; A = A.real
us = np.linalg.solve(A, -f); w = np.linalg.eigvals(A); slow = w[np.argmax(w.real)].real; end = -8 / slow
dist = lambda u: np.linalg.norm(u - us) / np.linalg.norm(us)
h, s = table("summary.csv"); s = dict(zip(h, s[0]))
print("condition number", np.linalg.cond(A), "stored", s["cond_A"]); print("slowest eigenvalue", slow, "stored", s["slow_eig_re"])
print("timescale", -1 / slow, "stored", s["timescale"], "| residual of the steady state", np.linalg.norm(A @ us + f))
ok = [np.isclose(np.linalg.cond(A), s["cond_A"], rtol=1e-6), np.isclose(slow, s["slow_eig_re"], rtol=1e-6), np.isclose(end, s["T_classical_ref"], rtol=1e-6)]
_, a = table("approach.csv"); d = [dist(us + expm(t * A) @ (u0 - us)) for t in a[:, 0]]
print("approach: largest difference from stored", np.abs(d - a[:, 1]).max()); ok.append(np.abs(d - a[:, 1]).max() < 1e-6)
u = solve_ivp(lambda t, y: A @ y + f, (0, 50), u0, method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]; _, b = table("solution_T50.csv")
print("field at T = 50: largest difference from stored", np.abs(u - b[:, 1]).max(), "| steady state", np.abs(us - b[:, 2]).max())
print("relative distance to the steady state at T = 50:", dist(u)); ok += [np.abs(u - b[:, 1]).max() < 1e-6, np.abs(us - b[:, 2]).max() < 1e-6]
print("agrees with the stored tables:", all(ok)); raise SystemExit(0 if all(ok) else 1)
