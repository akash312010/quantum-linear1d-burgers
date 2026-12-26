"""Two-dimensional model: grid fields, Fourier transforms, the split map of the method (matrix form) and its reference.

  U = (U0 + A sin(2 pi x) cos(2 pi y),  -A cos(2 pi x) sin(2 pi y)),   div U = 0   (Taylor-Green flow with a mean flow)
  u_t = -1/2 [U.grad u + div(U u)] + nu Lap u + f

Advection: centered finite-difference skew-symmetric operator in position space. The neighboring pairs form the groups
x-even, x-odd, y-even, y-odd; each group is a direct sum of 2x2 rotations.
Diffusion: exact separable Fourier damping lambda_x lambda_y.
run_caseA: forced trajectory with the ordered split map, the same map as the circuit.
exact_caseA: reference solution of the semidiscrete system (DOP853).
"""
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

U0, AMP, NU, SIG, F_AMP, T_END = 1.0, 0.3, 0.008, 60.0, 0.5, 1.0
# forcing shape: 'sincos' = 0.5 sin(2pi x)cos(2pi y) (swept by the mean flow U0, weak net effect)
#                'cosy'   = 0.5 cos(2pi y)           (cross-stream, not swept; builds a forced state)
FORCING = 'sincos'


def kappa_signed(N):
    k = np.arange(N)
    return 2 * np.pi * np.where(k < N // 2, k, k - N)


def grid_fields(N):
    x = np.arange(N) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    dx = (X - 0.5 + 0.5) % 1 - 0.5; dy = (Y - 0.5 + 0.5) % 1 - 0.5
    u0 = np.exp(-SIG * (dx**2 + dy**2)); u0 /= np.sqrt(np.sum(u0**2) / N**2)  # continuum-normalised
    f = (F_AMP * np.cos(2 * np.pi * Y) if FORCING == 'cosy'
         else F_AMP * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y))
    Ux = U0 + AMP * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    Uy = -AMP * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    return u0, f, Ux, Uy


def to_hat(v, N):
    return (np.fft.fft2(v.reshape(N, N)) / N).ravel()


def from_hat(vh, N):
    return np.fft.ifft2(vh.reshape(N, N) * N).ravel()


# ---------------- split map of the method (matrix form) ----------------
def caseA_edges(N):
    """Edge lists (p, q, weight) for groups x-even, x-odd, y-even, y-odd."""
    h = 1.0 / N
    _, _, Ux, Uy = grid_fields(N)
    idx = lambda i, j: (i % N) * N + (j % N)
    groups = {g: [] for g in ("xe", "xo", "ye", "yo")}
    for i in range(N):
        for j in range(N):
            # x-edge (i,j)-(i+1,j): K[p,q] = -(Ux_p + Ux_q)/(4h)
            p, q = idx(i, j), idx(i + 1, j)
            groups["xe" if i % 2 == 0 else "xo"].append((p, q, -(Ux[i, j] + Ux[(i + 1) % N, j]) / (4 * h)))
            p, q = idx(i, j), idx(i, j + 1)
            groups["ye" if j % 2 == 0 else "yo"].append((p, q, -(Uy[i, j] + Uy[i, (j + 1) % N]) / (4 * h)))
    return groups


def caseA_K(N):
    rows, cols, vals = [], [], []
    for g in caseA_edges(N).values():
        for p, q, w in g:
            rows += [p, q]; cols += [q, p]; vals += [w, -w]
    return sp.csr_matrix((vals, (rows, cols)), shape=(N * N, N * N))


def edge_rotation(edges, tau, size):
    """exp(tau * sum w (|p><q| - |q><p|)) for disjoint edges: 2x2 rotations."""
    d = np.ones(size); rows, cols, vals = [], [], []
    for p, q, w in edges:
        cth, sth = np.cos(w * tau), np.sin(w * tau)
        d[p] = cth; d[q] = cth
        rows += [p, q]; cols += [q, p]; vals += [sth, -sth]
    return (sp.diags(d) + sp.csr_matrix((vals, (rows, cols)), shape=(size, size))).tocsr()


def run_caseA(N, dt):
    G = caseA_edges(N)
    size = N * N
    order = ["xe", "xo", "ye", "yo"]
    half = {g: edge_rotation(G[g], dt / 2, size) for g in order[:-1]}
    full_last = edge_rotation(G["yo"], dt, size)
    kx = kappa_signed(N)
    lam = np.exp(-NU * (kx[:, None] ** 2 + kx[None, :] ** 2) * dt / 2)
    damp = lambda v: np.fft.ifft2(lam * np.fft.fft2(v.reshape(N, N))).ravel()
    u0, f, _, _ = grid_fields(N)
    u = u0.ravel().astype(complex); f = f.ravel()
    for _ in range(int(round(T_END / dt))):
        v = damp(u + dt / 2 * f)
        for g in order[:-1]:
            v = half[g] @ v
        v = full_last @ v
        for g in reversed(order[:-1]):
            v = half[g] @ v
        u = damp(v) + dt / 2 * f
    return u


def exact_caseA(N):
    K = caseA_K(N)
    kx = kappa_signed(N)
    lap = -NU * (kx[:, None] ** 2 + kx[None, :] ** 2)
    u0, f, _, _ = grid_fields(N)
    f = f.ravel()
    rhs = lambda t, u: K @ u + np.fft.ifft2(lap * np.fft.fft2(u.reshape(N, N))).ravel() + f
    sol = solve_ivp(rhs, (0, T_END), u0.ravel().astype(complex), method="DOP853",
                    rtol=1e-12, atol=1e-14)
    return sol.y[:, -1]
