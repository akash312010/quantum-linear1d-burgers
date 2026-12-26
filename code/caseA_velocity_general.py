"""Case A with a velocity OUTSIDE the few-harmonic Taylor-Green class (evidence category 1, matrix).

Velocity: U = (U0 + dpsi/dy, -dpsi/dx), psi = periodised Gaussian vortex (caseA_step_2d.VORTEX:
centre (0.25, 0.5), width s = 0.08, peak swirl speed 0.3), divergence-free in the continuum. Its
Fourier content is reported (number of modes needed per tolerance), so the class is documented.
PDE (continuum skew form = advective form for div U = 0):
    u_t = -1/2 [U.grad u + div(U u)] + nu Lap u + f,   Gaussian IC and forcing as in model_2d.
Reference: independent pseudo-spectral solve on 256^2 (FFT derivatives, DOP853 rtol 1e-11),
resolution checked against 128^2.
Case A (same split map as the circuits, model_2d.run_caseA with the vortex velocity):
    space(N) = ||exact_caseA(N) - ref|| / ||ref||   (FD semidiscrete vs PDE)
    split(N, dt) = ||run_caseA(N, dt) - exact_caseA(N)|| / ||exact_caseA(N)||
    total(N, dt) = ||run_caseA(N, dt) - ref|| / ||ref||, with Strang orders.
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.integrate import solve_ivp
import model_2d as C
import caseA_step_2d as S

rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))


def spectral_reference(N, T):
    """Real-valued pseudo-spectral solve (rfft2); only the final state is stored (t_eval=[T])."""
    u0, f, Ux, Uy = C.grid_fields(N)
    kx = C.kappa_signed(N); ky = 2 * np.pi * np.arange(N // 2 + 1)
    KX, KY = np.meshgrid(kx, ky, indexing="ij"); lap = -(KX ** 2 + KY ** 2)
    F, Fi = np.fft.rfft2, lambda h: np.fft.irfft2(h, s=(N, N))
    def rhs(t, y):
        w = y.reshape(N, N); wh = F(w); a, b = F(Ux * w), F(Uy * w)
        adv = -0.5 * (Ux * Fi(1j * KX * wh) + Uy * Fi(1j * KY * wh) + Fi(1j * KX * a + 1j * KY * b))
        return (adv + C.NU * Fi(lap * wh) + f).ravel()
    sol = solve_ivp(rhs, (0, T), u0.ravel().astype(float), method="DOP853", rtol=1e-11, atol=1e-13, t_eval=[T])
    assert sol.success, sol.message
    return sol.y[:, -1].astype(complex), int(sol.nfev)


def sample(ref, Nref, N):
    return ref.reshape(Nref, Nref)[:: Nref // N, :: Nref // N].ravel()


def harmonic_content(N=256):
    _, _, Ux, Uy = C.grid_fields(N)
    out = {}
    for name, U in (("Ux", Ux - C.U0), ("Uy", Uy)):
        a = np.abs(np.fft.fft2(U) / N ** 2).ravel(); a = np.sort(a)[::-1]; tot = np.sqrt(np.sum(a ** 2))
        tail = np.sqrt(np.maximum(tot ** 2 - np.cumsum(a ** 2), 0)) / tot
        out[name] = {f"modes_for_rel_tail_{t:g}": int(np.argmax(tail <= t) + 1) for t in (1e-2, 1e-4, 1e-6)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=float, default=0.008)
    ap.add_argument("--forcing", choices=["cosy", "sincos", "none"], default="cosy")
    ap.add_argument("--T", type=float, default=5.0)
    ap.add_argument("--Ns", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--dts", type=float, nargs="+", default=[0.02, 0.01, 0.005])
    ap.add_argument("--out", default=os.path.join(HERE, "results_local_caseA"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    S.set_velocity("vortex")
    C.NU, C.T_END = a.nu, a.T
    C.FORCING = "cosy" if a.forcing == "cosy" else "sincos"; C.F_AMP = 0.0 if a.forcing == "none" else 0.5
    out = dict(config=dict(nu=a.nu, forcing=a.forcing, T=a.T, U0=C.U0, vortex=S.VORTEX, SIG=C.SIG, F_AMP=C.F_AMP),
               velocity_harmonics=harmonic_content())
    print("harmonics", out["velocity_harmonics"], flush=True)
    ref, nfev = spectral_reference(256, a.T)
    ref128, _ = spectral_reference(128, a.T)
    out["ref"] = dict(N_ref=256, nfev=nfev, resolution_128_vs_256=rel(ref128, sample(ref, 256, 128)))
    print("ref", out["ref"], round(time.time() - t0, 1), "s", flush=True)
    A = {}
    for N in a.Ns:
        ex = C.exact_caseA(N); r = sample(ref, 256, N); rows = []
        for dt in a.dts:
            u = C.run_caseA(N, dt)
            rows.append(dict(dt=dt, split=rel(u, ex), total=rel(u, r)))
        for x, y in zip(rows, rows[1:]):
            y["split_order"] = float(np.log2(x["split"] / y["split"])) if abs(x["dt"] / y["dt"] - 2) < 1e-9 else None
        A[str(N)] = dict(space=rel(ex, r), runs=rows)
        print("A", N, f"space {A[str(N)]['space']:.2e}", [(x["dt"], f"{x['split']:.2e}", f"{x['total']:.2e}") for x in rows],
              round(time.time() - t0, 1), "s", flush=True)
    out["caseA"] = A
    out["meta"] = dict(category="1 (matrix; Case A split map as in the circuits; pseudo-spectral PDE reference)",
                       sha256={f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
                               for f in ("caseA_velocity_general.py", "caseA_step_2d.py", "model_2d.py")},
                       numpy=np.__version__, seconds=round(time.time() - t0, 1))
    fn = os.path.join(a.out, f"caseA_vortex_nu{a.nu:g}_{a.forcing}.json")
    json.dump(out, open(fn, "w"), indent=1)
    print("saved", fn, round(time.time() - t0, 1), "s")
