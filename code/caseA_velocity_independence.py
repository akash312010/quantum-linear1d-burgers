"""Velocity independence of the new Case A step cost, 1D and 2D. 6 Dec 2026. Runs on RCC.
Evidence category 2 (Qiskit compilation + exact statevector simulation).

Claim tested: the compiled CX count of the new step (multiplexed advection + bit-factorized diffusion, one reused
ancilla) does not depend on the velocity field, i.e. a velocity with no few-mode structure costs the same as the
sine / Taylor-Green benchmark. All gate counts so far used the sine (1D) or Taylor-Green (2D) velocity.

Velocities (same builders as caseA_newstep_resources.py, dt = 0.02, nu = 0.008):
  1D (n = 2..10): sine   = locked legacy U = 1 + 0.3 sin 2 pi x (cfg.U)
                  bump   = 1 + 0.3 exp(-(x - 0.5)^2 / (2 * 0.05^2))           (localized, many modes)
                  random = 1 + 0.3 r_j, r_j uniform in [-1, 1], seeded per N    (no structure at all)
                  K = legacy HonestAdvectionGray(U, h, n).K_phys for every velocity; circuit = caseA_1d_story.mux_advection_1d.
  2D (n = 2..6):  tg     = Taylor-Green of model_2d (as in Fig 10 / R1)
                  vortex = U0 + periodised Gaussian vortex (caseA_step_2d, as in the forced vortex trajectories)
                  random = U0 + a * (d psi/dy, -d psi/dx), psi = white-noise random streamfunction (seeded per N),
                           spectral derivatives (Nyquist removed), scaled to max |U - U0| = 0.3; divergence-free.
Per row: joint compiled metrics (caseA_newstep_resources.tr contract), number of velocity Fourier modes needed for a
1 % and 1e-4 relative tail on that grid, and the compiled-circuit check vs the matrix map on 2 random complex inputs
(error < 1e-9 asserted; rows are recorded only if they pass).
Output: results_velindep_20261206/velocity_independence.json
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import caseA_step_2d as S2
import caseA_1d_story as S1
import caseA_newstep_resources as NS
import ibm_fake_device as IB

DT = 0.02
TOL = 1e-9
SEED = 20261206
sha = lambda b: hashlib.sha256(b).hexdigest()
LOCAL_NB = os.path.join(HERE, "legacy", "Linear_updated_May24.ipynb")
if os.path.exists(LOCAL_NB):
    S1.NB = LOCAL_NB


def modes_for_tail(field, tols=(1e-2, 1e-4)):
    """Smallest number of largest-|coefficient| Fourier modes whose omitted tail has relative 2-norm <= tol."""
    c = np.sort(np.abs(np.fft.fftn(field - np.mean(field))).ravel())[::-1]
    tot = np.sqrt(np.sum(c ** 2))
    if tot == 0:
        return {str(t): 0 for t in tols}
    tail = np.sqrt(np.maximum(tot ** 2 - np.cumsum(c ** 2), 0)) / tot
    return {str(t): int(np.argmax(tail <= t) + 1) for t in tols}


def random_fields_2d(N):
    u0, f, _, _ = S2._TG_FIELDS(N)
    r = np.random.default_rng(SEED + N)
    psi = np.real(np.fft.ifft2(r.normal(size=(N, N)) + 1j * r.normal(size=(N, N))))
    ph = np.fft.fft2(psi); ph[N // 2, :] = 0; ph[:, N // 2] = 0
    k = C.kappa_signed(N)
    dy = np.real(np.fft.ifft2(1j * k[None, :] * ph)); dx = np.real(np.fft.ifft2(1j * k[:, None] * ph))
    a = 0.3 / np.max(np.sqrt(dy ** 2 + dx ** 2))
    return u0, f, C.U0 + a * dy, -a * dx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, nargs="+", default=list(range(2, 11)))
    ap.add_argument("--n2", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--out", default=os.path.join(HERE, "results_velindep_20261206"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import qiskit
    rows = []; L, prov = S1.load_legacy()

    def record(dim, n, vel, t, check, modes, extra=None):
        row = dict(dim=dim, n=n, grid=(f"{2 ** n}" if dim == 1 else f"{2 ** n}x{2 ** n}"), velocity=vel, dt=DT,
                   joint=NS.metrics(t), check_max_abs_error=check, velocity_modes_for_tail=modes, **(extra or {}))
        rows.append(row)
        print(json.dumps(dict(dim=dim, n=n, vel=vel, cx=row["joint"]["cx"], depth=row["joint"]["depth"],
                              modes=modes, err=check)), flush=True)

    # ---------------- 1D
    for n in a.n1:
        cfg = S1.legacy_cfg(L, n); N = cfg.N; IB.C2.NU = cfg.nu; x = np.arange(N) * cfg.h
        lam = np.exp(-cfg.nu * (2 * np.pi * np.fft.fftfreq(N, d=cfg.h)) ** 2 * DT / 2)
        vels = dict(sine=np.array(cfg.U, float),
                    bump=1 + 0.3 * np.exp(-(x - 0.5) ** 2 / (2 * 0.05 ** 2)),
                    random=1 + 0.3 * np.random.default_rng(SEED + N).uniform(-1, 1, N))
        for vel, U in vels.items():
            K = L["HonestAdvectionGray"](U, cfg.h, n).K_phys; Atr = S1.trotter_matrix(K, n, DT)
            ref = lambda v: lam * NS.fft_o(Atr @ NS.ifft_o(lam * v))
            qc, _ = NS.step_1d(n, DT, K, S1.mux_advection_1d(K, n, DT)); t = NS.tr(qc); err = 0.0
            for k in range(2):
                v = NS.rand_state(n, SEED + 31 * n + k)
                psi, r = NS.run_dynamic(t, NS.embed(v, n + 1), n); assert r < TOL
                err = max(err, float(np.max(np.abs(psi[:N] - ref(v)))))
            assert err < TOL, (n, vel, err)
            record(1, n, vel, t, err, modes_for_tail(U))

    # ---------------- 2D
    fields = dict(tg=S2._TG_FIELDS, vortex=S2._vortex_fields, random=random_fields_2d)
    for n in a.n2:
        N = 2 ** n
        for vel, fn in fields.items():
            C.grid_fields = fn                         # same mechanism as caseA_step_2d.set_velocity
            _, _, Ux, Uy = fn(N)
            ts = time.time(); qc, _ = NS.step_2d(n, DT, "A_mux"); t = NS.tr(qc); err = 0.0
            for k in range(2):
                v = NS.rand_state(2 * n, SEED + 131 * n + k)
                psi, r = NS.run_dynamic(t, NS.embed(v, 2 * n + 1), 2 * n); assert r < TOL
                err = max(err, float(np.max(np.abs(psi[: 4 ** n] - S2.reference_step(n, DT, v)))))
            assert err < TOL, (n, vel, err)
            divU = float(np.max(np.abs(np.real(np.fft.ifft2(1j * C.kappa_signed(N)[:, None] * np.fft.fft2(Ux)
                                                              + 1j * C.kappa_signed(N)[None, :] * np.fft.fft2(Uy))))))
            record(2, n, vel, t, err, dict(Ux=modes_for_tail(Ux), Uy=modes_for_tail(Uy)),
                   dict(max_abs_spectral_divU=divU, seconds=round(time.time() - ts, 1)))
    C.grid_fields = S2._TG_FIELDS

    files = {f: sha(open(os.path.join(HERE, f), "rb").read()) for f in
             ("caseA_velocity_independence.py", "caseA_newstep_resources.py", "caseA_1d_story.py", "caseA_step_2d.py",
              "caseA_mux_2d.py", "ibm_fake_device.py", "circuit_tools_2d.py", "model_2d.py", "caseA_2d_qiskit.py")}
    rep = dict(meta=dict(date="2026-12-06", category="2 (compiled circuits + exact statevector)",
                         qiskit=qiskit.__version__, contract="caseA_newstep_resources.tr (opt 1, seed 7, no coupling map)",
                         dt=DT, nu=C.NU, seed=SEED, legacy=prov, source_sha256=files,
                         slurm_job=os.environ.get("SLURM_JOB_ID", "local"), seconds=round(time.time() - t0, 1)), rows=rows)
    json.dump(rep, open(os.path.join(a.out, "velocity_independence.json"), "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)
