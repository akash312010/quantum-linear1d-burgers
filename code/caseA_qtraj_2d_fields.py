"""2D trajectories of the compiled step with the solution fields saved. Runs on RCC. 15 Dec 2026.
Evidence category 2: full D-A-D step compiled by Qiskit to {CX, Rz, SX, X} and evolved with the exact statevector,
one post-selection (projection of the ancilla on 0) per diffusion factor. State preparation is ideal (the normalized
field is loaded directly) and the output amplitudes are read exactly; no shots, no noise, no hardware.

caseA_qtraj_2d.py ran the same trajectories but stored only errors, energy and probabilities. This script repeats the
same loop with the same compiled segments (caseA_step_2d) and stores u(x, y) at the requested times.
Checks, all must pass:
  * every step agrees with the matrix form of the split map (relative difference < 1e-8, as in caseA_qtraj_2d.py);
  * the splitting error, final energy and log total success probability equal the stored scalar run (--stored file).
Reference field at each saved time: semi-discrete solution, model_2d.exact_caseA (DOP853, rtol 1e-12).
Output: <out>/fields_<velocity>_<forcing>_n<n>_dt<dt>_<job>.npz (fields) and .json (checks, settings, hashes).
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import circuit_tools_2d as QB
import caseA_step_2d as S

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5); ap.add_argument("--dt", type=float, default=0.005)
ap.add_argument("--times", type=float, nargs="+", default=[1.0, 5.0])
ap.add_argument("--velocity", choices=["tg", "vortex"], default="tg")
ap.add_argument("--forcing", choices=["cosy", "sincos", "none"], default="cosy")
ap.add_argument("--stored", default="", help="JSON of caseA_qtraj_2d.py with the same n, dt, velocity, forcing")
ap.add_argument("--out", default=os.path.join(HERE, "results_fields_2d"))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()

S.set_velocity(a.velocity); forced = a.forcing != "none"
C.FORCING = "cosy" if a.forcing == "cosy" else "sincos"; C.F_AMP = 0.5 if forced else 0.0
n, N, dt = a.n, 2 ** a.n, a.dt; T = max(a.times); steps = int(round(T / dt))
save = {int(round(t / dt)): t for t in a.times}
assert all(abs(k * dt - t) < 1e-12 for k, t in save.items())

segs = S.compiled_segments(n, dt, "A_mux", 1)
cx = int(sum(s.count_ops().get("cx", 0) for k, s in segs if k == "qc"))
u0, f, Ux, Uy = C.grid_fields(N)
uh = C.to_hat(u0.ravel(), N); fh = C.to_hat(f.ravel(), N) if forced else 0 * uh
ref = uh.copy(); logP = 0.0; worst = res = 0.0; out = {}
for k in range(1, steps + 1):
    v = uh + dt / 2 * fh; nv = np.linalg.norm(v)
    psi, P = S.run_segments(segs, QB.embed(v / nv, n))
    res = max(res, float(np.max(np.abs(psi[4 ** n:]))))
    uh = psi[: 4 ** n] * nv + dt / 2 * fh; logP += float(np.log(P))
    ref = S.reference_step(n, dt, ref + dt / 2 * fh) + dt / 2 * fh
    worst = max(worst, float(np.linalg.norm(uh - ref) / np.linalg.norm(ref)))
    assert worst < 1e-8 and res < 1e-9, (k, worst, res)
    if k in save: out[save[k]] = C.from_hat(uh, N).reshape(N, N); print("saved t =", save[k], flush=True)

rows, arr = [], dict(x=np.arange(N) / N, y=np.arange(N) / N, u0=u0, Ux=Ux, Uy=Uy, f=f * (1.0 if forced else 0.0))
for t, u in sorted(out.items()):
    C.T_END = t; ex = C.exact_caseA(N).reshape(N, N); tag = f"t{t:g}"
    arr["u_" + tag] = u.real; arr["ref_" + tag] = ex.real
    rows.append(dict(t=t, split_error=float(np.linalg.norm(u - ex) / np.linalg.norm(ex)), max_abs_error=float(np.max(np.abs(u - ex))),
                     max_imag=float(np.max(np.abs(u.imag))), energy=float(np.sum(np.abs(u) ** 2) / (2 * N ** 2)),
                     u_min=float(u.real.min()), u_max=float(u.real.max())))
    print(rows[-1], flush=True)

chk = None
if a.stored:
    s = [r for r in json.load(open(a.stored))["rows"] if r["n"] == n and abs(r["dt"] - dt) < 1e-15]
    assert len(s) == 1 and s[0]["velocity"] == a.velocity and s[0]["forcing"] == a.forcing and abs(s[0]["T"] - T) < 1e-12
    s = s[0]; chk = dict(split_error=abs(rows[-1]["split_error"] - s["split_error_vs_caseA_semidiscrete"]),
                         energy=abs(rows[-1]["energy"] - s["E_final"]), logP=abs(logP - s["log_total_P"]), cx=cx - s["cx_per_step_compiled"])
    print("difference from the stored run:", chk, flush=True)
    assert chk["split_error"] < 1e-8 and chk["energy"] < 1e-8 and chk["logP"] < 1e-7 and chk["cx"] == 0, chk

name = os.path.join(a.out, f"fields_{a.velocity}_{a.forcing}_n{n}_dt{dt:g}_{os.environ.get('SLURM_JOB_ID', 'local')}")
np.savez_compressed(name + ".npz", **arr)
meta = QB.meta()
for g in (os.path.basename(__file__), "caseA_step_2d.py", "caseA_mux_2d.py", "caseA_2d_qiskit.py", "model_2d.py"):
    meta["sha256_" + g] = hashlib.sha256(open(os.path.join(HERE, g), "rb").read()).hexdigest()
json.dump(dict(meta=meta, args=vars(a), nu=C.NU, steps=steps, cx_per_step=cx, log_total_P=logP, max_step_diff_vs_matrix=worst,
               max_ancilla_residue=res, rows=rows, diff_vs_stored=chk, status="PASS", seconds=round(time.time() - t0, 1)), open(name + ".json", "w"), indent=1)
print("PASS ->", name, round(time.time() - t0, 1), "s")
