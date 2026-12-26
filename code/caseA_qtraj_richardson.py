"""Richardson extrapolation of forced 2D CASE A Qiskit trajectories (evidence category 2 + classical post-processing).

Re-runs caseA_qtraj_2d.trajectory (actual transpiled Case A gates, opt 1, exact amplitudes, ideal preparation) and KEEPS the
final fields, which the original runs did not save. For each pair (dt, dt/2) it forms the classical Richardson combination
    R(dt) = (4 u(dt/2) - u(dt)) / 3,
valid because the symmetric Strang step (source half, D, A, D, source half) has an even error expansion. Errors of the base
and extrapolated fields are measured against the independent Case A semidiscrete forced reference model_2d.exact_caseA(N)
(DOP853, rtol 1e-12), exactly as in caseA_qtraj_2d.py. Richardson is post-processing of two reconstructed fields, not a
fourth-order quantum step; both runs need their own readout.
Usage: python caseA_qtraj_richardson.py --velocity tg --forcing cosy --n 3 4 --dt 0.02 0.01 0.005 0.0025
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import caseA_step_2d as S
import circuit_tools_2d as QB
from caseA_qtraj_2d import trajectory

rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--dt", type=float, nargs="+", default=[0.02, 0.01, 0.005, 0.0025])
    ap.add_argument("--T", type=float, default=5.0)
    ap.add_argument("--forcing", choices=["cosy", "sincos", "none"], default="cosy")
    ap.add_argument("--velocity", choices=["tg", "vortex"], default="tg")
    ap.add_argument("--opt", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "results_local_caseA"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    dts = sorted(a.dt, reverse=True)
    for x, y in zip(dts, dts[1:]):
        assert abs(x / y - 2) < 1e-12, "dt list must halve"
    S.set_velocity(a.velocity)
    forced = a.forcing != "none"
    C.FORCING = "cosy" if a.forcing == "cosy" else "sincos"; C.F_AMP = 0.5 if forced else 0.0
    C.T_END = a.T
    out_rows = []
    for n in a.n:
        N = 2 ** n; ex = C.exact_caseA(N); fields = {}; base = []
        for dt in dts:
            steps = int(round(a.T / dt)); assert abs(steps * dt - a.T) < 1e-12
            ts = time.time(); r = trajectory(n, dt, steps, forced, "qiskit", "A_mux", a.opt)
            u = C.from_hat(r["uh"], N); fields[dt] = u
            uA = C.run_caseA(N, dt); r2 = rel(u, uA)
            assert r2 < 1e-9, (n, dt, r2)                       # same check as caseA_qtraj_2d.py (relative)
            base.append(dict(dt=dt, steps=steps, split_error=rel(u, ex), rel_vs_run_caseA=r2,
                             max_accumulated_traj_discrepancy=max(r["series"]["err"]), cx_per_step=r["cx_per_step_compiled"],
                             seconds=round(time.time() - ts, 1)))
            print(n, dt, {k: base[-1][k] for k in ("split_error", "rel_vs_run_caseA", "seconds")}, flush=True)
        rich = []
        for x, y in zip(dts, dts[1:]):
            R = (4 * fields[y] - fields[x]) / 3
            rich.append(dict(dt=x, dt_half=y, richardson_error=rel(R, ex)))
        for lst, key in ((base, "split_error"), (rich, "richardson_error")):
            for p, q in zip(lst, lst[1:]):
                q["observed_order"] = float(np.log2(p[key] / q[key]))
        out_rows.append(dict(n=n, grid=f"{N}x{N}", base=base, richardson=rich))
        print(n, "richardson", [(r_["dt"], f"{r_['richardson_error']:.3e}", round(r_.get("observed_order", float('nan')), 3)) for r_ in rich], flush=True)
    meta = QB.meta()
    for f in ("caseA_qtraj_richardson.py", "caseA_qtraj_2d.py", "caseA_step_2d.py", "caseA_mux_2d.py", "model_2d.py"):
        meta["sha256_" + f] = hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    meta.update(nu=C.NU, U0=C.U0, F_AMP=C.F_AMP, forcing_shape=C.FORCING, velocity=a.velocity,
                vortex=S.VORTEX if a.velocity == "vortex" else None,
                note="Richardson = classical post-processing of two reconstructed fields; ideal preparation and exact amplitudes")
    fn = os.path.join(a.out, f"caseA_qtraj_richardson_{a.velocity}_{a.forcing}_n{'-'.join(map(str, a.n))}_local.json")
    json.dump(dict(meta=meta, args=vars(a), rows=out_rows, status="PASS", seconds=round(time.time() - t0, 1)), open(fn, "w"), indent=1)
    print("PASS ->", fn, round(time.time() - t0, 1), "s")
