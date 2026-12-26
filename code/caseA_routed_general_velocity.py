"""F2: routed resources of the current step for velocities other than sine / Taylor-Green. 6 Dec 2026.
Runs on RCC. Evidence category 2 (Qiskit compilation + exact statevector simulation of the routed circuit).

Why: caseA_routed_resources.py (job 13463643) routed the step for the sine (1D) and Taylor-Green (2D) velocities only.
Those fields give exactly-zero multiplexor angles that the compiler removes (velocity_independence.json), so their depth
and possibly their routed counts are optimistic for a general velocity. This run repeats the routed study for the
general velocities of caseA_velocity_independence.py, with the same compilation targets and the same validation:
  1D (n = 2..10): bump = 1 + 0.3 exp(-(x-0.5)^2/(2*0.05^2)); random = 1 + 0.3 r_j, r_j ~ U[-1,1], seed 20261206 + N
                  K = legacy HonestAdvectionGray(U, h, n).K_phys; circuit = step_1d with caseA_1d_story.mux_advection_1d
  2D (n = 2..6):  vortex = caseA_step_2d._vortex_fields; random = caseA_velocity_independence.random_fields_2d
                  (C.grid_fields replaced, same mechanism as caseA_velocity_independence.py)
Targets (identical to caseA_routed_resources.py): all-to-all (NS.tr), FakeFez coupling map with routing seeds 7, 11, 23
(basis cx/rz/sx/x + measure/reset, opt 1), FakeFez native preset pass manager (opt 1, seed 7, cz).
Validation: reuses caseA_routed_resources.check / run_routed unchanged (output vs matrix map on 2 random inputs, error
< 1e-9, idle routing qubits end in 0; circuits with more than 20 active qubits are recorded as not simulated).
caseA_routed_resources.py itself is not modified (its hash stays the one recorded for job 13463643).
Output: results_routed_20261206/routed_general_<dim>_<velocity>.json
Usage: python caseA_routed_general_velocity.py --dim 1|2 --velocity bump|random|vortex [--n ...]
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
import caseA_routed_resources as RR
import caseA_velocity_independence as VI

DT = RR.DT
SEED_VEL = VI.SEED
sha = lambda p: hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, choices=[1, 2], required=True)
    ap.add_argument("--velocity", choices=["bump", "random", "vortex"], required=True)
    ap.add_argument("--n", type=int, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", default=os.path.join(HERE, "results_routed_20261206"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    assert (a.dim, a.velocity) in {(1, "bump"), (1, "random"), (2, "vortex"), (2, "random")}
    ns = a.n or (list(range(2, 11)) if a.dim == 1 else [2, 3, 4, 5, 6])
    import qiskit, qiskit_ibm_runtime
    from qiskit import transpile
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeFez
    be = FakeFez(); cmap = be.coupling_map
    pm_native = generate_preset_pass_manager(optimization_level=1, backend=be, seed_transpiler=7)
    native_ops = sorted(be.target.operation_names)
    name2q = "cz" if "cz" in native_ops else ("ecr" if "ecr" in native_ops else "cx")
    rows = []

    def check_all(t, w, nd, ins, ref):
        err = res = 0.0
        for v in ins:
            psi, r = NS.run_dynamic(t, NS.embed(v, w), nd); err = max(err, float(np.max(np.abs(psi[:2 ** nd] - ref(v))))); res = max(res, r)
        assert err < RR.TOL and res < RR.TOL, ("all-to-all check failed", err, res)
        return dict(check_max_abs_error=err)

    def study(dim, n, qc, w, nd, ref):
        ts = time.time(); ins = [NS.rand_state(nd, a.seed + 97 * n + 7 * k) for k in range(2)]
        row = dict(dim=dim, n=n, grid=(f"{2 ** n}" if dim == 1 else f"{2 ** n}x{2 ** n}"), velocity=a.velocity,
                   variant="new", width=w, dt=DT)
        ta = NS.tr(qc); row["all_to_all"] = dict(NS.metrics(ta), **check_all(ta, w, nd, ins, ref))
        row["heavyhex_cx"] = []
        for s in RR.SEEDS:
            th = transpile(qc, coupling_map=cmap, basis_gates=NS.BASIS + ["measure", "reset"], optimization_level=1,
                           seed_transpiler=s, qubits_initially_zero=False)
            m = RR.metrics_2q(th, "cx"); m["seed"] = s
            m.update(RR.check(th, w, nd, ins, ref) if (s == 7 or w <= 11) else dict(validated=False, note="seed check skipped (width > 11)"))
            row["heavyhex_cx"].append(m)
        try:
            tn = pm_native.run(qc); m = RR.metrics_2q(tn, name2q); m.update(RR.check(tn, w, nd, ins, ref))
            row["fez_native"] = m
        except Exception as e:
            row["fez_native"] = dict(error=f"{type(e).__name__}: {e}"[:400])
        cx_a = row["all_to_all"]["cx"]; cx_h = row["heavyhex_cx"][0]["twoq"]
        row["routing_overhead_cx_seed7"] = cx_h / cx_a if cx_a else None
        row["seconds"] = round(time.time() - ts, 1); rows.append(row)
        print(json.dumps(dict(dim=dim, n=n, vel=a.velocity, all_to_all=cx_a, depth=row["all_to_all"]["depth"],
                              heavyhex=[r["twoq"] for r in row["heavyhex_cx"]],
                              heavyhex_depth=row["heavyhex_cx"][0]["depth"], native=row["fez_native"].get("twoq"),
                              active=row["heavyhex_cx"][0].get("active_qubits"),
                              err=row["heavyhex_cx"][0].get("check_max_abs_error"), s=row["seconds"])), flush=True)

    if a.dim == 1:
        L, prov = S1.load_legacy()
        for n in ns:
            cfg = S1.legacy_cfg(L, n); N = cfg.N; IB.C2.NU = cfg.nu; x = np.arange(N) * cfg.h
            U = (1 + 0.3 * np.exp(-(x - 0.5) ** 2 / (2 * 0.05 ** 2)) if a.velocity == "bump"
                 else 1 + 0.3 * np.random.default_rng(SEED_VEL + N).uniform(-1, 1, N))
            K = L["HonestAdvectionGray"](U, cfg.h, n).K_phys; Atr = S1.trotter_matrix(K, n, DT)
            lam = np.exp(-cfg.nu * (2 * np.pi * np.fft.fftfreq(N, d=cfg.h)) ** 2 * DT / 2)
            ref = lambda v, lam=lam, Atr=Atr: lam * NS.fft_o(Atr @ NS.ifft_o(lam * v))
            qc, _ = NS.step_1d(n, DT, K, S1.mux_advection_1d(K, n, DT)); study(1, n, qc, n + 1, n, ref)
    else:
        prov = None
        C.grid_fields = S2._vortex_fields if a.velocity == "vortex" else VI.random_fields_2d
        for n in ns:
            qc, _ = NS.step_2d(n, DT, "A_mux")
            study(2, n, qc, 2 * n + 1, 2 * n, lambda v, n=n: S2.reference_step(n, DT, v))
        C.grid_fields = S2._TG_FIELDS

    files = {f: sha(f) for f in ("caseA_routed_general_velocity.py", "caseA_routed_resources.py", "caseA_velocity_independence.py",
                                 "caseA_newstep_resources.py", "caseA_1d_story.py", "caseA_step_2d.py", "caseA_mux_2d.py",
                                 "ibm_fake_device.py", "model_2d.py")}
    rep = dict(meta=dict(date="2026-12-06", category="2 (compiled circuits + exact statevector)",
                         dim=a.dim, velocity=a.velocity, qiskit=qiskit.__version__,
                         qiskit_ibm_runtime=qiskit_ibm_runtime.__version__, backend="FakeFez", native_2q=name2q,
                         heavyhex=dict(seeds=RR.SEEDS, optimization_level=1, qubits_initially_zero=False), dt=DT,
                         velocity_seed=SEED_VEL, legacy=prov, source_sha256=files, max_active_for_check=RR.MAX_ACTIVE,
                         slurm_job=os.environ.get("SLURM_JOB_ID", "local"), seconds=round(time.time() - t0, 1)), rows=rows)
    json.dump(rep, open(os.path.join(a.out, f"routed_general_{a.dim}d_{a.velocity}.json"), "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)
