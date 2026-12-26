"""R4-A (evidence category 3, Aer noise with IBM calibration snapshots): ONE full CASE A step on
the 2D 4x4 grid, the paper's main method.

Input (|0,0>+|1,0>+|0,1>+|1,1>)/2 in the Fourier basis, dt = 0.02, two readout bases, preset pass manager
at optimization level 3, seed_transpiler 7. The step is caseA_step_2d.full_circuit:
  D(dt/2) -> QFT_y QFT_x -> Case A advection -> QFT^-1 -> D(dt/2), mid-circuit measure/reset of
  the single diffusion ancilla after every factor; acceptance = all diffusion bits 0.
Variants:
  A_mux  : multiplexed Case A. Ideal AND noisy Aer runs in both bases.
  A_orig : original Gray-code Case A. Routed resources + IDEAL Aer run only (verifies the routed
           circuit); label "compiled only; no noisy execution".
Targets: Case A matrix map (caseA_step_2d.reference_step), position basis via Statevector of the
uncompiled QFT basis change. TVD(ideal, uniform) >= 0.4 is asserted per basis before any run.
Local mode: exact-amplitude check of the compiled step (all 16 basis states, 3 random states and the
structured input, both variants) and an ideal Aer shot test of the full circuits.
A single homogeneous step: not tomography, not fidelity, not the forced hybrid loop.
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import circuit_tools_2d as QB
import caseA_step_2d as S
import r4_ibmfake_structured as R4

DT = R4.DT
N_BITS = 2
VARIANTS = ("A_mux", "A_orig")


def targets(n, v):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    ref = S.reference_step(n, DT, v); P = float(np.linalg.norm(ref) ** 2); out = {}
    for basis in ("fourier", "position"):
        if basis == "fourier":
            amp = ref
        else:
            qc = QuantumCircuit(2 * n); R4.add_basis_change(qc, n, basis)
            amp = Statevector(ref / np.sqrt(P)).evolve(qc).data * np.sqrt(P)
        p = np.abs(amp) ** 2 / P
        out[basis] = dict(ref=amp, tvd_ideal_vs_uniform=R4.tvd(p, np.full(4 ** n, 4.0 ** -n)))
        assert out[basis]["tvd_ideal_vs_uniform"] >= 0.4, (basis, out[basis]["tvd_ideal_vs_uniform"])
    return out, P


def exact_check(n, v, rng):
    rows = []
    probes = [np.eye(4 ** n)[k].astype(complex) for k in range(4 ** n)]
    for _ in range(3):
        w = rng.normal(size=4 ** n) + 1j * rng.normal(size=4 ** n); probes.append(w / np.linalg.norm(w))
    probes.append(v)
    for var in VARIANTS:
        segs = S.compiled_segments(n, DT, var, opt=1); err = perr = res = 0.0
        for w in probes:
            psi, P = S.run_segments(segs, QB.embed(w, n)); ref = S.reference_step(n, DT, w)
            err = max(err, float(np.max(np.abs(psi[: 4 ** n] - ref))))
            res = max(res, float(np.max(np.abs(psi[4 ** n:]))))
            perr = max(perr, abs(P - float(np.linalg.norm(ref) ** 2)))
        rows.append(dict(variant=var, probes=len(probes), max_component_error=err, ancilla_residue=res,
                         success_probability_error=perr))
        assert err < 1e-9 and res < 1e-10 and perr < 1e-9, rows[-1]
    return rows


def check_ideal(r):
    assert abs(r["z"]) < 5 and r["tvd_conditional_on_acceptance"] < 3 * r["tvd_shot_bound"], r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "run"], required=True)
    ap.add_argument("--backends", nargs="+", default=["FakeFez", "FakeMarrakesh", "FakeTorino", "FakeBrisbane"])
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "results_2d"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    S.set_velocity("tg")
    n = N_BITS; nd = 2 * n; v = R4.structured_input(n)
    tg, P_ref = targets(n, v)
    exact = exact_check(n, v, np.random.default_rng(20261130))
    print("targets", {b: round(t["tvd_ideal_vs_uniform"], 4) for b, t in tg.items()}, "P_ref", round(P_ref, 8),
          "| exact", [(e["variant"], f"{e['max_component_error']:.1e}") for e in exact], flush=True)
    rows = []
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    ideal = AerSimulator(method="statevector")
    if a.mode == "local":
        for var in VARIANTS:
            for basis in ("fourier", "position"):
                qc = transpile(S.full_circuit(n, DT, var, v, basis), ideal, seed_transpiler=7)
                r = dict(variant=var, basis=basis, ideal=R4.IF.run_counts(ideal, qc, a.shots, a.seed, nd, tg[basis]["ref"]))
                check_ideal(r["ideal"]); r["ideal"].pop("raw_counts"); rows.append(r)
                print(var, basis, {k: round(r["ideal"][k], 4) for k in ("acceptance", "z", "tvd_conditional_on_acceptance")}, flush=True)
    else:
        from qiskit.transpiler import generate_preset_pass_manager
        from qiskit_ibm_runtime import fake_provider as fp
        for bname in a.backends:
            backend = getattr(fp, bname)()
            pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=7)
            noisy = AerSimulator.from_backend(backend)
            for var in VARIANTS:
                for basis in ("fourier", "position"):
                    ts = time.time(); ref = tg[basis]["ref"]
                    isa = pm.run(S.full_circuit(n, DT, var, v, basis))
                    r = dict(backend=bname, backend_version=str(getattr(backend, "backend_version", None)),
                             case="2D_4x4_structured_caseA", variant=var, basis=basis,
                             input="(|0,0>+|1,0>+|0,1>+|1,1>)/2 (Fourier modes)",
                             tvd_ideal_vs_uniform=tg[basis]["tvd_ideal_vs_uniform"],
                             full=R4.IF.resources(isa, backend), layout_full=R4.IF.layout_of(isa))
                    r["ideal"] = R4.IF.run_counts(ideal, isa, a.shots, a.seed, nd, ref)
                    check_ideal(r["ideal"])
                    if var == "A_mux":
                        r["noisy"] = R4.IF.run_counts(noisy, isa, a.shots, a.seed, nd, ref)
                    else:
                        r["note"] = "compiled only; no noisy execution"
                    r["seconds"] = round(time.time() - ts, 1); rows.append(r)
                    print(bname, var, basis, dict(two_qubit=r["full"]["two_qubit"], depth=r["full"]["depth"],
                          esp=r["full"]["esp"], noisy_tvd=r.get("noisy", {}).get("tvd_conditional_on_acceptance"),
                          noisy_acc=r.get("noisy", {}).get("acceptance")), flush=True)
    meta = QB.meta()
    for f in ("r4_caseA_structured.py", "caseA_step_2d.py", "caseA_mux_2d.py", "caseA_2d_qiskit.py",
              "r4_ibmfake_structured.py", "ibm_fake_device.py"):
        meta["sha256_" + f] = hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    try:
        import qiskit_ibm_runtime; meta["qiskit_ibm_runtime"] = qiskit_ibm_runtime.__version__
    except Exception:
        meta["qiskit_ibm_runtime"] = "unavailable"
    fn = os.path.join(a.out, f"r4_caseA_structured_{a.mode}{('_' + a.tag) if a.tag else ''}_{os.environ.get('SLURM_JOB_ID', 'local')}.json")
    json.dump(dict(meta=meta, args=vars(a), dt=DT, P_ref=P_ref, exact_checks=exact,
                   targets={b: dict(tvd_ideal_vs_uniform=t["tvd_ideal_vs_uniform"]) for b, t in tg.items()},
                   rows=rows, status="PASS", seconds=round(time.time() - t0, 1)), open(fn, "w"), indent=1, default=float)
    print("PASS ->", fn)
