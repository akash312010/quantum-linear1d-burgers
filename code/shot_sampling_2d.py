"""Final-state shot sampling for forced 2D CASE A trajectories -- the 2D counterpart of the 1D sampling study
(final-state sampling, depolarizing-plus-readout noise on the SAMPLING circuit only). Evidence category 2/3.

1. Run the forced Case A Qiskit trajectory (caseA_qtraj_2d.trajectory: transpiled gates, opt 1, ideal preparation, exact
   amplitudes) and keep the final field u(x, y); check it against model_2d.run_caseA (relative < 1e-9).
2. Target distribution p_j = |u_j|^2 / ||u||^2 over the N^2 position outcomes (index x*N + y, y in the low bits).
3. Sampling circuit: Qiskit StatePreparation of u/||u|| on 2n qubits, transpiled (cx/rz/sx/x, opt 1, seed 7), measured.
   Ideal: AerSimulator, shots N_s in SHOTS, R repetitions (different seeds) -> mean and std of TVD; compared with the
   standard bound E[TVD] <= 1/2 sqrt((M - 1)/N_s), M = N^2.
   Noisy: depolarizing p1 = 1e-3 on 1q gates, p2 on CX, symmetric readout error 2% --
   with p2 in P2LIST at 2e4 shots.
This tests reading out the final distribution only. It is NOT a noisy multistep D-A-D run, not phase-sensitive
reconstruction (signs are lost), and not an IBM device-snapshot model (that is the separate one-step R4-A study).
Usage: python shot_sampling_2d.py
"""
import hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import caseA_step_2d as S
import circuit_tools_2d as QB
from caseA_qtraj_2d import trajectory

SHOTS = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
REPS = 10
P2LIST = [0.001, 0.005, 0.01, 0.02]
CONFIGS = [("tg", "cosy", 3), ("tg", "cosy", 4), ("vortex", "cosy", 4)]
DT, T = 0.01, 5.0


def final_field(velocity, forcing, n):
    S.set_velocity(velocity); forced = forcing != "none"
    C.FORCING = "cosy" if forcing == "cosy" else "sincos"; C.F_AMP = 0.5 if forced else 0.0; C.T_END = T
    N = 2 ** n; steps = int(round(T / DT))
    r = trajectory(n, DT, steps, forced, "qiskit", "A_mux", 1)
    u = C.from_hat(r["uh"], N).ravel(); uA = C.run_caseA(N, DT).ravel()
    relv = float(np.linalg.norm(u - uA) / np.linalg.norm(uA)); assert relv < 1e-9, relv
    return u, relv


def tvd_from_counts(counts, p, m):
    q = np.zeros(len(p))
    for k, c in counts.items():
        q[int(k.replace(" ", ""), 2)] += c
    q /= q.sum()
    return 0.5 * float(np.abs(q - p).sum()), q


if __name__ == "__main__":
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import StatePreparation
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    import qiskit, qiskit_aer
    t0 = time.time(); out = []
    for velocity, forcing, n in CONFIGS:
        N = 2 ** n; M = N * N; m = 2 * n
        u, relv = final_field(velocity, forcing, n)
        a = u / np.linalg.norm(u); p = np.abs(a) ** 2
        qc = QuantumCircuit(m, m); qc.append(StatePreparation(a.astype(complex)), range(m)); qc.measure(range(m), range(m))
        tq = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=7)
        cx = int(tq.count_ops().get("cx", 0))
        ideal = []
        for ns in SHOTS:
            tv = []
            for rep in range(REPS):
                sim = AerSimulator(seed_simulator=1000 * rep + 7)
                tv.append(tvd_from_counts(sim.run(tq, shots=ns).result().get_counts(), p, m)[0])
            ideal.append(dict(shots=ns, tvd_mean=float(np.mean(tv)), tvd_std=float(np.std(tv)), bound=0.5 * np.sqrt((M - 1) / ns)))
        noisy = []
        for p2 in P2LIST:
            nm = NoiseModel()
            nm.add_all_qubit_quantum_error(depolarizing_error(1e-3, 1), ["x", "sx", "rz"])
            nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
            nm.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))
            tv = []
            for rep in range(5):
                sim = AerSimulator(noise_model=nm, seed_simulator=1000 * rep + 11)
                tv.append(tvd_from_counts(sim.run(tq, shots=20000).result().get_counts(), p, m)[0])
            noisy.append(dict(p1=1e-3, p2=p2, readout=0.02, shots=20000, tvd_mean=float(np.mean(tv)), tvd_std=float(np.std(tv))))
        unif = 0.5 * float(np.abs(np.full(M, 1 / M) - p).sum())
        row = dict(velocity=velocity, forcing=forcing, grid=f"{N}x{N}", n=n, qubits=m, dt=DT, T=T, rel_vs_run_caseA=relv,
                   sampling_circuit_cx=cx, tvd_uniform_baseline=unif, ideal=ideal, noisy=noisy)
        out.append(row)
        print(velocity, forcing, row["grid"], "cx", cx, "uniform", round(unif, 3),
              [(x["shots"], round(x["tvd_mean"], 4), round(x["bound"], 4)) for x in ideal],
              [(x["p2"], round(x["tvd_mean"], 4)) for x in noisy], round(time.time() - t0, 1), "s", flush=True)
    meta = QB.meta(); meta.update(qiskit_aer=qiskit_aer.__version__)
    for f in ("shot_sampling_2d.py", "caseA_qtraj_2d.py", "caseA_step_2d.py", "caseA_mux_2d.py", "model_2d.py"):
        meta["sha256_" + f] = hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    os.makedirs(os.path.join(HERE, "results_local_caseA"), exist_ok=True)
    fn = os.path.join(HERE, "results_local_caseA", "shot_sampling_2d_local.json")
    json.dump(dict(meta=meta, reps=REPS, rows=out, status="PASS", seconds=round(time.time() - t0, 1),
                   scope="final-state sampling only; noise on the sampling circuit; not multistep noisy D-A-D; magnitudes only"),
              open(fn, "w"), indent=1)
    print("PASS ->", fn, round(time.time() - t0, 1), "s")
