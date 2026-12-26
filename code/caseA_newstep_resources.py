"""New Case A step (multiplexed advection + bit-factorized diffusion, ONE reused ancilla) in 1D and 2D:
(1) validation of the jointly compiled dynamic circuit and (2) matched CX / depth resources with components.
3 Dec 2026.
Evidence category 2 (Qiskit compilation + exact statevector simulation). No hardware, no noise.

Step (layout of figures C1 / C3), data in the Fourier basis (uh = unitary FFT of the position field):
    D(dt/2)  ->  QFT (Fourier -> position)  ->  A(dt)  ->  QFT^-1  ->  D(dt/2)
  D: bit-factorized diffusion (Pfeffer et al.), each factor = multi-controlled R_Y on the ancilla, then the
     ancilla is MEASURED and RESET (mid-circuit) and reused; accepted branch = every outcome 0.
     1D ops: ibm_fake_device.diffusion_ops_1d; 2D: circuit_tools_2d.diffusion_ops (x then y).
  A: 1D caseA_1d_story.mux_advection_1d (same builder as the audited 1D study, legacy K_phys);
     2D caseA_mux_2d.multiplexed_caseA_circuit (same as the forced 2D trajectories, variant A_mux).
Matched baseline ("orig"): the same step with the original advection (1D legacy Gray circuit leg.adv_gate,
  incl. Bin->Gray / Gray->Bin; 2D caseA_step_2d variant A_orig incl. Gray encode/decode). Same diffusion.

Compilation contract (all counts): transpile(basis cx rz sx x + measure/reset, optimization_level 1,
  seed_transpiler 7, qubits_initially_zero=False, no coupling map). "joint" = whole step compiled at once;
  "modular" = each component compiled alone. Components: advection (incl. shifts / Gray conversions),
  diffusion (both half-steps incl. index reversal, measure, reset), QFT (forward + inverse, all axes),
  state preparation (Qiskit StatePreparation of one seeded random dense complex state; one explicit variant).
  joint - sum(modular) is reported as the joint-optimization difference, never forced to zero.
  Depth: total circuit depth and CX depth (layers containing a CX). Depth is not additive.

Validation (asserted; counts are recorded only for passing circuits):
  V1 the JOINTLY COMPILED dynamic circuit is simulated instruction by instruction: unitary runs evolve the
     state, each mid-circuit measurement projects the ancilla onto 0, each reset checks the ancilla is 0.
     Accepted output vs the matrix map lam * F A_trot F^H (lam * v) (1D) or caseA_step_2d.reference_step (2D),
     on 3 random complex inputs + the physical initial state; max abs error < 1e-9.
  V2 (1D) on physical inputs the new step equals the LOCKED legacy solver's step (ValidStrangSolver.step,
     modewise UCRY diffusion, two deferred ancillas), output and success probability, < 1e-9. This is the
     same-map link to the retained original 1D validation.
  V3 the compiled-with-preparation circuit (prep + step) reproduces lam-map(v_prep) from |0...0>.
Vectors (inputs, outputs, references) are saved to .npz next to the JSON.
Usage: python caseA_newstep_resources.py [--n1 2 3 4 5 6 7 8] [--n2 2 3 4 5 6]
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import circuit_tools_2d as QB
import ibm_fake_device as IB
import caseA_step_2d as S2
import caseA_mux_2d as AM
import caseA_1d_story as S1

DT = 0.02
TOL = 1e-9
BASIS = ["cx", "rz", "sx", "x"]
sha = lambda b: hashlib.sha256(b).hexdigest()
fft_o = lambda u: np.fft.fft(u, norm="ortho")
ifft_o = lambda v: np.fft.ifft(v, norm="ortho")


def tr(qc):
    from qiskit import transpile
    t = transpile(qc, basis_gates=BASIS + ["measure", "reset"], optimization_level=1, seed_transpiler=7,
                  qubits_initially_zero=False)
    assert t.layout is None or t.layout.final_layout is None, "unexpected qubit permutation"
    return t


def metrics(t):
    ops = t.count_ops()
    return dict(cx=int(ops.get("cx", 0)), depth=int(t.depth()),
                cx_depth=int(t.depth(lambda i: i.operation.name == "cx")),
                oneq=int(sum(v for k, v in ops.items() if k in ("rz", "sx", "x"))),
                measure=int(ops.get("measure", 0)), reset=int(ops.get("reset", 0)), width=t.num_qubits)


def run_dynamic(t, psi, anc):
    """Exact accepted branch of a compiled dynamic circuit (measure -> project ancilla on 0; reset -> check 0)."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    nq = t.num_qubits; idx = np.arange(2 ** nq); buf = QuantumCircuit(nq); res = 0.0
    psi = np.asarray(psi, complex) * np.exp(1j * t.global_phase)
    def flush(psi, buf):
        return (Statevector(psi).evolve(buf).data if len(buf.data) else psi), QuantumCircuit(nq)
    for ins in t.data:
        name = ins.operation.name; qs = [t.find_bit(q).index for q in ins.qubits]
        if name == "barrier":
            continue
        if name == "measure":
            assert qs == [anc], ("measurement on a data qubit", qs)
            psi, buf = flush(psi, buf); psi = np.where(((idx >> anc) & 1) == 0, psi, 0)
        elif name == "reset":
            psi, buf = flush(psi, buf); res = max(res, float(np.max(np.abs(psi[((idx >> anc) & 1) == 1]), initial=0.0)))
        else:
            buf.append(ins.operation, qs)
    psi, _ = flush(psi, buf)
    return psi, res


def append_ops(qc, ops, cd):
    S2.append_ops(qc, ops, cd)


# ------------------------------------------------------------------ 1D
def step_1d(n, dt, K, adv, prep=None):
    """Dynamic circuit on n data qubits + ancilla n. adv: advection circuit on n qubits."""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import QFTGate, StatePreparation
    d1, cb = IB.diffusion_ops_1d(n, dt, 0); d2, cb = IB.diffusion_ops_1d(n, dt, cb)
    qc = QuantumCircuit(QuantumRegister(n + 1, "q"), ClassicalRegister(cb, "cdiff")); dq = list(range(n))
    if prep is not None:
        qc.append(StatePreparation(prep), dq)
    append_ops(qc, d1, qc.cregs[0]); qc.append(QFTGate(n), dq); qc.compose(adv, qubits=dq, inplace=True)
    qc.append(QFTGate(n).inverse(), dq); append_ops(qc, d2, qc.cregs[0])
    return qc, cb // 2


def components_1d(n, dt, adv, seed):
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import QFTGate, StatePreparation
    d1, cb = IB.diffusion_ops_1d(n, dt, 0); d2, cb = IB.diffusion_ops_1d(n, dt, cb); dq = list(range(n))
    dif = QuantumCircuit(QuantumRegister(n + 1, "q"), ClassicalRegister(cb, "cdiff"))
    append_ops(dif, d1, dif.cregs[0]); append_ops(dif, d2, dif.cregs[0])
    qft = QuantumCircuit(n); qft.append(QFTGate(n), dq); qft.append(QFTGate(n).inverse(), dq)
    prep = QuantumCircuit(n); prep.append(StatePreparation(rand_state(n, seed)), dq)
    return dict(advection=adv, diffusion=dif, qft=qft, preparation=prep)


# ------------------------------------------------------------------ 2D
def step_2d(n, dt, variant, prep=None):
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import StatePreparation
    dA, dB, ncb = S2.diffusion_halves(n, dt)
    qc = QuantumCircuit(QuantumRegister(2 * n + 1, "q"), ClassicalRegister(ncb, "cdiff"))
    if prep is not None:
        qc.append(StatePreparation(prep), list(range(2 * n)))
    append_ops(qc, dA, qc.cregs[0])
    qc.compose(S2.advection_block(n, dt, variant), qubits=list(range(2 * n + 1)), inplace=True)
    append_ops(qc, dB, qc.cregs[0])
    return qc, ncb // 2


def components_2d(n, dt, variant, seed):
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import QFTGate, StatePreparation
    dA, dB, ncb = S2.diffusion_halves(n, dt); ys, xs = QB.reg(n, "y"), QB.reg(n, "x")
    dif = QuantumCircuit(QuantumRegister(2 * n + 1, "q"), ClassicalRegister(ncb, "cdiff"))
    append_ops(dif, dA, dif.cregs[0]); append_ops(dif, dB, dif.cregs[0])
    qft = QuantumCircuit(2 * n)
    qft.append(QFTGate(n), ys); qft.append(QFTGate(n), xs); qft.append(QFTGate(n).inverse(), ys); qft.append(QFTGate(n).inverse(), xs)
    adv = QuantumCircuit(2 * n + 1)
    if variant == "A_mux":
        adv.compose(AM.multiplexed_caseA_circuit(n, dt), inplace=True)
    else:
        S2.gray_encode(adv, ys); S2.gray_encode(adv, xs)
        adv.compose(QB.to_qiskit(S2.QA.caseA_advection_ops(n, dt), n, 1, classical=False), qubits=range(2 * n + 1), inplace=True)
        S2.gray_decode(adv, ys); S2.gray_decode(adv, xs)
    prep = QuantumCircuit(2 * n); prep.append(StatePreparation(rand_state(2 * n, seed)), list(range(2 * n)))
    return dict(advection=adv, diffusion=dif, qft=qft, preparation=prep)


def rand_state(m, seed):
    r = np.random.default_rng(seed); v = r.normal(size=2 ** m) + 1j * r.normal(size=2 ** m)
    return v / np.linalg.norm(v)


def embed(v, nq):
    psi = np.zeros(2 ** nq, complex); psi[: len(v)] = v; return psi


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--n1-orig", type=int, default=6, help="largest n for the original 1D advection baseline")
    ap.add_argument("--n2", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--n2-orig", type=int, default=3, help="largest n/axis for the original 2D advection baseline")
    ap.add_argument("--dt1", type=float, nargs="+", default=[0.001, 0.02])
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out", default=os.path.join(HERE, "results_newstep_20261203"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(a.seed); vec = {}; rows1, rows2, val1 = [], [], []
    L, prov = S1.load_legacy()

    # ---------------- 1D
    for n in a.n1:
        cfg = S1.legacy_cfg(L, n); N = cfg.N; assert abs(cfg.L - 1.0) < 1e-15 and abs(cfg.nu - C.NU) < 1e-15
        IB.C2.NU = cfg.nu
        kk = 2 * np.pi * np.fft.fftfreq(N, d=cfg.h)
        for dt in a.dt1:
            leg = L["ValidStrangSolver"](cfg, dt=dt, do_swaps=False, adv_mode="gray_trotter")
            K = leg.K_phys; Atr = S1.trotter_matrix(K, n, dt); lam = np.exp(-cfg.nu * kk ** 2 * dt / 2)
            ref = lambda v: lam * fft_o(Atr @ ifft_o(lam * v))
            variants = [("new", S1.mux_advection_1d(K, n, dt))]
            if n <= a.n1_orig:
                qa = QuantumCircuit(n); qa.append(leg.adv_gate, range(n)); variants.append(("orig", qa))
            for var, adv in variants:
                ts = time.time(); qc, nf = step_1d(n, dt, K, adv); t = tr(qc)
                u0 = cfg.u0 / np.linalg.norm(cfg.u0)
                ins = [rand_state(n, a.seed + 10 * n + k) for k in range(3)] + [fft_o(u0)]
                err = res = 0.0; outs, refs = [], []
                for v in ins:
                    psi, r = run_dynamic(t, embed(v, n + 1), n); out = psi[:N]
                    err = max(err, float(np.max(np.abs(out - ref(v))))); res = max(res, r)
                    outs.append(out); refs.append(ref(v))
                assert err < TOL and res < TOL, (n, dt, var, err, res)
                row = dict(dim=1, n=n, N=N, grid=str(N), dt=dt, variant=var, factors_per_half=nf, joint=metrics(t),
                           check_max_abs_error=err, ancilla_residue_at_reset=res, seconds=round(time.time() - ts, 2))
                if var == "new":
                    # V2: legacy locked solver on physical inputs (position basis, legacy success-branch convention)
                    d = dP = 0.0; v1 = cfg.u0 + dt / 2 * cfg.f
                    for u in (cfg.u0, v1, ifft_o(ins[0])):
                        oL, pL = leg.step(u, return_prob=True); nu_ = np.linalg.norm(u)
                        psi, _ = run_dynamic(t, embed(fft_o(u / nu_), n + 1), n)
                        oM = ifft_o(psi[:N]) * nu_; pM = float(np.sum(np.abs(psi[:N]) ** 2))
                        d = max(d, float(np.max(np.abs(oL - oM)))); dP = max(dP, abs(pL - pM))
                    assert d < TOL and dP < TOL, (n, dt, d, dP)
                    row.update(legacy_step_max_abs_diff=d, legacy_p_succ_diff=dP,
                               p_succ_physical=float(np.sum(np.abs(ref(fft_o(u0))) ** 2)))
                    vec[f"d1_n{n}_dt{dt}_in"] = np.array(ins); vec[f"d1_n{n}_dt{dt}_out"] = np.array(outs)
                    vec[f"d1_n{n}_dt{dt}_ref"] = np.array(refs)
                    val1.append({k: row[k] for k in ("n", "N", "dt", "check_max_abs_error", "ancilla_residue_at_reset",
                                                     "legacy_step_max_abs_diff", "legacy_p_succ_diff", "p_succ_physical")})
                if dt == DT:
                    comps = components_1d(n, dt, adv, a.seed + n)
                    row["modular"] = {k: metrics(tr(c)) for k, c in comps.items()}
                    vp = rand_state(n, a.seed + n); qp, _ = step_1d(n, dt, K, adv, prep=vp); tp = tr(qp)
                    psi, _ = run_dynamic(tp, embed(np.eye(1, N, 0).ravel(), n + 1), n)
                    ep = float(np.max(np.abs(psi[:N] - ref(vp)))); assert ep < TOL, (n, var, ep)
                    row["joint_with_prep"] = metrics(tp); row["prep_check_max_abs_error"] = ep
                    row["joint_minus_modular_cx"] = row["joint"]["cx"] - sum(row["modular"][k]["cx"] for k in ("advection", "diffusion", "qft"))
                rows1.append(row); print(json.dumps({k: row[k] for k in ("n", "dt", "variant", "joint", "check_max_abs_error")}), flush=True)

    # ---------------- 2D (TG velocity of the forced trajectories)
    S2.set_velocity("tg")
    for n in a.n2:
        N = 2 ** n
        for var in (["A_mux"] + (["A_orig"] if n <= a.n2_orig else [])):
            ts = time.time(); qc, nf = step_2d(n, DT, var); t = tr(qc)
            u0, _, _, _ = C.grid_fields(N); uh = C.to_hat(u0.ravel(), N); uh /= np.linalg.norm(uh)
            ins = [rand_state(2 * n, a.seed + 100 * n + k) for k in range(2 if n >= 6 else 3)] + [uh]
            err = res = 0.0; outs, refs = [], []
            for v in ins:
                psi, r = run_dynamic(t, embed(v, 2 * n + 1), 2 * n); out = psi[: 4 ** n]; rv = S2.reference_step(n, DT, v)
                err = max(err, float(np.max(np.abs(out - rv)))); res = max(res, r); outs.append(out); refs.append(rv)
            assert err < TOL and res < TOL, (n, var, err, res)
            row = dict(dim=2, n=n, N=N, grid=f"{N}x{N}", dt=DT, variant="new" if var == "A_mux" else "orig",
                       factors_per_half=nf, joint=metrics(t), check_max_abs_error=err, ancilla_residue_at_reset=res,
                       p_succ_physical=float(np.sum(np.abs(refs[-1]) ** 2)))
            if var == "A_mux":
                vec[f"d2_n{n}_in"] = np.array(ins); vec[f"d2_n{n}_out"] = np.array(outs); vec[f"d2_n{n}_ref"] = np.array(refs)
            comps = components_2d(n, DT, var, a.seed + 1000 + n)
            row["modular"] = {k: metrics(tr(c)) for k, c in comps.items()}
            if var == "A_mux":
                vp = rand_state(2 * n, a.seed + 1000 + n); qp, _ = step_2d(n, DT, var, prep=vp); tp = tr(qp)
                psi, _ = run_dynamic(tp, embed(np.eye(1, 4 ** n, 0).ravel(), 2 * n + 1), 2 * n)
                ep = float(np.max(np.abs(psi[: 4 ** n] - S2.reference_step(n, DT, vp)))); assert ep < TOL, (n, ep)
                row["joint_with_prep"] = metrics(tp); row["prep_check_max_abs_error"] = ep
            row["joint_minus_modular_cx"] = row["joint"]["cx"] - sum(row["modular"][k]["cx"] for k in ("advection", "diffusion", "qft"))
            row["seconds"] = round(time.time() - ts, 2)
            rows2.append(row); print(json.dumps({k: row[k] for k in ("n", "variant", "joint", "check_max_abs_error", "seconds")}), flush=True)

    files = {f: sha(open(os.path.join(HERE, f), "rb").read()) for f in
             ("caseA_newstep_resources.py", "caseA_1d_story.py", "caseA_step_2d.py", "caseA_mux_2d.py", "ibm_fake_device.py",
              "circuit_tools_2d.py", "model_2d.py")}
    np.savez_compressed(os.path.join(a.out, "newstep_vectors.npz"), **vec)
    rep = dict(meta=dict(date="2026-12-03", qiskit=qiskit.__version__, numpy=np.__version__,
                         contract=dict(basis=BASIS + ["measure", "reset"], optimization_level=1, seed_transpiler=7,
                                       qubits_initially_zero=False, coupling_map=None),
                         dt_resources=DT, dt1_validation=a.dt1, nu=C.NU, velocity_1d="legacy U = 1 + 0.3 sin(2 pi x)",
                         velocity_2d="Taylor-Green (model_2d.grid_fields)", legacy=prov, source_sha256=files,
                         vectors_file="newstep_vectors.npz",
                         vectors_sha256=sha(open(os.path.join(a.out, "newstep_vectors.npz"), "rb").read()),
                         seconds=round(time.time() - t0, 1)),
               validation_1d=val1, rows_1d=rows1, rows_2d=rows2)
    json.dump(rep, open(os.path.join(a.out, "newstep_resources.json"), "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)
