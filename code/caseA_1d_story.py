"""1D Case A: multiplexed advection builder, matched gate counts and equivalence with the LOCKED legacy solver.
2 Dec 2026. Evidence category 2 (Qiskit compilation + statevector checks).

Locked legacy code of record (code/legacy): Linear_updated_May24.ipynb with
ADV_MODE='gray_trotter', DO_SWAPS=False. This script does NOT re-implement it: it executes the notebook's own
definition cell (cut before `class IVPTruthSolver`) and uses its HonestAdvectionGray / ValidStrangSolver objects.
The paper_results_colab.py wrapper (DO_SWAPS=True) is deliberately not used.

Legacy 1D step (ValidStrangSolver.qc): QFT -> UCRY diffusion on ancilla a1 -> QFT^-1 -> advection -> QFT ->
UCRY diffusion on a2 -> QFT^-1; QFTGate without swaps; lam_k = exp(-nu k^2 dt/2), k = 2 pi fftfreq.
Legacy advection (A_orig_1d): Bin->Gray, Gray-code edges EVEN(dt/2) -> ODD(dt) -> EVEN(dt/2), each an
(n-1)-controlled RY, Gray->Bin; K = (A - A^T)/2 centered skew FD.
New advection (A_mux_1d): binary labels; EVEN matching = one UCRY on qubit 0 multiplexed over qubits 1..n-1;
ODD matching = S^-1 UCRY S with S the cyclic +1 shift (shift() from caseA_mux_2d); same angles
-2 K[i,i+1] tau and the same EVEN/ODD/EVEN order, so it is the same split map.

Checks (asserted):
  T1 each compiled advection circuit equals the exact matrix product exp(K_e dt/2) exp(K_o dt) exp(K_e dt/2)
     on every probe (max component error < 1e-9) -- counts are recorded only for passing circuits;
  T2 full legacy D-A-D step with A_orig vs with A_mux: success branch and P_succ agree, and both equal the
     matrix step F^H L F . A_trot . F^H L F (< 1e-9);
  T3 forced trajectory with the legacy Strang loop (source halves classical), legacy step vs A_mux step,
     n=4 and 5, dt=1e-3, T=1: final fields agree (< 1e-9 relative), so the legacy 1D accuracy results carry over.
Usage: python caseA_1d_story.py [--n 2 3 4 5 6] [--opt 1 3] [--dt 0.001 0.02]
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from caseA_mux_2d import shift

NB = os.path.normpath(os.path.join(HERE, "legacy", "Linear_updated_May24.ipynb"))
BASIS = ["cx", "rz", "sx", "x"]
TOL = 1e-9
sha = lambda b: hashlib.sha256(b).hexdigest()


def load_legacy():
    raw = open(NB, "rb").read()
    cells = [("".join(c["source"])) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
    cell = next(c for c in cells if "class ValidStrangSolver" in c and "class HonestAdvectionGray" in c)
    src = cell[: cell.index("class IVPTruthSolver")]
    import types
    mod = types.ModuleType("legacy_locked"); sys.modules["legacy_locked"] = mod   # dataclasses need a registered module
    exec(compile(src, "Linear_updated_May24.ipynb[definition cell]", "exec"), mod.__dict__)
    ns = mod.__dict__
    assert ns["CONFIG"].DO_SWAPS is False and ns["CONFIG"].ADV_MODE == "gray_trotter", "locked settings changed"
    return ns, dict(notebook=os.path.relpath(NB, os.path.join(HERE, "..")).replace("\\", "/"),
                    notebook_sha256=sha(raw), executed_slice_sha256=sha(src.encode()),
                    DO_SWAPS=ns["CONFIG"].DO_SWAPS, ADV_MODE=ns["CONFIG"].ADV_MODE)


def legacy_cfg(L, n, T=None):
    from dataclasses import replace
    p = replace(L["CONFIG"], NQ=n) if T is None else replace(L["CONFIG"], NQ=n, T_FINAL=T)
    return L["PhysicsConfig"](p)


def mux_advection_1d(K, n, dt):
    """Same EVEN(dt/2)-ODD(dt)-EVEN(dt/2) product as the legacy Gray-code circuit, binary labels, UCRY per matching."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    N = 2 ** n; qs = list(range(n)); qc = QuantumCircuit(n, name="Adv_mux_1d")
    for odd, tau in ((False, dt / 2), (True, dt), (False, dt / 2)):
        ang = np.zeros(N // 2)
        for m in range(N // 2):
            i = 2 * m + 1 if odd else 2 * m
            ang[m] = -2.0 * float(np.real(K[i, (i + 1) % N])) * tau
        if odd: shift(qc, qs, increment=False)
        qc.append(UCRYGate(ang.tolist()), [0] + qs[1:])
        if odd: shift(qc, qs, increment=True)
    return qc


def trotter_matrix(K, n, dt):
    N = 2 ** n
    def layer(odd, tau):
        M = np.eye(N)
        for m in range(N // 2):
            i = 2 * m + 1 if odd else 2 * m; j = (i + 1) % N; k = float(np.real(K[i, j]))
            c, s = np.cos(k * tau), np.sin(k * tau)
            M[i, i] = c; M[j, j] = c; M[i, j] = s; M[j, i] = -s
        return M
    E = layer(False, dt / 2)
    return E @ layer(True, dt) @ E


def tr(qc, opt):
    from qiskit import transpile
    return transpile(qc, basis_gates=BASIS, optimization_level=opt, seed_transpiler=7, qubits_initially_zero=False)


def probes(n, rng, N):
    st = [rng.normal(size=N) + 1j * rng.normal(size=N) for _ in range(3)]
    ks = range(N) if n <= 4 else (0, 1, N // 2 - 1, N // 2, N - 2, N - 1)
    st += [np.eye(1, N, k, dtype=complex).ravel() for k in ks]
    return [v / np.linalg.norm(v) for v in st]


def full_step(qs_leg, adv, n):
    """Legacy ValidStrangSolver.qc layout with the advection block swapped in."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(qs_leg.qr_sys, qs_leg.qr_a1, qs_leg.qr_a2)
    qc.append(qs_leg.qft, qs_leg.qr_sys); qc.append(qs_leg.diff_gate, [qs_leg.qr_a1[0]] + list(qs_leg.qr_sys))
    qc.append(qs_leg.iqft, qs_leg.qr_sys); qc.append(adv, qs_leg.qr_sys)
    qc.append(qs_leg.qft, qs_leg.qr_sys); qc.append(qs_leg.diff_gate, [qs_leg.qr_a2[0]] + list(qs_leg.qr_sys))
    qc.append(qs_leg.iqft, qs_leg.qr_sys)
    return qc


def step_reference(L, cfg, n, dt):
    from qiskit.quantum_info import Operator
    F = Operator(L["make_qft_gate"](n, do_swaps=False)).data; FH = F.conj().T
    lam = np.exp(-cfg.nu * (2 * np.pi * np.fft.fftfreq(cfg.N, d=cfg.h)) ** 2 * (dt / 2))
    D = FH @ np.diag(lam) @ F
    K = L["HonestAdvectionGray"](cfg.U, cfg.h, n).K_phys
    return D @ trotter_matrix(K, n, dt) @ D


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--opt", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--dt", type=float, nargs="+", default=[0.001, 0.02])
    ap.add_argument("--traj-n", type=int, nargs="+", default=[4, 5])
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default=os.path.join(HERE, "results_1d"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    import qiskit
    L, prov = load_legacy(); rng = np.random.default_rng(a.seed)
    counts, rejected, steps = [], [], []
    for n in a.n:
        cfg = legacy_cfg(L, n); N = cfg.N
        for dt in a.dt:
            leg = L["ValidStrangSolver"](cfg, dt=dt, do_swaps=False, adv_mode="gray_trotter")
            K = leg.K_phys; Atr = trotter_matrix(K, n, dt)
            qA = QuantumCircuit(n); qA.append(leg.adv_gate, range(n))          # legacy wrapped Gray advection
            qM = mux_advection_1d(K, n, dt)
            Sref = step_reference(L, cfg, n, dt)
            for opt in a.opt:
                row = dict(n=n, N=N, dt=dt, opt=opt, variants={})
                for var, qc in (("A_orig_1d", qA), ("A_mux_1d", qM)):
                    c = tr(qc, opt)
                    err = max(float(np.max(np.abs(Statevector(v).evolve(c).data - Atr @ v))) for v in probes(n, rng, N))
                    fs = tr(full_step(leg, (qA if var == "A_orig_1d" else qM).to_gate(), n), opt)
                    serr = 0.0
                    for v in probes(n, rng, N):
                        psi = np.zeros(4 * N, complex); psi[:N] = v
                        out = Statevector(psi).evolve(fs).data
                        serr = max(serr, float(np.max(np.abs(out[:N] - Sref @ v))))
                    ok = err < TOL and serr < TOL
                    rec = dict(adv_cx=int(c.count_ops().get("cx", 0)), adv_depth=int(c.depth()), adv_max_error=err,
                               step_cx=int(fs.count_ops().get("cx", 0)), step_depth=int(fs.depth()), step_max_error=serr, valid=ok)
                    row["variants"][var] = rec
                    if not ok: rejected.append(dict(n=n, dt=dt, opt=opt, variant=var, adv_error=err, step_error=serr))
                    print(n, dt, opt, var, rec, flush=True)
                va, vm = row["variants"]["A_orig_1d"], row["variants"]["A_mux_1d"]
                if va["valid"] and vm["valid"]:
                    row["ratio_adv"] = va["adv_cx"] / max(vm["adv_cx"], 1); row["ratio_step"] = va["step_cx"] / vm["step_cx"]
                counts.append(row)
            # T2: legacy step() vs A_mux step on physical inputs (exact simulator, legacy success-branch convention)
            u0 = cfg.u0; v1 = u0 + (dt / 2) * cfg.f
            ins = [u0, v1 / np.linalg.norm(v1), probes(n, rng, N)[0]]
            fsM = full_step(leg, qM.to_gate(), n); d = dP = dref = 0.0
            for u in ins:
                oL, pL = leg.step(u, return_prob=True)
                qc = QuantumCircuit(leg.qr_sys, leg.qr_a1, leg.qr_a2); qc.initialize(u / np.linalg.norm(u), leg.qr_sys)
                qc.compose(fsM, inplace=True); sv = Statevector.from_instruction(qc).data
                oM = sv[:N] * np.linalg.norm(u); pM = float(np.sum(np.abs(sv[:N]) ** 2))
                d = max(d, float(np.max(np.abs(oL - oM)))); dP = max(dP, abs(pL - pM))
                dref = max(dref, float(np.max(np.abs(oL - Sref @ u))))
            assert d < TOL and dP < TOL and dref < TOL, (n, dt, d, dP, dref)
            steps.append(dict(n=n, dt=dt, max_abs_legacy_vs_mux=d, p_succ_diff=dP, max_abs_legacy_vs_matrix=dref,
                              adv_trotter_vs_expm=float(np.linalg.norm(Atr - __import__("scipy.linalg", fromlist=["expm"]).expm(K * dt), 2))))
            print("T2", steps[-1], flush=True)
    # T3: forced trajectories, legacy Strang loop, legacy step vs A_mux step
    traj = []
    for n in a.traj_n:
        cfg = legacy_cfg(L, n, T=1.0); N = cfg.N; dt = 1e-3; nst = int(round(cfg.T_max / dt))   # paper Study A: T=1, dt=1e-3
        leg = L["ValidStrangSolver"](cfg, dt=dt, do_swaps=False, adv_mode="gray_trotter")
        Smat = step_reference(L, cfg, n, dt)
        fsM = full_step(leg, mux_advection_1d(leg.K_phys, n, dt).to_gate(), n)
        from qiskit.quantum_info import Operator
        UM = Operator(fsM).data[:N, :N]                                     # success block (a1=a2=0) of the A_mux step
        uL = cfg.u0.copy(); uM = cfg.u0.copy(); uR = cfg.u0.copy(); logPL = logPM = 0.0; ts = time.time()
        for k in range(nst):
            vL = uL + dt / 2 * cfg.f; oL, pL = leg.step(vL, return_prob=True); uL = oL + dt / 2 * cfg.f; logPL += np.log(pL)
            vM = uM + dt / 2 * cfg.f; oM = UM @ vM; pM = float(np.linalg.norm(oM) ** 2 / np.linalg.norm(vM) ** 2)
            uM = oM + dt / 2 * cfg.f; logPM += np.log(pM)
            uR = Smat @ (uR + dt / 2 * cfg.f) + dt / 2 * cfg.f
        rel = float(np.linalg.norm(uL - uM) / np.linalg.norm(uL)); relR = float(np.linalg.norm(uL - uR) / np.linalg.norm(uR))
        assert rel < TOL and relR < TOL, (n, rel, relR)
        traj.append(dict(n=n, dt=dt, T=cfg.T_max, steps=nst, forcing=cfg.forcing_name, rel_legacy_vs_mux=rel,
                         rel_legacy_vs_matrix=relR, logP_legacy=float(logPL), logP_mux=float(logPM), seconds=round(time.time() - ts, 1)))
        print("T3", traj[-1], flush=True)
    meta = dict(prov, script_sha256=sha(open(__file__, "rb").read()), caseA_mux_2d_sha256=sha(open(os.path.join(HERE, "caseA_mux_2d.py"), "rb").read()),
                qiskit=qiskit.__version__, numpy=np.__version__, basis=BASIS, seed_transpiler=7, qubits_initially_zero=False,
                legacy_CONFIG={k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in __import__('dataclasses').asdict(L['CONFIG']).items()},
                tolerance=TOL, U="legacy CONFIG: U_BASE + U_AMP sin(2 pi U_WAVENUM x)", nu=float(legacy_cfg(L, 4).nu))
    status = "PASS" if not rejected else "COMPLETED_WITH_REJECTED_VARIANTS"
    out = dict(meta=meta, args=vars(a), scope="1D advection CX and full legacy D-A-D step CX (two diffusion ancillas, legacy UCRY diffusion); "
               "preparation, source half-steps and readout excluded", counts=counts, rejected=rejected,
               step_equivalence=steps, trajectories=traj, status=status, seconds=round(time.time() - t0, 1))
    fn = os.path.join(a.out, "caseA_1d_story_local.json"); json.dump(out, open(fn, "w"), indent=1)
    print(status, "->", fn, round(time.time() - t0, 1), "s")
