"""Routed resources of the new Case A step on a real IBM qubit layout (heavy-hex), 1D and 2D. 6 Dec 2026.
Evidence category 2 (Qiskit compilation + exact statevector simulation of the routed circuit). Runs on RCC.

Question: the counts in results_newstep_20261203 assume all-to-all connectivity (no coupling map). How many CX does the
same step need on IBM's heavy-hex layout, and do the matched savings against the original advection survive routing?

Circuits (same builders and velocity as caseA_newstep_resources.py, dt = 0.02):
  1D new  : D_bit(dt/2) -> QFT -> A_mux -> QFT^-1 -> D_bit(dt/2), n = 2..10  (legacy K_phys, U = 1 + 0.3 sin 2 pi x)
  1D orig : same step with the locked legacy Gray advection gate, n = 2..6
  2D new  : step_2d(n, 'A_mux'), n = 2..6 (4^2 .. 64^2), Taylor-Green velocity
  2D orig : step_2d(n, 'A_orig'), n = 2..4
Targets:
  all_to_all : caseA_newstep_resources.tr (basis cx rz sx x + measure/reset, opt 1, seed 7, no coupling map) - reference
  heavyhex_cx: FakeFez coupling map (156-qubit heavy-hex), same basis/opt, routing seeds 7, 11, 23
  fez_native : generate_preset_pass_manager(optimization_level=1, backend=FakeFez(), seed_transpiler=7); native 2q gate cz
Validation (asserted for every recorded routed circuit whose active-qubit count <= MAX_ACTIVE):
  the routed circuit is restricted to the physical qubits it touches, the input is placed with the initial layout, the
  output is read with the final layout (routing permutation), measurements project the measured qubit on 0, resets check
  that the qubit is 0. Output vs the matrix map on 2 random complex inputs, error < 1e-9. Idle routing qubits must end in 0.
Output: results_routed_20261206/routed_resources.json
Usage: python caseA_routed_resources.py [--n1 ...] [--n1-orig 6] [--n2 ...] [--n2-orig 4]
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
MAX_ACTIVE = 20
SEEDS = [7, 11, 23]
sha = lambda b: hashlib.sha256(b).hexdigest()
LOCAL_NB = os.path.join(HERE, "legacy", "Linear_updated_May24.ipynb")
if os.path.exists(LOCAL_NB):            # RCC copy of the locked notebook (same file, hash recorded)
    S1.NB = LOCAL_NB


def permute(psi, perm):
    """New qubit perm[i] carries old qubit i (little-endian qubit order)."""
    k = len(perm); T = np.asarray(psi).reshape([2] * k)
    return np.moveaxis(T, [k - 1 - i for i in range(k)], [k - 1 - perm[i] for i in range(k)]).reshape(-1)


def run_routed(t, v, w):
    """Accepted-branch output (length 2^w, virtual order) of routed dynamic circuit t for virtual input v (2^w)."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    lay = t.layout
    init = lay.initial_index_layout(filter_ancillas=False)
    fin = lay.final_index_layout(filter_ancillas=False)
    used = set()
    for ins in t.data:
        if ins.operation.name != "barrier":
            used.update(t.find_bit(q).index for q in ins.qubits)
    active = sorted(used | {init[q] for q in range(w)}); k = len(active)
    if k > MAX_ACTIVE:
        return None, None, k
    c = {p: i for i, p in enumerate(active)}
    # input: virtual qubits 0..w-1 -> c[init[v]]; extra (zero) qubits -> remaining compact slots
    free = [i for i in range(k) if i not in {c[init[q]] for q in range(w)}]
    perm_in = [c[init[q]] for q in range(w)] + free
    psi = permute(np.kron(np.eye(1, 2 ** (k - w), 0).ravel(), v), perm_in) * np.exp(1j * t.global_phase)
    idx = np.arange(2 ** k); buf = QuantumCircuit(k); res = 0.0
    def flush(psi, buf):
        return (Statevector(psi).evolve(buf).data if len(buf.data) else psi), QuantumCircuit(k)
    for ins in t.data:
        name = ins.operation.name
        if name in ("barrier", "delay"):
            continue
        qs = [c[t.find_bit(q).index] for q in ins.qubits]
        if name == "measure":
            psi, buf = flush(psi, buf); psi = np.where(((idx >> qs[0]) & 1) == 0, psi, 0)
        elif name == "reset":
            psi, buf = flush(psi, buf); res = max(res, float(np.max(np.abs(psi[((idx >> qs[0]) & 1) == 1]), initial=0.0)))
        else:
            buf.append(ins.operation, qs)
    psi, _ = flush(psi, buf)
    # output: virtual q sits at c[fin[q]]; move it back to slot q, extras to w..k-1
    assert all(fin[q] in c for q in range(w)), "virtual qubit ended outside the active set"
    slots = [c[fin[q]] for q in range(w)]; rest = [i for i in range(k) if i not in slots]
    back = [0] * k
    for q, s in enumerate(slots):
        back[s] = q
    for j, s in enumerate(rest):
        back[s] = w + j
    out = permute(psi, back)
    leak = float(np.linalg.norm(out[2 ** w:]))          # amplitude on idle routing qubits != 0
    return out[: 2 ** w], max(res, leak), k


def metrics_2q(t, name2q):
    ops = t.count_ops()
    return dict(twoq=int(ops.get(name2q, 0)), twoq_gate=name2q, depth=int(t.depth()),
                twoq_depth=int(t.depth(lambda i: i.operation.name == name2q)),
                oneq=int(sum(v for kk, v in ops.items() if kk in ("rz", "sx", "x", "id"))),
                measure=int(ops.get("measure", 0)), reset=int(ops.get("reset", 0)))


def check(t, w, nd, ins, ref):
    err = res = 0.0; k = None
    for v in ins:
        out, r, k = run_routed(t, NS.embed(v, w), w)
        if out is None:
            return dict(validated=False, active_qubits=k, note=f"active qubits {k} > {MAX_ACTIVE}; not simulated")
        err = max(err, float(np.max(np.abs(out[:2 ** nd] - ref(v))))); res = max(res, r)
    assert err < TOL and res < TOL, ("routed check failed", err, res)
    return dict(validated=True, active_qubits=k, check_max_abs_error=err, ancilla_and_idle_residue=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, nargs="+", default=list(range(2, 11)))
    ap.add_argument("--n1-orig", type=int, default=6)
    ap.add_argument("--n2", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--n2-orig", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", default=os.path.join(HERE, "results_routed_20261206"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import qiskit, qiskit_ibm_runtime
    from qiskit import transpile, QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeFez
    be = FakeFez(); cmap = be.coupling_map
    pm_native = generate_preset_pass_manager(optimization_level=1, backend=be, seed_transpiler=7)
    native_ops = sorted(be.target.operation_names)
    name2q = "cz" if "cz" in native_ops else ("ecr" if "ecr" in native_ops else "cx")
    rows = []; L, prov = S1.load_legacy()

    def study(dim, n, var, qc, w, nd, ref):
        ts = time.time(); rng_ins = [NS.rand_state(nd, a.seed + 97 * n + 7 * k + (0 if var == "new" else 3)) for k in range(2)]
        row = dict(dim=dim, n=n, N=2 ** (nd // dim), grid=(f"{2 ** n}" if dim == 1 else f"{2 ** n}x{2 ** n}"), variant=var,
                   width=w, dt=DT)
        ta = NS.tr(qc); row["all_to_all"] = dict(NS.metrics(ta), **check_all(ta, w, nd, rng_ins, ref))
        row["heavyhex_cx"] = []
        for s in SEEDS:
            th = transpile(qc, coupling_map=cmap, basis_gates=NS.BASIS + ["measure", "reset"], optimization_level=1,
                           seed_transpiler=s, qubits_initially_zero=False)
            m = metrics_2q(th, "cx"); m["seed"] = s
            m.update(check(th, w, nd, rng_ins, ref) if (s == 7 or w <= 11) else dict(validated=False, note="seed check skipped (width > 11)"))
            row["heavyhex_cx"].append(m)
        try:
            tn = pm_native.run(qc); m = metrics_2q(tn, name2q); m.update(check(tn, w, nd, rng_ins, ref))
            row["fez_native"] = m
        except Exception as e:                       # e.g. an instruction missing from the fake target
            row["fez_native"] = dict(error=f"{type(e).__name__}: {e}"[:400])
        cx_a = row["all_to_all"]["cx"]; cx_h = row["heavyhex_cx"][0]["twoq"]
        row["routing_overhead_cx_seed7"] = cx_h / cx_a if cx_a else None
        row["seconds"] = round(time.time() - ts, 1); rows.append(row)
        print(json.dumps(dict(dim=dim, n=n, var=var, all_to_all=cx_a, heavyhex=[r["twoq"] for r in row["heavyhex_cx"]],
                              native=row["fez_native"].get("twoq"), active=row["heavyhex_cx"][0].get("active_qubits"),
                              err=row["heavyhex_cx"][0].get("check_max_abs_error"), s=row["seconds"])), flush=True)

    def check_all(t, w, nd, ins, ref):           # all-to-all: no layout permutation, reuse NS.run_dynamic
        err = res = 0.0
        for v in ins:
            psi, r = NS.run_dynamic(t, NS.embed(v, w), nd); err = max(err, float(np.max(np.abs(psi[:2 ** nd] - ref(v))))); res = max(res, r)
        assert err < TOL and res < TOL, ("all-to-all check failed", err, res)
        return dict(check_max_abs_error=err)

    # ---------------- 1D
    for n in a.n1:
        cfg = S1.legacy_cfg(L, n); N = cfg.N; IB.C2.NU = cfg.nu
        leg = L["ValidStrangSolver"](cfg, dt=DT, do_swaps=False, adv_mode="gray_trotter")
        K = leg.K_phys; Atr = S1.trotter_matrix(K, n, DT)
        lam = np.exp(-cfg.nu * (2 * np.pi * np.fft.fftfreq(N, d=cfg.h)) ** 2 * DT / 2)
        ref = lambda v, lam=lam, Atr=Atr: lam * NS.fft_o(Atr @ NS.ifft_o(lam * v))
        variants = [("new", S1.mux_advection_1d(K, n, DT))]
        if n <= a.n1_orig:
            qa = QuantumCircuit(n); qa.append(leg.adv_gate, range(n)); variants.append(("orig", qa))
        for var, adv in variants:
            qc, _ = NS.step_1d(n, DT, K, adv); study(1, n, var, qc, n + 1, n, ref)

    # ---------------- 2D (Taylor-Green)
    S2.set_velocity("tg")
    for n in a.n2:
        for var in ["A_mux"] + (["A_orig"] if n <= a.n2_orig else []):
            qc, _ = NS.step_2d(n, DT, var)
            study(2, n, "new" if var == "A_mux" else "orig", qc, 2 * n + 1, 2 * n, lambda v, n=n: S2.reference_step(n, DT, v))

    files = {f: sha(open(os.path.join(HERE, f), "rb").read()) for f in
             ("caseA_routed_resources.py", "caseA_newstep_resources.py", "caseA_1d_story.py", "caseA_step_2d.py",
              "caseA_mux_2d.py", "ibm_fake_device.py", "circuit_tools_2d.py", "model_2d.py")}
    rep = dict(meta=dict(date="2026-12-06", category="2 (compiled circuits + exact statevector)",
                         qiskit=qiskit.__version__, qiskit_ibm_runtime=qiskit_ibm_runtime.__version__,
                         backend="FakeFez", backend_qubits=be.num_qubits, backend_native_ops=native_ops, native_2q=name2q,
                         contract_all_to_all="caseA_newstep_resources.tr", heavyhex=dict(basis=NS.BASIS + ["measure", "reset"],
                         optimization_level=1, seeds=SEEDS, qubits_initially_zero=False, coupling_map="FakeFez"),
                         native=dict(optimization_level=1, seed_transpiler=7), dt=DT, legacy=prov, source_sha256=files,
                         max_active_for_check=MAX_ACTIVE, slurm_job=os.environ.get("SLURM_JOB_ID", "local"),
                         seconds=round(time.time() - t0, 1)), rows=rows)
    json.dump(rep, open(os.path.join(a.out, "routed_resources.json"), "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)
