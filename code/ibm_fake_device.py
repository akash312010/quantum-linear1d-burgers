"""Tools for noise-model runs on calibration snapshots (no quantum hardware, no account) and the 1D diffusion circuit.

diffusion_ops_1d: one bit-factorized diffusion half-step on qubits 0..n-1 with the ancilla n.
build_circuit: operation list -> circuit with mid-circuit measurement and reset.
resources: routed gate counts, depth and ESP = prod (1 - error) over the compiled instructions.
run_counts: Aer run; acceptance (all diffusion outcomes 0) and TVD of the accepted histogram from the exact one.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C2

DT = 0.02


# ---------------- 1D step: exact bit-factorised diffusion on qubits 0..n-1, ancilla n ----------------
def diffusion_ops_1d(n, dt, clbit0):
    q = list(range(n)); anc = n
    bp = C2.NU * dt / 2 * (2 * np.pi) ** 2
    top, low = q[n - 1], q[: n - 1]
    facs = [((low[r],), 4 ** r) for r in range(n - 1)]
    facs += [((low[r], low[s]), 2 ** (r + s + 1)) for r in range(n - 1) for s in range(r + 1, n - 1)]
    facs += [((low[r], top), 2 ** (r + 1)) for r in range(n - 1)]
    facs += [((top,), 1)]
    ops = [("cx", top, b, "diff") for b in low]; cb = clbit0
    for ctrls, c in facs:
        lam = np.exp(-bp * c)
        if lam >= 1.0:
            continue
        ops += [("mcry", ctrls, tuple([1] * len(ctrls)), anc, 2 * np.arccos(lam), "diff"),
                ("postselect", anc, cb, "diff"), ("reset", anc, "diff")]
        cb += 1
    ops += [("cx", top, b, "diff") for b in reversed(low)]
    return ops, cb


def build_circuit(nd, ops, ncb, v, with_prep=True):
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import RYGate, StatePreparation
    q = QuantumRegister(nd + 1, "q"); cd = ClassicalRegister(ncb, "cdiff"); cm = ClassicalRegister(nd, "cdata")
    qc = QuantumCircuit(q, cd, cm)
    if with_prep:
        qc.append(StatePreparation(v), list(range(nd)))
    for op in ops:
        k = op[0]
        if k == "cx": qc.cx(op[1], op[2])
        elif k == "h": qc.h(op[1])
        elif k == "ry": qc.ry(op[2], op[1])
        elif k == "cry": qc.cry(op[3], op[1], op[2])
        elif k == "rz": qc.rz(op[2], op[1])
        elif k == "gphase": qc.global_phase += op[1]
        elif k == "mcx": qc.mcx(list(op[1]), op[3], ctrl_state=sum(b << i for i, b in enumerate(op[2])))
        elif k == "mcry":
            qc.append(RYGate(op[4]).control(len(op[1]), ctrl_state=sum(b << i for i, b in enumerate(op[2]))),
                      list(op[1]) + [op[3]])
        elif k == "postselect": qc.measure(op[1], cd[op[2]])
        elif k == "reset": qc.reset(op[1])
        else: raise ValueError(k)
    for i in range(nd):
        qc.measure(i, cm[i])
    return qc


def resources(isa, backend):
    two = one = meas = rst = 0; esp = 1.0
    for ins in isa.data:
        name = ins.operation.name
        if name in ("barrier", "delay"):
            continue
        qargs = tuple(isa.find_bit(x).index for x in ins.qubits)
        if name == "measure": meas += 1
        elif name == "reset": rst += 1
        elif len(qargs) == 2: two += 1
        elif len(qargs) == 1: one += 1
        try:
            p = backend.target[name].get(qargs)
            if p is not None and p.error is not None:
                esp *= (1.0 - p.error)
        except KeyError:
            pass
    return dict(two_qubit=two, one_qubit=one, measure=meas, reset=rst, depth=int(isa.depth()), esp=float(esp))


def run_counts(sim, isa, shots, seed, nd, ref):
    res = sim.run(isa, shots=shots, seed_simulator=seed, memory=True).result()
    mem = res.get_memory()
    acc = [s.split()[0] for s in mem if set(s.split()[1]) == {"0"}]        # 'cdata cdiff'
    P = float(np.linalg.norm(ref) ** 2); ideal = np.abs(ref) ** 2 / P
    emp = np.bincount([int(b, 2) for b in acc], minlength=2 ** nd) / max(len(acc), 1)
    rate = len(acc) / shots; se = np.sqrt(P * (1 - P) / shots)
    md = res.results[0].metadata if res.results else {}
    return dict(shots=shots, accepted=len(acc), acceptance=rate, P_ref=P, z=float((rate - P) / max(se, 1e-12)),
                tvd_conditional_on_acceptance=float(0.5 * np.sum(np.abs(emp - ideal))),
                tvd_shot_bound=float(0.5 * np.sqrt((2 ** nd - 1) / max(len(acc), 1))),
                raw_counts=dict(res.get_counts()),                       # full 'cdata cdiff' histogram
                simulator=dict(method=md.get("method"), num_qubits_simulated=md.get("num_qubits"),
                               active_input_qubits=md.get("active_input_qubits"),
                               noise=str(md.get("noise")), seed_simulator=seed))


def layout_of(isa):
    try:
        return [int(i) for i in isa.layout.final_index_layout()]
    except Exception:
        return None
