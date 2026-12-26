"""Full 2D Case A step as a circuit (main method of the paper), shared by the noise study and the
forced trajectories.

State convention: data in the Fourier basis, uh = model_2d.to_hat(u)
(fft2/N, unitary), registers y = low n bits, x = high n bits, index = x*N + y, diffusion ancilla
= qubit 2n. One step, with exact bit-factorised diffusion:
    D_x(dt/2) D_y(dt/2) -> QFT_y QFT_x (Fourier -> position; Qiskit QFTGate, full convention)
    -> Case A advection in position space -> QFT_y^-1 QFT_x^-1 -> D_x(dt/2) D_y(dt/2).
Advection variants (same centered-FD ordered edge product, palindromic xe xo ye yo(dt) ye xo xe):
    "A_mux"  : caseA_mux_2d.multiplexed_caseA_circuit (binary position labels, UCRY per matching)
    "A_orig" : caseA_2d_qiskit.caseA_advection_ops on Gray-coded labels, wrapped in
               binary->Gray encode / Gray->binary decode on each register.
Reference map (matrix, category 1):  lam * to_hat(caseA_reference(from_hat(lam * v))).
Velocity: model_2d.grid_fields supplies (u0, f, Ux, Uy). set_velocity("vortex") replaces it by a
uniform flow plus a periodised Gaussian vortex (many Fourier harmonics) without editing model_2d.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import circuit_tools_2d as QB
import caseA_2d_qiskit as QA
import caseA_mux_2d as AM

_TG_FIELDS = C.grid_fields
VORTEX = dict(x0=0.25, y0=0.5, s=0.08, umax=0.3)        # Gaussian vortex, peak swirl speed 0.3


def _vortex_fields(N):
    u0, f, _, _ = _TG_FIELDS(N)
    x = np.arange(N) / N; X, Y = np.meshgrid(x, x, indexing="ij")
    s = VORTEX["s"]; G = VORTEX["umax"] * s * np.exp(0.5)       # max |grad psi| = umax
    Ux = np.full((N, N), C.U0); Uy = np.zeros((N, N))
    for a in (-1, 0, 1):                                       # periodic images (tail < 1e-8)
        for b in (-1, 0, 1):
            dx = X - VORTEX["x0"] - a; dy = Y - VORTEX["y0"] - b
            g = G * np.exp(-(dx ** 2 + dy ** 2) / (2 * s ** 2))
            Ux += -dy / s ** 2 * g                             # U = (U0 + dpsi/dy, -dpsi/dx)
            Uy += dx / s ** 2 * g
    return u0, f, Ux, Uy


def set_velocity(name):
    """'tg' = Taylor-Green flow of model_2d (default); 'vortex' = U0 + Gaussian vortex."""
    C.grid_fields = _TG_FIELDS if name == "tg" else _vortex_fields


def lam_vec(n, dt):
    N = 2 ** n; kx = C.kappa_signed(N)
    return np.exp(-C.NU * (np.kron(kx ** 2, np.ones(N)) + np.kron(np.ones(N), kx ** 2)) * dt / 2)


def reference_step(n, dt, v):
    """Case A split map on Fourier data v (unnormalised accepted branch)."""
    N = 2 ** n; lam = lam_vec(n, dt)
    w = C.from_hat(lam * v, N)
    w = QA.caseA_reference(n, dt, w)
    return lam * C.to_hat(w, N)


def gray_encode(qc, qs):          # |b> -> |b XOR (b >> 1)>
    for j in range(len(qs) - 1):
        qc.cx(qs[j + 1], qs[j])


def gray_decode(qc, qs):          # inverse of gray_encode
    for j in range(len(qs) - 2, -1, -1):
        qc.cx(qs[j + 1], qs[j])


def advection_block(n, dt, variant):
    """Unitary block on 2n+1 qubits: Fourier -> position, Case A advection, position -> Fourier."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFTGate
    qc = QuantumCircuit(2 * n + 1)
    ys, xs = QB.reg(n, "y"), QB.reg(n, "x")
    qc.append(QFTGate(n), ys); qc.append(QFTGate(n), xs)
    if variant == "A_mux":
        qc.compose(AM.multiplexed_caseA_circuit(n, dt), qubits=range(2 * n + 1), inplace=True)
    elif variant == "A_orig":
        gray_encode(qc, ys); gray_encode(qc, xs)
        qc.compose(QB.to_qiskit(QA.caseA_advection_ops(n, dt), n, 1, classical=False),
                   qubits=range(2 * n + 1), inplace=True)
        gray_decode(qc, ys); gray_decode(qc, xs)
    else:
        raise ValueError(variant)
    qc.append(QFTGate(n).inverse(), ys); qc.append(QFTGate(n).inverse(), xs)
    return qc


def diffusion_halves(n, dt):
    d1, cb = QB.diffusion_ops(n, dt, "x", 0)
    d2, cb = QB.diffusion_ops(n, dt, "y", cb)
    d3, cb = QB.diffusion_ops(n, dt, "x", cb)
    d4, cb = QB.diffusion_ops(n, dt, "y", cb)
    return d1 + d2, d3 + d4, cb


def append_ops(qc, ops, cd):
    """Same gate mapping as ibm_fake_device.build_circuit / circuit_tools_2d.to_qiskit."""
    from qiskit.circuit.library import RYGate
    for op in ops:
        k = op[0]
        if k == "cx": qc.cx(op[1], op[2])
        elif k == "mcry":
            qc.append(RYGate(op[4]).control(len(op[1]), ctrl_state=sum(b << i for i, b in enumerate(op[2]))),
                      list(op[1]) + [op[3]])
        elif k == "postselect": qc.measure(op[1], cd[op[2]])
        elif k == "reset": qc.reset(op[1])
        else: raise ValueError(k)


def full_circuit(n, dt, variant, v=None, basis="fourier"):
    """Preparation (optional) + Case A step with mid-circuit diffusion measurements/resets +
    optional readout basis change + data measurement. Classical regs: cdiff, cdata."""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import StatePreparation, QFTGate
    dA, dB, ncb = diffusion_halves(n, dt)
    q = QuantumRegister(2 * n + 1, "q"); cd = ClassicalRegister(ncb, "cdiff"); cm = ClassicalRegister(2 * n, "cdata")
    qc = QuantumCircuit(q, cd, cm)
    if v is not None:
        qc.append(StatePreparation(v), list(range(2 * n)))
    append_ops(qc, dA, cd)
    qc.compose(advection_block(n, dt, variant), qubits=list(range(2 * n + 1)), inplace=True)
    append_ops(qc, dB, cd)
    if basis == "position":
        qc.append(QFTGate(n), QB.reg(n, "y")); qc.append(QFTGate(n), QB.reg(n, "x"))
    for i in range(2 * n):
        qc.measure(i, cm[i])
    return qc


def compiled_segments(n, dt, variant, opt=1):
    """Transpiled unitary segments split at the diffusion post-selections (step-independent).
    Returns [("qc", circuit) | ("post", ancilla)] for exact-amplitude (Statevector) execution."""
    from qiskit import transpile
    dA, dB, _ = diffusion_halves(n, dt)

    def split(ops):
        segs, cur = [], []
        for op in ops:
            if op[0] == "postselect":
                segs.append(("ops", cur)); segs.append(("post", op[1])); cur = []
            elif op[0] != "reset":
                cur.append(op)
        segs.append(("ops", cur)); return segs

    raw = split(dA)
    last = raw.pop()                                      # trailing diffusion ops join the advection block
    adv = QB.to_qiskit(last[1], n, 1, classical=False).compose(advection_block(n, dt, variant))
    tailB = split(dB); first = tailB.pop(0)
    adv = adv.compose(QB.to_qiskit(first[1], n, 1, classical=False))
    plan = raw + [("qc_raw", adv)] + tailB
    out = []
    for kind, s in plan:
        if kind == "post":
            out.append(("post", s)); continue
        qc = s if kind == "qc_raw" else QB.to_qiskit(s, n, 1, classical=False)
        t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=opt,
                      seed_transpiler=7, qubits_initially_zero=False)
        assert t.layout is None or t.layout.final_layout is None, "unexpected qubit permutation"
        out.append(("qc", t))
    return out


def run_segments(segs, psi):
    """Exact amplitudes: evolve each compiled segment, project the ancilla to 0 at each
    post-selection. Returns (unnormalised accepted-branch state, product of step probabilities)."""
    from qiskit.quantum_info import Statevector
    probs = []
    for kind, s in segs:
        if kind == "qc":
            psi = Statevector(psi).evolve(s).data
        else:
            keep = ((np.arange(len(psi)) >> s) & 1) == 0
            probs.append(np.sum(np.abs(psi[keep]) ** 2) / np.sum(np.abs(psi) ** 2))
            psi = np.where(keep, psi, 0)
    return psi, float(np.prod(probs))
