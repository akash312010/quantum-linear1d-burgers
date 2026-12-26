"""Shared tools for the two-dimensional circuits: registers, bit-factorized diffusion, a NumPy gate simulator and the
translation of an operation list to a Qiskit circuit.

Diffusion half-step D(dt/2): exact factorized damping exp(-beta kappa^2) per axis (Pfeffer et al. 2025: reflection by the
top bit, then positive products of bits) with one ancilla that is measured and reset after every factor. A step is
accepted when every outcome is 0.

Register layout (index = kx*N + ky):
    qubits 0 .. n-1   : y register (LSB first)
    qubits n .. 2n-1  : x register (LSB first)
    qubit  2n         : the ancilla
"""
import hashlib, os, platform, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C2


# ------------------------------------------------------------------ op list


def reg(n, axis):
    return list(range(n)) if axis == "y" else list(range(n, 2 * n))


def diffusion_ops(n, dt, axis, clbit0):
    """Exact bit-factorised exp(-beta kappa^2) on one axis; returns (ops, next clbit)."""
    q = reg(n, axis); anc = 2 * n
    bp = C2.NU * dt / 2 * (2 * np.pi) ** 2
    top, low = q[n - 1], q[: n - 1]
    facs = [((low[r],), 4 ** r) for r in range(n - 1)]
    facs += [((low[r], low[s]), 2 ** (r + s + 1)) for r in range(n - 1) for s in range(r + 1, n - 1)]
    facs += [((low[r], top), 2 ** (r + 1)) for r in range(n - 1)]
    facs += [((top,), 1)]
    ops = [("cx", top, b, "diff") for b in low]
    cb = clbit0
    for ctrls, c in facs:
        lam = np.exp(-bp * c)
        if lam >= 1.0:
            continue
        ops.append(("mcry", ctrls, tuple([1] * len(ctrls)), anc, 2 * np.arccos(lam), "diff"))
        ops.append(("postselect", anc, cb, "diff")); cb += 1
        ops.append(("reset", anc, "diff"))
    ops += [("cx", top, b, "diff") for b in reversed(low)]
    return ops, cb


# ------------------------------------------------------------------ numpy gate simulator
class NumpySim:
    def __init__(self, nq, psi):
        self.nq = nq; self.psi = psi.astype(complex).copy(); self.idx = np.arange(2 ** nq)
        self.probs = []; self.phase = 0.0

    def bit(self, q):
        return (self.idx >> q) & 1

    def _sel(self, ctrls, vals):
        s = np.ones(len(self.idx), bool)
        for q, v in zip(ctrls, vals):
            s &= self.bit(q) == v
        return s

    def x_on(self, sel, t):
        perm = self.idx.copy(); perm[sel] = self.idx[sel] ^ (1 << t); self.psi = self.psi[perm]

    def ry_on(self, sel, t, th):
        s = sel & (self.bit(t) == 0)
        i0 = self.idx[s]; i1 = i0 | (1 << t)
        a, b = self.psi[i0].copy(), self.psi[i1].copy()
        c, sn = np.cos(th / 2), np.sin(th / 2)
        self.psi[i0] = c * a - sn * b; self.psi[i1] = sn * a + c * b

    def run(self, ops):
        for op in ops:
            k = op[0]
            if k == "cx":
                self.x_on(self.bit(op[1]) == 1, op[2])
            elif k == "h":
                t = op[1]; i0 = self.idx[self.bit(t) == 0]; i1 = i0 | (1 << t)
                a, b = self.psi[i0].copy(), self.psi[i1].copy()
                self.psi[i0] = (a + b) / np.sqrt(2); self.psi[i1] = (a - b) / np.sqrt(2)
            elif k == "ry":
                self.ry_on(np.ones(len(self.idx), bool), op[1], op[2])
            elif k == "cry":
                self.ry_on(self.bit(op[1]) == 1, op[2], op[3])
            elif k == "mcry":
                self.ry_on(self._sel(op[1], op[2]), op[3], op[4])
            elif k == "mcx":
                self.x_on(self._sel(op[1], op[2]), op[3])
            elif k == "rz":
                z = 1 - 2 * self.bit(op[1]); self.psi *= np.exp(-1j * op[2] / 2 * z)
            elif k == "gphase":
                self.psi *= np.exp(1j * op[1])
            elif k == "postselect":
                keep = self.bit(op[1]) == 0
                p = np.sum(np.abs(self.psi[keep]) ** 2) / np.sum(np.abs(self.psi) ** 2)
                self.probs.append(p); self.psi[~keep] = 0
            elif k == "reset":
                assert np.allclose(self.psi[self.bit(op[1]) == 1], 0, atol=1e-13), "reset on non-zero branch"
            else:
                raise ValueError(k)
        return self


def embed(v, n):
    full = np.zeros(2 ** (2 * n + 1), complex); full[: 4 ** n] = v; return full


def to_qiskit(ops, n, ncb, measure_data=False, classical=True):
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    from qiskit.circuit.library import RYGate
    q = QuantumRegister(2 * n + 1, "q")
    cd = ClassicalRegister(max(ncb, 1), "cdiff") if classical else None
    regs = [q, cd] if classical else [q]
    if measure_data:
        cdat = ClassicalRegister(2 * n, "cdata"); regs.append(cdat)
    qc = QuantumCircuit(*regs)
    for op in ops:
        k = op[0]
        if k == "cx": qc.cx(op[1], op[2])
        elif k == "h": qc.h(op[1])
        elif k == "ry": qc.ry(op[2], op[1])
        elif k == "cry": qc.cry(op[3], op[1], op[2])
        elif k == "rz": qc.rz(op[2], op[1])
        elif k == "gphase": qc.global_phase += op[1]
        elif k == "mcx":
            cs = sum(v << i for i, v in enumerate(op[2]))
            qc.mcx(list(op[1]), op[3], ctrl_state=cs)
        elif k == "mcry":
            cs = sum(v << i for i, v in enumerate(op[2]))
            qc.append(RYGate(op[4]).control(len(op[1]), ctrl_state=cs), list(op[1]) + [op[3]])
        elif k == "postselect": qc.measure(op[1], cd[op[2]])
        elif k == "reset": qc.reset(op[1])
        else: raise ValueError(k)
    if measure_data:
        for i in range(2 * n):
            qc.measure(i, cdat[i])
    return qc


def meta():
    m = dict(python=platform.python_version(), numpy=np.__version__, time=time.strftime("%Y-%m-%d %H:%M:%S"),
             sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
             sha256_model_2d=hashlib.sha256(open(os.path.join(HERE, "model_2d.py"), "rb").read()).hexdigest())
    try:
        import qiskit; m["qiskit"] = qiskit.__version__
        import qiskit_aer; m["qiskit_aer"] = qiskit_aer.__version__
    except Exception as e:
        m["qiskit"] = f"unavailable ({type(e).__name__})"
    m["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    m["standalone_kernel_qubits_initially_zero"] = False
    return m
