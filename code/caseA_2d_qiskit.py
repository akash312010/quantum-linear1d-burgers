"""Two-dimensional centered finite-difference advection with one controlled rotation per pair (Gray-code labels).

This earlier circuit form has the same split map as the multiplexed circuit of the paper (caseA_mux_2d.py). It is kept as
an independent check (variant A_orig); the paper uses the multiplexed form (variant A_mux).
Encoding: grid point (i, j) is stored at (g(i), g(j)), g(m) = m ^ (m >> 1). Registers as in circuit_tools_2d.py.
Order of the groups: x-even(dt/2) x-odd(dt/2) y-even(dt/2) y-odd(dt) y-even(dt/2) x-odd(dt/2) x-even(dt/2).
Each pair (p, q) with weight w = K[p, q] is an Ry on the one qubit in which the labels differ, angle -2 w tau,
controlled on the other 2n-1 data qubits through the ancilla.
Modes: --mode local  NumPy gate simulation against the matrix map;  --mode sv  compiled Qiskit circuit against it.
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C2
import circuit_tools_2d as QB


def gray(m):
    return m ^ (m >> 1)


def edge_ops(n, edges, tau, axis):
    """Ops for one group of disjoint edges along `axis` ('x' or 'y')."""
    N = 2 ** n; anc = 2 * n
    X, Y = QB.reg(n, "x"), QB.reg(n, "y")
    ops = []
    for (p, q, w) in edges:
        ip, jp = divmod(p, N); iq, jq = divmod(q, N)
        if axis == "x":
            ga, gb, gother = gray(ip), gray(iq), gray(jp)
            areg, oreg = X, Y
        else:
            ga, gb, gother = gray(jp), gray(jq), gray(ip)
            areg, oreg = Y, X
        diff = ga ^ gb
        assert diff and diff & (diff - 1) == 0, "Gray neighbours must differ in one bit"
        t = diff.bit_length() - 1
        sign = 1 if ((ga >> t) & 1) == 0 else -1
        ctrls, vals = [], []
        for b in range(n):
            if b != t:
                ctrls.append(areg[b]); vals.append((ga >> b) & 1)
        for b in range(n):
            ctrls.append(oreg[b]); vals.append((gother >> b) & 1)
        ang = -2.0 * w * tau * sign
        ops.append(("mcx", tuple(ctrls), tuple(vals), anc, "adv"))
        ops.append(("cry", anc, areg[t], ang, "adv"))
        ops.append(("mcx", tuple(ctrls), tuple(vals), anc, "adv"))
    return ops


def caseA_advection_ops(n, dt):
    N = 2 ** n
    G = C2.caseA_edges(N)
    seq = [("xe", dt / 2, "x"), ("xo", dt / 2, "x"), ("ye", dt / 2, "y"), ("yo", dt, "y"),
           ("ye", dt / 2, "y"), ("xo", dt / 2, "x"), ("xe", dt / 2, "x")]
    ops = []
    for g, tau, ax in seq:
        ops += edge_ops(n, G[g], tau, ax)
    return ops


def caseA_reference(n, dt, v):
    N = 2 ** n; G = C2.caseA_edges(N); size = N * N
    half = {g: C2.edge_rotation(G[g], dt / 2, size) for g in ("xe", "xo", "ye")}
    w = v.copy()
    for g in ("xe", "xo", "ye"):
        w = half[g] @ w
    w = C2.edge_rotation(G["yo"], dt, size) @ w
    for g in ("ye", "xo", "xe"):
        w = half[g] @ w
    return w


def gray_perm(n):
    N = 2 ** n
    return np.array([gray(i) * N + gray(j) for i in range(N) for j in range(N)])


def mode_local(ns, dts, seed):
    rng = np.random.default_rng(seed); rows = []
    for n in ns:
        P = gray_perm(n)
        for dt in dts:
            ops = caseA_advection_ops(n, dt)
            for _ in range(4):
                v = rng.normal(size=4 ** n) + 1j * rng.normal(size=4 ** n); v /= np.linalg.norm(v)
                enc = np.zeros(4 ** n, complex); enc[P] = v
                s = QB.NumpySim(2 * n + 1, QB.embed(enc, n)).run(ops)
                ref = np.zeros(4 ** n, complex); ref[P] = caseA_reference(n, dt, v)
                err = float(np.max(np.abs(s.psi[: 4 ** n] - ref))); res = float(np.max(np.abs(s.psi[4 ** n:])))
                rows.append(dict(n=n, dt=dt, adv_err=err, anc_residue=res, rotations=sum(o[0] == "cry" for o in ops)))
                assert err < 1e-10 and res < 1e-12, rows[-1]
    return rows


def mode_sv(ns, dts, seed, opt):
    """Run the compiled operator on arbitrary inputs, not an implicit |0...0>."""
    from qiskit import transpile
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        perm = gray_perm(n)
        for dt in dts:
            qc = QB.to_qiskit(caseA_advection_ops(n, dt), n, 1, classical=False)
            compiled = transpile(qc, basis_gates=["cx", "rz", "sx", "x"],
                                 optimization_level=opt, seed_transpiler=7,
                                 qubits_initially_zero=False)
            for _ in range(2):
                v = rng.normal(size=4**n) + 1j*rng.normal(size=4**n)
                v /= np.linalg.norm(v)
                encoded = np.zeros(4**n, complex)
                encoded[perm] = v
                out = Statevector(QB.embed(encoded, n)).evolve(compiled).data
                expected = np.zeros(4**n, complex)
                expected[perm] = caseA_reference(n, dt, v)
                error = float(np.max(np.abs(out[:4**n] - expected)))
                residue = float(np.max(np.abs(out[4**n:])))
                assert error < 1e-9 and residue < 1e-9, (n, dt, error, residue)
                rows.append(dict(n=n, dt=dt, opt=opt, qubits_initially_zero=False,
                                 qiskit_transpiled_error=error, anc_residue=residue))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["local", "sv"])
    ap.add_argument("--n", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--dt", type=float, nargs="+", default=[1e-3, 2e-2])
    ap.add_argument("--opt", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2468)
    ap.add_argument("--out", default=os.path.join(HERE, "results_2d"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    if a.mode == "local": rows = mode_local(a.n, a.dt, a.seed)
    else: rows = mode_sv(a.n, a.dt, a.seed, a.opt)
    meta = QB.meta(); meta["sha256_caseA_2d_qiskit"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    fn = os.path.join(a.out, f"caseA2d_{a.mode}_n{'-'.join(map(str, a.n))}_opt{a.opt}_{os.environ.get('SLURM_JOB_ID', 'local')}.json")
    json.dump(dict(meta=meta, args=vars(a), seconds=time.time() - t0, rows=rows, status="PASS"), open(fn, "w"), indent=1)
    if a.mode == "local":
        print("max adv err", max(r["adv_err"] for r in rows), "rotations", sorted({(r["n"], r["rotations"]) for r in rows}))
    print("PASS ->", fn)
