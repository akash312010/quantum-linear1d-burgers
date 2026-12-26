"""Multiplexed two-dimensional advection circuit of the paper.

Same Case A split map as caseA_2d_qiskit (centered FD, edge groups x-even, x-odd, y-even,
y-odd(dt), y-even, x-odd, x-even), in ordinary binary position encoding (no Gray code):
  * an even matching {(2i, 2i+1)} along an axis is one uniformly controlled Ry (UCRY) on the
    lowest bit of that axis, multiplexed over all other 2n-1 data qubits, angle -2 w tau per pair;
  * an odd matching {(2i+1, 2i+2)} is S UCRY S^-1, with S the cyclic +1 shift of that axis.
The ancilla is left idle during advection.
Because the encoding is binary, Case A needs no Gray encode/decode around the Fourier diffusion,
only the one-axis QFTs.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import model_2d as C
import circuit_tools_2d as QB


def shift(qc, qs, increment):
    """Binary cyclic increment (+1) or decrement (-1) on register qs, without workspace."""
    if increment:
        for j in range(len(qs) - 1, 0, -1):
            qc.mcx(qs[:j], qs[j])
        qc.x(qs[0])
    else:
        qc.x(qs[0])
        for j in range(1, len(qs)):
            qc.mcx(qs[:j], qs[j])


def multiplexed_caseA_circuit(n, dt):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UCRYGate
    N = 2 ** n
    qc = QuantumCircuit(2 * n + 1)
    edges = C.caseA_edges(N)
    seq = [("xe", dt / 2), ("xo", dt / 2), ("ye", dt / 2), ("yo", dt),
           ("ye", dt / 2), ("xo", dt / 2), ("xe", dt / 2)]
    for name, tau in seq:
        qs = QB.reg(n, "x" if name[0] == "x" else "y")
        target = qs[0]
        controls = [j for j in range(2 * n) if j != target]
        angles = np.zeros(2 ** (2 * n - 1))
        odd = name[1] == "o"
        for p, _, w in edges[name]:
            i, j = divmod(p, N)
            if odd:
                if name[0] == "x": i = (i - 1) % N
                else: j = (j - 1) % N
            index = i * N + j
            assert not ((index >> target) & 1)
            ci = sum(((index >> bit) & 1) << t for t, bit in enumerate(controls))
            angles[ci] = -2 * w * tau
        if odd: shift(qc, qs, increment=False)
        qc.append(UCRYGate(angles.tolist()), [target] + controls)
        if odd: shift(qc, qs, increment=True)
    return qc
