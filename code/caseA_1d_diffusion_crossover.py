"""1D diffusion cost: bit-factorized (one reused ancilla, mid-circuit measure/reset) vs the original modewise UCRY
(locked legacy solver, two deferred ancillas), n = 2..10 (N = 4..1024). Follow-up to results_newstep_20261203,
where the new 1D step had 14-45 % more CX than the modewise step up to N = 64. 6 Dec 2026.
Evidence category 2 (Qiskit compilation + exact statevector simulation).

Both full steps use the SAME multiplexed advection (caseA_1d_story.mux_advection_1d with legacy K_phys):
  new      : D_bit(dt/2) -> QFT -> A_mux -> QFT^-1 -> D_bit(dt/2)          (data in Fourier basis, n+1 qubits)
  modewise : QFT D_UCRY IQFT -> A_mux -> QFT D_UCRY IQFT  (legacy ValidStrangSolver.qc layout, n+2 qubits)
Diffusion-only rows: the two diffusion half-steps alone (bit-factorized incl. index reversal, measure, reset;
modewise = the two legacy UCRY gates), and the QFT pairs each layout needs (new 1, modewise 2).
Contract: caseA_newstep_resources.tr (basis cx rz sx x + measure/reset, opt 1, seed 7, qubits_initially_zero=False).
Validation (asserted, rows recorded only if they pass):
  new step: compiled dynamic circuit simulated instruction by instruction vs lam F A_trot F^H lam (3 complex inputs);
  modewise step: compiled circuit, success block (a1 = a2 = 0) vs caseA_1d_story.step_reference (locked legacy matrix).
Output: results_newstep_20261203/diffusion_crossover_1d.json
"""
import json, os, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import caseA_1d_story as S1
import caseA_newstep_resources as NS
import ibm_fake_device as IB

TOL = 1e-9
sha = lambda b: hashlib.sha256(b).hexdigest()

if __name__ == "__main__":
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    import qiskit
    ns = [int(a) for a in sys.argv[1:]] or list(range(2, 11))
    dt = 0.02; t0 = time.time(); L, prov = S1.load_legacy(); rows = []
    for n in ns:
        ts = time.time(); cfg = S1.legacy_cfg(L, n); N = cfg.N; IB.C2.NU = cfg.nu
        leg = L["ValidStrangSolver"](cfg, dt=dt, do_swaps=False, adv_mode="gray_trotter")
        K = leg.K_phys; Atr = S1.trotter_matrix(K, n, dt)
        lam = np.exp(-cfg.nu * (2 * np.pi * np.fft.fftfreq(N, d=cfg.h)) ** 2 * dt / 2)
        ref = lambda v: lam * NS.fft_o(Atr @ NS.ifft_o(lam * v))
        adv = S1.mux_advection_1d(K, n, dt)
        ins = [NS.rand_state(n, 7000 + 10 * n + k) for k in range(3)]
        # new step
        qn, nf = NS.step_1d(n, dt, K, adv); tn = NS.tr(qn); en = 0.0
        for v in ins:
            psi, r = NS.run_dynamic(tn, NS.embed(v, n + 1), n); assert r < TOL
            en = max(en, float(np.max(np.abs(psi[:N] - ref(v)))))
        assert en < TOL, (n, en)
        # modewise step (legacy layout, same advection)
        tm = NS.tr(S1.full_step(leg, adv.to_gate(), n)); Sref = S1.step_reference(L, cfg, n, dt); em = 0.0
        for v in ins:
            u = NS.ifft_o(v); psi = np.zeros(4 * N, complex); psi[:N] = u
            out = Statevector(psi).evolve(tm).data[:N]
            em = max(em, float(np.max(np.abs(out - Sref @ u))))
        assert em < TOL, (n, em)
        # diffusion only
        dn = NS.components_1d(n, dt, adv, 1)["diffusion"]
        dm = QuantumCircuit(leg.qr_sys, leg.qr_a1, leg.qr_a2)
        dm.append(leg.diff_gate, [leg.qr_a1[0]] + list(leg.qr_sys)); dm.append(leg.diff_gate, [leg.qr_a2[0]] + list(leg.qr_sys))
        qf = NS.components_1d(n, dt, adv, 1)["qft"]
        row = dict(n=n, N=N, dt=dt, factors_per_half=nf,
                   new_step=NS.metrics(tn), modewise_step=NS.metrics(tm),
                   new_diffusion=NS.metrics(NS.tr(dn)), modewise_diffusion=NS.metrics(NS.tr(dm)),
                   qft_pair=NS.metrics(NS.tr(qf)), new_qft_pairs=1, modewise_qft_pairs=2,
                   advection=NS.metrics(NS.tr(adv)), new_check=en, modewise_check=em, seconds=round(time.time() - ts, 1))
        rows.append(row)
        print(n, N, "step new/modewise", row["new_step"]["cx"], row["modewise_step"]["cx"], "diff", row["new_diffusion"]["cx"],
              row["modewise_diffusion"]["cx"], "depth", row["new_step"]["depth"], row["modewise_step"]["depth"],
              "err %.1e %.1e" % (en, em), row["seconds"], "s", flush=True)
    os.makedirs(os.path.join(HERE, "results_newstep_20261203"), exist_ok=True)
    out = os.path.join(HERE, "results_newstep_20261203", "diffusion_crossover_1d.json")
    json.dump(dict(meta=dict(date="2026-12-06", qiskit=qiskit.__version__, legacy=prov,
                             contract="caseA_newstep_resources.tr (opt 1, seed 7, qubits_initially_zero=False)",
                             source_sha256={f: sha(open(os.path.join(HERE, f), "rb").read()) for f in
                                            ("caseA_1d_diffusion_crossover.py", "caseA_newstep_resources.py", "caseA_1d_story.py", "ibm_fake_device.py")},
                             seconds=round(time.time() - t0, 1)), rows=rows), open(out, "w"), indent=1)
    print("done", round(time.time() - t0, 1))
