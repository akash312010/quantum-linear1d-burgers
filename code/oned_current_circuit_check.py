"""1D paper studies rerun with the CURRENT circuit, compared with the stored 1D results. 6 Dec 2026. Runs on RCC.
Evidence category 2 (compiled Qiskit circuit, exact statevector, gate by gate).

Why: the stored 1D results (08_Figures_and_Results/Final Results, Studies A, B, E, F, G; generated 10-11 Jun 2026 by
code/legacy/paper_results_RC_June10.ipynb) were produced with the previous D-A-D circuit. The new paper shows
only the current circuit (multiplexed advection + bit-factorized diffusion, ONE ancilla measured/reset mid-circuit), so
its 1D figures must come from runs of that circuit. This script checks whether rerunning gives the same numbers.

How: the notebook's own code cells are executed unchanged (definitions + harness, Study A, A addendum, B, E, F), with
ValidStrangSolver.step_fourier replaced in MODE=new by the compiled current circuit:
    input  = Fourier coefficients of v1/||v1|| read from the notebook's own sparse_state_prep circuit (fft_o convention,
             = conj of the prepared amplitudes, see the notebook docstring "S_hat_q = conj(FFT(v/||v||))/sqrt(N)")
    step   = caseA_newstep_resources.step_1d(n, dt, K_phys, mux_advection_1d) compiled with NS.tr, simulated with
             NS.run_dynamic (measure -> project ancilla on 0, reset -> residue check)
    output = ifft_o(accepted branch) * ||v1||, success probability = ||accepted branch||^2  (same as the notebook)
In MODE=new every call is also compared with the original step_fourier on the same input (every call for A/B/E/F,
every 250th call for G); the largest difference is recorded. MODE=legacy runs the notebook unchanged (reproduction).
Study G (T = 50, 50 000 steps; its driver is not in the notebook) is rebuilt from the Study F loop and the stored sheet
layout: energy and cumulative log10 P every 50 steps, final field, L2 vs DOP853 at T = 50.
Studies C (noise) and D (circuit cost) are not rerun: they are circuit-specific and are replaced by new studies.
Outputs: $OUT/paper_results_run/Study*/... (same layout and Excel files as the stored results) and $OUT/check_<MODE>.json
Usage: MODE=new|legacy OUT=dir python oned_current_circuit_check.py
"""
import json, os, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

MODE = os.environ.get("MODE", "new"); OUT = os.path.abspath(os.environ.get("OUT", os.path.join(HERE, f"results_1dcheck_20261206/{MODE}")))
NB = os.environ.get("NB", os.path.join(HERE, "legacy", "paper_results_RC_June10.ipynb"))
CELL_KEYS = ["PAPER RUN HARNESS", "STUDY A — Validation", "Study A addendum", "STUDY B — Convergence",
             "STUDY E — viscosity sweep", "STUDY F — Energy budget"]
sha = lambda b: hashlib.sha256(b).hexdigest()

raw = open(NB, "rb").read()
cells = ["".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
sel = []
for key in CELL_KEYS:
    hit = [c for c in cells if key in c]
    assert len(hit) == 1, (key, len(hit)); sel.append(hit[0])

os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
import types
mod = types.ModuleType("paper_rerun"); sys.modules["paper_rerun"] = mod   # dataclasses need a registered module
ns = mod.__dict__
t0 = time.time()
exec(compile(sel[0], "paper_results_RC_June10.ipynb[definitions+harness]", "exec"), ns)

stats = dict(calls=0, compared=0, max_abs_out_diff=0.0, max_abs_p_diff=0.0, max_reset_residue=0.0)
if MODE == "new":
    from qiskit.quantum_info import Statevector
    import caseA_newstep_resources as NS
    import caseA_1d_story as S1
    import ibm_fake_device as IB
    _orig = ns["ValidStrangSolver"].step_fourier
    _cache = {}
    COMPARE_EVERY = {"value": 1}

    def _compiled(self):
        cfg = self.cfg; n = cfg.nq; K = self.K_phys
        key = (n, round(float(self.dt), 15), round(float(cfg.nu), 15), sha(np.ascontiguousarray(K).tobytes()))
        if key not in _cache:
            assert abs(cfg.L - 1.0) < 1e-15, "bit-factorized diffusion builder assumes L = 1"
            IB.C2.NU = float(cfg.nu)
            qc, _ = NS.step_1d(n, float(self.dt), K, S1.mux_advection_1d(K, n, float(self.dt)))
            _cache[key] = (NS.tr(qc), n, cfg.N)
        return _cache[key]

    def step_fourier_current(self, prep_qc, v_norm, return_prob=False):
        if v_norm < 1e-15:
            zero = np.zeros(self.cfg.N, dtype=complex); return (zero, 1.0) if return_prob else zero
        t, n, N = _compiled(self)
        v = np.conj(Statevector(prep_qc).data)                   # fft_o(v1/||v1||), as prepared by the notebook
        psi, res = NS.run_dynamic(t, NS.embed(v, n + 1), n)
        acc = psi[:N]; p = float(np.sum(np.abs(acc) ** 2)); out = NS.ifft_o(acc) * v_norm
        stats["calls"] += 1; stats["max_reset_residue"] = max(stats["max_reset_residue"], float(res))
        if stats["calls"] % COMPARE_EVERY["value"] == 0:
            o2, p2 = _orig(self, prep_qc, v_norm, return_prob=True)
            stats["compared"] += 1
            stats["max_abs_out_diff"] = max(stats["max_abs_out_diff"], float(np.max(np.abs(out - o2))))
            stats["max_abs_p_diff"] = max(stats["max_abs_p_diff"], abs(p - p2))
        return (out, p) if return_prob else out

    ns["ValidStrangSolver"].step_fourier = step_fourier_current

timing = {}
for key, src in zip(CELL_KEYS[1:], sel[1:]):
    ts = time.time(); exec(compile(src, f"paper_results_RC_June10.ipynb[{key}]", "exec"), ns)
    timing[key] = round(time.time() - ts, 1); print("cell done:", key, timing[key], "s", flush=True)

# ---------------- Study G (rebuilt from the Study F loop and the stored sheet layout)
if MODE == "new":
    COMPARE_EVERY["value"] = 250
ts = time.time(); g = ns
pG = g["base_params"](NQ=4, T_FINAL=50.0); cfG = g["PhysicsConfig"](pG)
qsG = g["ValidStrangSolver"](cfG, dt=pG.DT, do_swaps=pG.DO_SWAPS, adv_mode="gray_trotter")
N, h, dt = cfG.N, cfG.h, pG.DT; nsteps = int(round(pG.T_FINAL / dt)); every = 50
u = cfG.u0.copy().astype(complex); cum = 0.0; Et = [(0.0, 0.5 * h * float(np.sum(np.real(u) ** 2)))]; cl = []
for step in range(nsteps):
    v1 = u + (dt / 2.0) * cfG.f; v1n = float(np.linalg.norm(v1))
    Sh = np.conj(np.fft.fft(v1 / v1n)) / np.sqrt(N)
    u, pp = qsG.step_fourier(g["sparse_state_prep"](Sh, cfG.nq), v1n, return_prob=True)
    u = u + (dt / 2.0) * cfG.f; cum += float(np.log10(max(pp, 1e-300)))
    if (step + 1) % every == 0:
        tt = (step + 1) * dt; Et.append((tt, 0.5 * h * float(np.sum(np.real(u) ** 2)))); cl.append((tt, cum))
uG_dop = g["run_dop853"](cfG, pG, pG.T_FINAL)
G = dict(T=pG.T_FINAL, nsteps=nsteps, L2_vs_DOP853_T50=g["rel_l2"](g["fields_real"](u, uG_dop), np.real(uG_dop)),
         cum_log10_P=cum, u_quantum_T50=[float(x) for x in np.real(g["align_phase"](u, uG_dop))],
         energy_t=Et, cum_logP=cl)
timing["Study G"] = round(time.time() - ts, 1)
json.dump(dict(meta=dict(date="2026-12-06", mode=MODE, notebook=os.path.basename(NB), notebook_sha256=sha(raw),
                         script_sha256=sha(open(os.path.abspath(__file__), "rb").read()),
                         slurm_job=os.environ.get("SLURM_JOB_ID", "local"), seconds=round(time.time() - t0, 1)),
               timing=timing, step_stats=stats, studyG=G), open(os.path.join(OUT, f"check_{MODE}.json"), "w"), indent=1)
print("done", MODE, round(time.time() - t0, 1), "s", json.dumps(stats), flush=True)
