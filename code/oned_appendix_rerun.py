"""Appendix rerun with the current circuit (1D, December 2026). Runs on RCC.

Part H  Studies A and B with the four-harmonic source (notebook forcing "multi_sine4"), n_q = 4 and 5.
        Evidence category 2: compiled current circuit (multiplexed advection, bit-factorized diffusion,
        one ancilla measured and reset), exact statevector, gate by gate.
Part R  Ancilla-dissipation remainder r_n = (1 - P_n) - dt * eps_bar / E_bar, n_q = 4, T = 1,
        dt = 0.004, 0.002, 0.001, 0.0005, from the notebook's Study F loop on the current circuit (category 2).
Part M  additional_validation.py, unchanged (category 1, matrices only): remainder, velocity robustness,
        preparation-threshold sweep, manufactured-solution convergence, structure checks.

How: the notebook's own cells (definitions + harness, Study A, Study B, Study F) are executed unchanged. The
solver's step_fourier is replaced by the compiled current circuit, exactly as in oned_current_circuit_check.py
(run RCC 13463732): input = Fourier coefficients prepared by the notebook's sparse_state_prep circuit, step =
caseA_newstep_resources.step_1d(...) compiled with NS.tr and simulated with NS.run_dynamic, output = ifft_o of
the accepted branch times the stored norm, success probability = squared norm of the accepted branch.
Every call is also compared with the notebook's original step_fourier on the same input; the largest
differences are recorded. Only base_params is wrapped: FORCING_NAME = "multi_sine4" for Part H, DT = dt for Part R.

Outputs in $OUT: H/, R/, M/ (notebook layout), appendix_rerun.json (all numbers, timing, step statistics),
compare_appendix.json (rerun against appendix_rerun_reference/stored_reference.json).

Usage: OUT=dir [SMOKE=1] python oned_appendix_rerun.py
SMOKE=1 shortens T to 0.01 (Part H) and 0.02 (Part R), skips Part M, and writes to $OUT/smoke; it is a code check only.
"""
import copy, hashlib, json, os, subprocess, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

SMOKE = os.environ.get("SMOKE", "0") == "1"
OUT = os.path.abspath(os.environ.get("OUT", os.path.join(HERE, "results_appendix_rerun_20261214")))
if SMOKE:
    OUT = os.path.join(OUT, "smoke")
NB = os.environ.get("NB", os.path.join(HERE, "legacy", "paper_results_RC_June10.ipynb"))
NB_SHA = "daf1cb4ccaf944e27f0fd9e38be943f95b2c855613ac56774dce25304499268a"     # same notebook as RCC 13463732
REF = os.path.join(HERE, "appendix_rerun_reference", "stored_reference.json")
CELL_KEYS = ["PAPER RUN HARNESS", "STUDY A — Validation", "STUDY B — Convergence", "STUDY F — Energy budget"]
DTS_R = (0.004, 0.002, 0.001, 0.0005)
sha = lambda b: hashlib.sha256(b).hexdigest()

raw = open(NB, "rb").read()
assert sha(raw) == NB_SHA, "notebook differs from the one used by RCC 13463732"
cells = ["".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
sel = {}
for key in CELL_KEYS:
    hit = [c for c in cells if key in c]
    assert len(hit) == 1, (key, len(hit)); sel[key] = hit[0]

os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
mod = types.ModuleType("paper_rerun"); sys.modules["paper_rerun"] = mod      # dataclasses need a registered module
ns = mod.__dict__
t0 = time.time()
exec(compile(sel["PAPER RUN HARNESS"], "paper_results_RC_June10.ipynb[definitions+harness]", "exec"), ns)

# ---------------- current circuit in place of the notebook's step (as in oned_current_circuit_check.py)
from qiskit.quantum_info import Statevector
import caseA_newstep_resources as NS
import caseA_1d_story as S1
import ibm_fake_device as IB
_orig = ns["ValidStrangSolver"].step_fourier
_cache = {}
stats = dict(calls=0, compared=0, max_abs_out_diff=0.0, max_abs_p_diff=0.0, max_reset_residue=0.0)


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
    v = np.conj(Statevector(prep_qc).data)                       # fft_o(v1/||v1||), as prepared by the notebook
    psi, res = NS.run_dynamic(t, NS.embed(v, n + 1), n)
    acc = psi[:N]; p = float(np.sum(np.abs(acc) ** 2)); out = NS.ifft_o(acc) * v_norm
    stats["calls"] += 1; stats["max_reset_residue"] = max(stats["max_reset_residue"], float(res))
    o2, p2 = _orig(self, prep_qc, v_norm, return_prob=True)
    stats["compared"] += 1
    stats["max_abs_out_diff"] = max(stats["max_abs_out_diff"], float(np.max(np.abs(out - o2))))
    stats["max_abs_p_diff"] = max(stats["max_abs_p_diff"], abs(p - p2))
    return (out, p) if return_prob else out


ns["ValidStrangSolver"].step_fourier = step_fourier_current
base_params = ns["base_params"]


def run_cell(key, root, **over):
    ns["RESULTS_ROOT"] = os.path.join(OUT, root); os.makedirs(ns["RESULTS_ROOT"], exist_ok=True)
    ns["base_params"] = lambda **o: base_params(**{**o, **over})
    ts = time.time(); exec(compile(sel[key], f"paper_results_RC_June10.ipynb[{key}]", "exec"), ns)
    ns["base_params"] = base_params
    return round(time.time() - ts, 1)


timing, res = {}, {}
# ---------------- Part H: four-harmonic source, Studies A and B
hT = dict(T_FINAL=0.01) if SMOKE else {}
timing["H_studyA"] = run_cell("STUDY A — Validation", "H", FORCING_NAME="multi_sine4", **hT)
res["A"] = {f"nq{int(m['nq'])}": {k: float(m[k]) for k in ("L2_vs_matched", "L2_vs_DOP853", "avg_P_DAD", "min_P_DAD")}
            for m in ns["ALL_A"]}
timing["H_studyB"] = run_cell("STUDY B — Convergence", "H", FORCING_NAME="multi_sine4", **hT)
B = {}
for df in ns["ALL_B"]:
    nq = f"nq{int(df['nq'].iloc[0])}"
    if "L2_err_richardson" in df:
        B.setdefault(nq, {})["richardson"] = [float(v) for v in df["L2_err_richardson"]]
    else:
        B.setdefault(nq, {}).update(dt=[float(v) for v in df["dt"]], L2_err=[float(v) for v in df["L2_err"]],
                                    order=[float(v) for v in df["order_obs"].iloc[1:]])
for v in B.values():
    r = v.get("richardson", []); v["richardson_ratio"] = [r[i] / r[i + 1] for i in range(len(r) - 1)]
res["B"] = B
print("Part H done", json.dumps(res["A"]), flush=True)

# ---------------- Part R: remainder of the ancilla-dissipation relation, current circuit
rows, prev = [], None
for dt in DTS_R:
    rT = dict(T_FINAL=0.02) if SMOKE else {}
    timing[f"R_dt{dt}"] = run_cell("STUDY F — Energy budget", os.path.join("R", f"dt{dt}"), DT=dt, **rT)
    lm, lp = np.asarray(ns["loss_meas"]), np.asarray(ns["loss_pred"])
    r = float(np.max(np.abs(lm - lp)))
    row = dict(dt=dt, steps=int(len(lm)), max_loss=float(lm.max()), max_abs_remainder=r, max_remainder_over_dt2=r / dt ** 2,
               order=(float(np.log(prev[1] / r) / np.log(prev[0] / dt)) if prev else None),
               correlation=float(np.corrcoef(lm, lp)[0, 1]) if len(lm) > 2 else None)
    rows.append(row); prev = (dt, r); print("Part R", json.dumps(row), flush=True)
res["R"] = rows

# ---------------- Part M: matrix studies, unchanged script (category 1)
if not SMOKE:
    ts = time.time()
    subprocess.run([sys.executable, os.path.join(HERE, "additional_validation.py"), "--outdir", os.path.join(OUT, "M")],
                   check=True)
    timing["M"] = round(time.time() - ts, 1)

meta = dict(date="2026-12-14", smoke=SMOKE, notebook=os.path.basename(NB), notebook_sha256=NB_SHA,
            script_sha256=sha(open(os.path.abspath(__file__), "rb").read()),
            matrix_script_sha256=sha(open(os.path.join(HERE, "additional_validation.py"), "rb").read()),
            slurm_job=os.environ.get("SLURM_JOB_ID", "local"), seconds=round(time.time() - t0, 1))
json.dump(dict(meta=meta, timing=timing, step_stats=stats, results=res), open(os.path.join(OUT, "appendix_rerun.json"), "w"), indent=1)

# ---------------- comparison with the stored June values
if not SMOKE:
    ref = json.load(open(REF)); cmp = {}
    rd = lambda a, b: abs(a - b) / abs(b)
    for nq in ("nq4", "nq5"):
        for k, v in res["A"][nq].items():
            cmp[f"A_{nq}_{k}"] = dict(rerun=v, stored=ref[f"A_{nq}"][k], rel_diff=rd(v, ref[f"A_{nq}"][k]))
        for k in ("L2_err", "richardson"):
            for i, (a, b) in enumerate(zip(res["B"][nq][k], ref[f"B_{nq}"][k])):
                cmp[f"B_{nq}_{k}_{i}"] = dict(rerun=a, stored=b, rel_diff=rd(a, b))
    for row, b in zip(res["R"], ref["remainder_matrix"]["max_abs_remainder"]):
        cmp[f"R_dt{row['dt']}"] = dict(rerun=row["max_abs_remainder"], stored_matrix=b, rel_diff=rd(row["max_abs_remainder"], b))
    worst = max(cmp.items(), key=lambda kv: kv[1]["rel_diff"])
    json.dump(dict(meta=meta, worst=dict(key=worst[0], **worst[1]), items=cmp), open(os.path.join(OUT, "compare_appendix.json"), "w"), indent=1)
    print("largest relative difference:", worst[0], worst[1], flush=True)
print("done", round(time.time() - t0, 1), "s", json.dumps(stats), flush=True)
