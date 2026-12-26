"""Time steps needed for a fixed temporal error vs grid size N, Case A (evidence category 1, matrix).
Answers the question "how does the number of Trotter steps scale with N for a fixed error". 6 Dec 2026.

Error = relative 2-norm difference at T between the Case A Strang split map (the circuit's map: exact spectral
half-damping around the even/odd centred-FD rotation product) and its OWN semidiscrete flow (expm / DOP853), i.e.
the temporal (splitting) error only; spatial error is a separate quantity and is not included.
  1D: split_map_1d.caseA / caseA_exact (U = 1 + 0.3 sin 2 pi x, nu = 0.008, f = 0.5 sin 2 pi x, Gaussian IC, T = 1),
      N = 16..512, dt = 2e-3 .. 1.25e-4.
  2D: model_2d.run_caseA / exact_caseA (Taylor-Green, f = 0.5 sin 2 pi x cos 2 pi y, nu = 0.008, T = model_2d.T_END = 1), N = 16..64 (128 optional),
      dt = 0.01 .. 0.00125.
For each N: C(N) = e / dt^2 from the finest dt pair (asymptotic check: ratio e(2dt)/e(dt) close to 4), the steps
K(eps) = ceil(T / sqrt(eps / C)) for eps = 1e-2, 1e-3, 1e-4, and a DIRECT check: run the map with K(eps) steps and
with 0.9 K(eps) steps and report both errors. Fit K ~ N^p over the grids.
Output: results_newstep_20261203/trotter_steps_vs_N.json
"""
import json, os, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
sha = lambda b: hashlib.sha256(b).hexdigest()
EPS = [1e-2, 1e-3, 1e-4]


def study(name, Ns, dts, T, run, exact):
    rows = []
    for N in Ns:
        ts = time.time(); ue = exact(N); errs = {}
        for dt in dts:
            errs[dt] = rel(run(N, dt), ue)
        d1, d2 = sorted(dts)[:2]                                   # finest pair
        C = errs[d1] / d1 ** 2; ratio = errs[d2] / errs[d1]
        need = {}
        for eps in EPS:
            K = int(np.ceil(T / np.sqrt(eps / C)))
            if K * 1.0 > 40000:
                need[str(eps)] = dict(K=K, checked=False); continue
            eK = rel(run(N, T / K), ue); K9 = max(1, int(0.9 * K)); e9 = rel(run(N, T / K9), ue)
            need[str(eps)] = dict(K=K, err_at_K=eK, K_90=K9, err_at_K90=e9, checked=True)
        rows.append(dict(N=N, errors={str(k): v for k, v in errs.items()}, C=C, ratio_finest=ratio, steps=need,
                         seconds=round(time.time() - ts, 1)))
        print(name, N, "C=%.3g ratio=%.2f" % (C, ratio), {k: v["K"] for k, v in need.items()}, rows[-1]["seconds"], "s", flush=True)
    fits = {}
    for eps in EPS:
        x = np.log([r["N"] for r in rows]); y = np.log([r["steps"][str(eps)]["K"] for r in rows])
        fits[str(eps)] = float(np.polyfit(x, y, 1)[0])
    return dict(rows=rows, fit_exponent_K_vs_N=fits)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    t0 = time.time(); rep = dict(meta=dict(date="2026-12-06", category="1 (matrix)", eps=EPS))
    if which in ("1d", "both"):
        import split_map_1d as F1, model_1d as B
        rep["d1"] = study("1D", [16, 32, 64, 128, 256, 512], [2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4], B.T_END,
                          F1.caseA, F1.caseA_exact)
        rep["meta"]["T_1d"] = B.T_END
    if which in ("2d", "both", "2d128", "2d128only"):
        import model_2d as C2
        Ns = [128] if which == "2d128only" else [16, 32, 64] + ([128] if which == "2d128" else [])
        rep["d2"] = study("2D", Ns, [0.01, 0.005, 0.0025, 0.00125], C2.T_END, C2.run_caseA, C2.exact_caseA)
        rep["meta"]["T_2d"] = C2.T_END
    rep["meta"]["source_sha256"] = {f: sha(open(os.path.join(HERE, f), "rb").read()) for f in
                                    ("trotter_steps_vs_N.py", "split_map_1d.py", "model_2d.py", "model_1d.py")}
    rep["meta"]["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(HERE, "results_newstep_20261203"), exist_ok=True)
    out = os.path.join(HERE, "results_newstep_20261203", f"trotter_steps_vs_N_{which}.json")
    json.dump(rep, open(out, "w"), indent=1); print("done", rep["meta"]["seconds"])
