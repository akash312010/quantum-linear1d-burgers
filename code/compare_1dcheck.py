"""Compare the 1D reruns (oned_current_circuit_check.py, MODE=legacy and MODE=new) with the stored 1D results.
6 Dec 2026. Runs on RCC after both reruns.
For every stored Excel file of Studies A, B, E, F (and the Study G sheets), each numeric column of each data sheet is
compared with the rerun: max |diff| and max |diff| / max|stored|. config/stamp sheets are skipped.
Both sides are read as CSV folders <file>_csv/<sheet>.csv (RCC has no openpyxl: the notebook's ExcelStore writes CSVs
there; the stored .xlsx files were converted to the same CSV layout before copying).
Usage: python compare_1dcheck.py STORED_DIR RUN_DIR_LEGACY RUN_DIR_NEW OUT_JSON
"""
import glob, json, os, sys
import numpy as np, pandas as pd

STORED, LEG, NEW, OUTJ = sys.argv[1:5]
FILES = ["StudyA_Validation/nq4/studyA_nq4.xlsx", "StudyA_Validation/nq5/studyA_nq5.xlsx",
         "StudyB_Convergence/nq4/studyB_nq4.xlsx", "StudyB_Convergence/nq5/studyB_nq5.xlsx",
         "StudyE_ViscositySweep/nq4/studyE_nq4.xlsx", "StudyF_EnergyBudget/nq4/studyF_nq4.xlsx"]
SKIP = {"config", "stamp"}


def compare_frames(a, b):
    out = {}
    for c in a.columns:
        if c not in b.columns or not np.issubdtype(a[c].dtype, np.number):
            continue
        x = a[c].to_numpy(float); y = b[c].to_numpy(float)
        if x.shape != y.shape:
            out[c] = dict(error=f"shape {x.shape} vs {y.shape}"); continue
        m = np.isfinite(x) & np.isfinite(y)
        if not m.any():
            continue
        d = float(np.max(np.abs(x[m] - y[m]))); s = float(np.max(np.abs(x[m]))) or 1.0
        out[c] = dict(max_abs=d, max_rel=d / s)
    return out


def run_dir(base):
    hits = glob.glob(os.path.join(base, "paper_results_run"))
    return hits[0] if hits else base


rep = {}
for mode, base in (("legacy", LEG), ("new", NEW)):
    rd = run_dir(base); rep[mode] = {}
    for f in FILES:
        sp, rp = [os.path.splitext(os.path.join(b, f))[0] + "_csv" for b in (STORED, rd)]
        if not os.path.isdir(rp):
            rep[mode][f] = "missing in rerun"; continue
        rep[mode][f] = {}
        for fn in sorted(os.listdir(sp)):
            sh = fn[:-4]
            if sh in SKIP or not os.path.exists(os.path.join(rp, fn)):
                continue
            rep[mode][f][sh] = compare_frames(pd.read_csv(os.path.join(sp, fn)), pd.read_csv(os.path.join(rp, fn)))
    # Study G from the JSON
    J = json.load(open(os.path.join(base, f"check_{mode}.json")))["studyG"]
    gp = os.path.join(STORED, "StudyG_LongHorizon/nq4/studyG_nq4_T50_csv")
    rd_ = lambda s: pd.read_csv(os.path.join(gp, s + ".csv"))
    sol, et, cl, sm = rd_("solution_T50"), rd_("energy_t"), rd_("cum_logP"), rd_("summary").iloc[0]
    uq = np.array(J["u_quantum_T50"]); E = np.array([e for _, e in J["energy_t"]]); C = np.array([c for _, c in J["cum_logP"]])
    rep[mode]["StudyG"] = dict(
        u_quantum_T50=dict(max_abs=float(np.max(np.abs(uq - sol["u_quantum"].to_numpy()))),
                           max_rel=float(np.max(np.abs(uq - sol["u_quantum"].to_numpy())) / np.max(np.abs(sol["u_quantum"])))),
        energy_t=dict(max_rel=float(np.max(np.abs(E - et["E"].to_numpy())) / np.max(np.abs(et["E"])))) if len(E) == len(et) else "length mismatch",
        cum_log10_P=dict(max_abs=float(np.max(np.abs(C - cl["cum_log10_P"].to_numpy())))) if len(C) == len(cl) else "length mismatch",
        L2_vs_DOP853_T50=dict(stored=float(sm["L2_vs_DOP853_T50"]), rerun=float(J["L2_vs_DOP853_T50"])),
        cum_log10_P_final=dict(stored=float(sm["cum_log10_P"]), rerun=float(J["cum_log10_P"])))
    try:
        rep[mode]["step_stats"] = json.load(open(os.path.join(base, f"check_{mode}.json")))["step_stats"]
    except Exception:
        pass

worst = {}
for mode in rep:
    w = 0.0
    for f, v in rep[mode].items():
        if not isinstance(v, dict):
            continue
        for sh, cols in v.items():
            if isinstance(cols, dict):
                for c, d in cols.items():
                    if isinstance(d, dict) and "max_rel" in d and sh != "audit_steps":
                        w = max(w, d["max_rel"])
    worst[mode] = w
rep["worst_max_rel_excluding_audit_steps"] = worst
json.dump(rep, open(OUTJ, "w"), indent=1)
print(json.dumps(worst))
for mode in ("legacy", "new"):
    for f, v in rep[mode].items():
        if isinstance(v, dict):
            for sh, cols in v.items():
                if isinstance(cols, dict):
                    top = max(((d.get("max_rel", 0) if isinstance(d, dict) else 0), c) for c, d in cols.items()) if cols else (0, "-")
                    print(f"{mode:6s} {f:45s} {sh:22s} worst rel {top[0]:.2e} ({top[1]})")
