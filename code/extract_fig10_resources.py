"""Write fig10_resources.csv for the resource figures (CX / depth per step and component shares, 1D and 2D, new Case A step)
from results/01_step_resources/newstep_resources.json (caseA_newstep_resources.py). Only validated rows
are present in that JSON (the script asserts the compiled-circuit check before recording a row).
Rows: dt = 0.02 (resource contract of the JSON); 1D additionally has dt = 0.001 validation rows, not used here.
Run: python extract_fig10_resources.py
"""
import csv, hashlib, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "results", "01_step_resources", "newstep_resources.json"))
OUT = os.path.join(HERE, "fig10_resources.csv")
R = json.load(open(SRC))
cols = ["dim", "n", "N", "variant", "joint_cx", "joint_depth", "joint_cx_depth", "prep_joint_cx", "prep_joint_depth",
        "mod_adv_cx", "mod_dif_cx", "mod_qft_cx", "mod_prep_cx", "mod_adv_depth", "mod_dif_depth", "mod_qft_depth",
        "mod_prep_depth", "joint_minus_modular_cx", "width", "measure", "check_max_abs_error"]
rows = []
for r in R["rows_1d"] + R["rows_2d"]:
    if abs(r["dt"] - 0.02) > 1e-12:
        continue
    m = r["modular"]; jp = r.get("joint_with_prep", {})
    rows.append([r["dim"], r["n"], r["N"], r["variant"], r["joint"]["cx"], r["joint"]["depth"], r["joint"]["cx_depth"],
                 jp.get("cx", ""), jp.get("depth", ""), m["advection"]["cx"], m["diffusion"]["cx"], m["qft"]["cx"],
                 m["preparation"]["cx"], m["advection"]["depth"], m["diffusion"]["depth"], m["qft"]["depth"],
                 m["preparation"]["depth"], r["joint_minus_modular_cx"], r["joint"]["width"], r["joint"]["measure"],
                 r["check_max_abs_error"]])
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(rows)
print(len(rows), "rows ->", OUT, "| source sha256", hashlib.sha256(open(SRC, "rb").read()).hexdigest()[:16])
