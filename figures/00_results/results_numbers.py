"""Every number quoted in the Results section, recomputed from the saved data (no new simulation).
Reads only <figure folder>/data/*.csv and the 2D trajectory JSON files in results/04_trajectories_2d.
Only the current circuit is used: variant 'new' (resources) and 'A_mux' (noise); other variants are ignored.
Writes results_numbers.json next to this script. Run: python results_numbers.py
"""
import csv, glob, json, math, os
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); F = os.path.normpath(os.path.join(H, ".."))
ROOT = os.path.normpath(os.path.join(F, "..", ".."))
R = lambda fig, f: list(csv.DictReader(open(os.path.join(F, fig, "data", f))))
fl = lambda x: float(x) if x not in ("", None) else float("nan")
OUT = {}


def put(k, v): OUT[k] = v; print(f"{k:55s} {v}")


# ------------------------------------------------------------------ 1D (current circuit rerun)
for nq in (4, 5):
    m = R("Fig_1D_validation", f"A_metrics_nq{nq}.csv")[0]
    put(f"1D.A.nq{nq}.L2_vs_matched", fl(m["L2_vs_matched"])); put(f"1D.A.nq{nq}.L2_vs_DOP853", fl(m["L2_vs_DOP853"]))
    c = R("Fig_1D_validation", f"B_convergence_nq{nq}.csv"); r = R("Fig_1D_validation", f"B_richardson_nq{nq}.csv")
    put(f"1D.B.nq{nq}.L2", [fl(x["L2_err"]) for x in c]); put(f"1D.B.nq{nq}.order", [fl(x["order_obs"]) for x in c[1:]])
    e = [fl(x["L2_err_richardson"]) for x in r]; put(f"1D.B.nq{nq}.richardson", e)
    put(f"1D.B.nq{nq}.richardson_ratio", [e[i] / e[i + 1] for i in range(len(e) - 1)])
eb = R("Fig_1D_energy", "F_energy_budget.csv")
res = np.array([fl(x["residual"]) for x in eb]); put("1D.F.max_abs_budget_residual", float(np.max(np.abs(res))))
put("1D.F.max_abs_budget_residual_after_step0", float(np.max(np.abs(res[1:]))))
put("1D.F.max_abs_dissipation", float(max(abs(fl(x["dissipation"])) for x in eb)))
ad = R("Fig_1D_energy", "F_ancilla_dissipation.csv")
lm = np.array([fl(x["loss_measured"]) for x in ad]); lp = np.array([fl(x["loss_predicted"]) for x in ad])
put("1D.F.steps", len(lm)); put("1D.F.one_minus_corr", float(1 - np.corrcoef(lm, lp)[0, 1]))
put("1D.F.max_rel_loss_mismatch", float(np.max(np.abs(lm - lp) / lm)))
put("1D.F.Psucc_min_max", [float(1 - lm.max()), float(1 - lm.min())])
for x in R("Fig_1D_postselection", "E_nu_sweep.csv"):
    put(f"1D.E.nu{x['nu']}", dict(L2=fl(x["L2_vs_DOP853"]), Pbar=fl(x["avg_P_DAD"]), Pmin=fl(x["min_P_DAD"]),
                                 Ptot=fl(x["P_total_T1"]), RUS=fl(x["RUS_calls_per_step"])))
g = R("Fig_1D_postselection", "G_quantum_T50.csv")[0]
put("1D.G.L2_vs_DOP853_T50", fl(g["L2_vs_DOP853"])); put("1D.G.rel_dist_steady", fl(g["rel_dist_to_steady"]))
cl = R("Fig_1D_postselection", "G_cum_log10P.csv"); put("1D.G.P_total", 10 ** fl(cl[-1]["cum_log10_P"]))
put("1D.G.no_retry_repetitions", 10 ** (-fl(cl[-1]["cum_log10_P"])))

# ------------------------------------------------------------------ 2D trajectories (category 2)
TRAJ_DIRS = [os.path.join(F, "..", "results", "04_trajectories_2d")]
J = next((j for j in (sorted(glob.glob(os.path.join(d, "caseA_qtraj_qiskit_A_mux_*.json"))) for d in TRAJ_DIRS) if j), [])
assert J, "2D trajectory JSON files not found"
rows = [r for f in J for r in json.load(open(f))["rows"]]
put("2D.traj.n_runs", len(rows)); put("2D.traj.grids", sorted({r["grid"] for r in rows}))
put("2D.traj.max_abs_vs_matrix_trajectory", max(r["max_abs_vs_run_caseA"] for r in rows))
put("2D.traj.max_rel_vs_matrix_trajectory_32", max(r.get("rel_vs_run_caseA", 0) for r in rows))
put("2D.traj.max_step_err_vs_matrix", max(r.get("max_step_err_vs_matrix", 0) for r in rows))
put("2D.traj.max_anc_residue", max(max(abs(a) for a in r["series"]["anc_residue"]) for r in rows if "series" in r))
put("2D.traj.mean_P_range", [min(r["mean_P"] for r in rows), max(r["mean_P"] for r in rows)])
# log_total_P is a natural logarithm (caseA_qtraj_2d.py: logP += np.log(P)); 14 Dec 2026 fix: was 10 **
put("2D.traj.total_P_range_T5", [math.exp(min(r["log_total_P"] for r in rows)), math.exp(max(r["log_total_P"] for r in rows))])
put("2D.traj.total_P_product_check", max(abs(math.prod(r["series"]["P"]) - math.exp(r["log_total_P"])) for r in rows))
cv = R("Fig_2D_accuracy_energy", "fig3_convergence.csv") + R("Fig_2D_accuracy_energy", "traj_convergence_n32.csv")
orders = []
for key in sorted({(x["velocity"], x["forcing"], x["N"]) for x in cv}):
    s = sorted([x for x in cv if (x["velocity"], x["forcing"], x["N"]) == key], key=lambda x: -fl(x["dt"]))
    o = [math.log2(fl(s[i]["split_error"]) / fl(s[i + 1]["split_error"])) for i in range(len(s) - 1)]
    orders += o; put(f"2D.order.{'.'.join(key)}", [round(v, 4) for v in o])
put("2D.order.range", [min(orders), max(orders)])
put("2D.split_error.range", [min(fl(x["split_error"]) for x in cv), max(fl(x["split_error"]) for x in cv)])
ec = R("Fig_2D_accuracy_energy", "fig3_energy_closure.csv") + R("Fig_2D_accuracy_energy", "traj_closure_n32.csv")
eo = []
for key in sorted({(x["velocity"], x["forcing"], x["N"]) for x in ec}):
    s = sorted([x for x in ec if (x["velocity"], x["forcing"], x["N"]) == key], key=lambda x: -fl(x["dt"]))
    v = [abs(fl(x["residual_T_over_E0"])) for x in s]
    if min(v) == 0: continue
    o = [math.log2(v[i] / v[i + 1]) for i in range(len(v) - 1)]; eo += o
    put(f"2D.energy_resid.{'.'.join(key)}", dict(max=max(v), min=min(v), order=[round(a, 3) for a in o]))
put("2D.energy_resid.order_range", [min(eo), max(eo)])
put("2D.energy_resid.max_over_E0", max(abs(fl(x["residual_T_over_E0"])) for x in ec))
rr = R("Fig_2D_resolution", "fig8_richardson.csv"); ro = []
for key in sorted({(x["velocity"], x["forcing"], x["N"]) for x in rr}):
    s = sorted([x for x in rr if (x["velocity"], x["forcing"], x["N"]) == key and x["richardson_error_from_dt_and_dt_half"] != ""],
               key=lambda x: -fl(x["dt"]))
    v = [fl(x["richardson_error_from_dt_and_dt_half"]) for x in s]
    o = [math.log2(v[i] / v[i + 1]) for i in range(len(v) - 1)]; ro += o
    put(f"2D.richardson.{'.'.join(key)}", dict(err=v, order=[round(a, 4) for a in o]))
put("2D.richardson.order_range", [min(ro), max(ro)])
put("2D.richardson.err_range", [min(fl(x["richardson_error_from_dt_and_dt_half"]) for x in rr if x["richardson_error_from_dt_and_dt_half"] != ""),
                                max(fl(x["richardson_error_from_dt_and_dt_half"]) for x in rr if x["richardson_error_from_dt_and_dt_half"] != "")])
sp = R("Fig_2D_resolution", "fig4_space_error.csv")
for key in sorted({(x["nu"], x["forcing"]) for x in sp}):
    s = sorted([x for x in sp if (x["nu"], x["forcing"]) == key], key=lambda x: fl(x["N"]))
    put(f"2D.space.nu{key[0]}.{key[1]}", dict(N=[int(fl(x["N"])) for x in s], err=[fl(x["space_error"]) for x in s],
                                             order=[round(math.log2(fl(s[i]["space_error"]) / fl(s[i + 1]["space_error"])), 3) for i in range(len(s) - 1)]))
st = R("Fig_2D_resolution", "fig4_split_total.csv")
for x in st:
    if abs(fl(x["nu"]) - 0.008) < 1e-12 and x["forcing"] == "cosy":
        put(f"2D.split_total.dt{x['dt']}.N{x['N']}", [fl(x["split_error"]), fl(x["total_error"])])
tk = R("Fig_resources", "trotter_K_vs_N.csv")
for dim in ("1", "2"):
    for eps in sorted({x["eps"] for x in tk}):
        s = sorted({(int(fl(x["N"])), int(fl(x["K"]))) for x in tk if x["dim"] == dim and x["eps"] == eps})
        N_, K_ = np.log([a for a, b in s]), np.log([b for a, b in s])
        put(f"2D.K.dim{dim}.eps{eps}", dict(N=[a for a, b in s], K=[b for a, b in s], slope=round(float(np.polyfit(N_, K_, 1)[0]), 3)))
    C = sorted({(int(fl(x["N"])), fl(x["C"])) for x in tk if x["dim"] == dim}); put(f"2D.K.dim{dim}.C_over_N", [round(c / n, 3) for n, c in C])

# ------------------------------------------------------------------ resources (category 2; variant 'new' only)
rs = [x for x in R("Fig_resources", "fig10_resources.csv") if x["variant"] == "new"]
for x in rs:
    n, N, d = int(x["n"]), int(x["N"]), int(x["dim"])
    put(f"res.dim{d}.n{n}", dict(cx=int(x["joint_cx"]), depth=int(x["joint_depth"]), width=int(x["width"]),
                                  adv=int(x["mod_adv_cx"]), dif=int(x["mod_dif_cx"]), qft=int(x["mod_qft_cx"]), prep=int(x["mod_prep_cx"]),
                                  adv_share=round(int(x["mod_adv_cx"]) / sum(int(x[k]) for k in ("mod_adv_cx", "mod_dif_cx", "mod_qft_cx", "mod_prep_cx")), 3),
                                  check=fl(x["check_max_abs_error"])))
put("res.max_check_error", max(fl(x["check_max_abs_error"]) for x in rs))
vr = R("Fig_resources", "velocity_resources.csv")
for d in ("1", "2"):
    for n in sorted({x["n"] for x in vr if x["dim"] == d}, key=int):
        s = [x for x in vr if x["dim"] == d and x["n"] == n]
        put(f"vel.dim{d}.n{n}", {x["velocity"]: (int(x["cx"]), int(x["depth"])) for x in s})
put("vel.max_check_error", max(fl(x["check_max_abs_error"]) for x in vr))
rt = R("Fig_resources", "routed.csv")
for x in rt:
    put(f"route.dim{x['dim']}.n{x['n']}.{x['velocity']}", dict(a2a=int(fl(x["a2a_cx"])), hh=round(fl(x["hh_cx_mean"]), 1),
                                                              ratio=round(fl(x["hh_cx_mean"]) / fl(x["a2a_cx"]), 3), native=x["native_2q"]))

# ------------------------------------------------------------------ sampling and noise
for x in R("Fig_sampling_noise", "fig9_shots_ideal.csv"):
    put(f"shots.{x['velocity']}.{x['grid']}.Ns{x['shots']}", dict(tvd=fl(x["tvd_mean"]), sd=fl(x["tvd_std"]), bound=fl(x["bound"]), uniform=fl(x["tvd_uniform"])))
for x in R("Fig_sampling_noise", "fig9_shots_noise.csv"):
    put(f"noise_dep.{x['velocity']}.{x['grid']}.p2{x['p2']}", dict(tvd=fl(x["tvd_mean"]), sd=fl(x["tvd_std"]), uniform=fl(x["tvd_uniform"]), prep_cx=x["prep_cx"]))
for x in R("Fig_sampling_noise", "caseA_noise_metrics.csv"):
    if x["variant"] != "A_mux": continue
    put(f"ibm.{x['backend']}.{x['basis']}", dict(two_q=int(x["two_qubit"]), esp=fl(x["esp_proxy"]), tvd=fl(x["tvd_noisy"]),
                                                acc=fl(x["acceptance_noisy"]), tvd_ideal=fl(x["tvd_ideal_aer"]), tvd_uniform=fl(x["tvd_target_vs_uniform"])))
json.dump(OUT, open(os.path.join(H, "results_numbers.json"), "w"), indent=1)
