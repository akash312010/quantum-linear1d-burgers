"""Build the plotted numbers of every results figure (figures/<figure>/data/*.csv) from the files in results/.

No simulation is run. Only arithmetic on saved values is done, plus four quantities that follow from the configuration:
the t = 0 point of the 2D energy budgets, the sampled velocity fields, and the exact one-step output distribution.
  python make_figure_data.py            compare with the stored CSV files (nothing is written)
  python make_figure_data.py --write    write the CSV files
"""
import csv, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "figures")
import model_2d as C
import caseA_step_2d as S

OUT = {}                                       # "figure/file.csv" -> (header, rows)
R = lambda *p: os.path.join(RES, *p)
load = lambda *p: json.load(open(R(*p)))


def table(*p):
    with open(R(*p), newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def put(fig, name, header, rows):
    OUT[f"{fig}/{name}"] = (list(header), [list(r) for r in rows])


# ---------------------------------------------------------------- one dimension
def one_dimension():
    new = run = ("11_1d_current_circuit", "new")
    for nq in (4, 5):
        a = run + ("StudyA_Validation", f"nq{nq}", f"studyA_nq{nq}_csv"); b = run + ("StudyB_Convergence", f"nq{nq}", f"studyB_nq{nq}_csv")
        put("Fig_1D_validation", f"A_solution_nq{nq}.csv", *table(*a, "solution.csv"))
        put("Fig_1D_validation", f"A_metrics_nq{nq}.csv", *table(*a, "metrics.csv"))
        put("Fig_1D_validation", f"B_convergence_nq{nq}.csv", *table(*b, "convergence.csv"))
        put("Fig_1D_validation", f"B_richardson_nq{nq}.csv", *table(*b, "richardson.csv"))
    put("Fig_A_validation_nq5", "A_solution_nq5.csv", *OUT["Fig_1D_validation/A_solution_nq5.csv"])
    f = run + ("StudyF_EnergyBudget", "nq4", "studyF_nq4_csv")
    put("Fig_1D_energy", "F_energy_budget.csv", *table(*f, "energy_budget.csv"))
    h, rows = table(*f, "ancilla_dissipation.csv")
    put("Fig_1D_energy", "F_ancilla_dissipation.csv", h, rows)
    fig = "Fig_1D_postselection"
    put(fig, "F_psucc_per_step.csv", ["step", "P_succ"],
        [(int(r[h.index("step")]), 1.0 - float(r[h.index("loss_measured")])) for r in rows])
    put(fig, "E_nu_sweep.csv", *table(*run, "StudyE_ViscositySweep", "nq4", "studyE_nq4_csv", "nu_sweep.csv"))
    g = load(*new, "check_new.json")["studyG"]
    put(fig, "G_cum_log10P.csv", ["t", "cum_log10_P"], g["cum_logP"])
    put(fig, "G_energy.csv", ["t", "E"], g["energy_t"])
    put("Fig_1D_longhorizon_supp", "H_energy_T50.csv", ["t", "E"], g["energy_t"])
    cl = ("14_long_run_classical",)
    put(fig, "G_classical_approach.csv", *table(*cl, "approach.csv"))
    put(fig, "G_slowmode_summary.csv", *table(*cl, "summary.csv"))
    _, s = table(*cl, "solution_T50.csv"); s = np.array(s, float); uq = np.array(g["u_quantum_T50"])
    put(fig, "G_quantum_T50.csv", ["t", "rel_dist_to_steady", "L2_vs_DOP853"],
        [(50.0, np.linalg.norm(uq - s[:, 2]) / np.linalg.norm(s[:, 2]), g["L2_vs_DOP853_T50"])])
    put("Fig_1D_longhorizon_supp", "H_field_T50.csv", ["x", "u_quantum", "u_dop853", "u_steady"], zip(s[:, 0], uq, s[:, 1], s[:, 2]))


# ---------------------------------------------------------------- two dimensions
def t0_budget(N, velocity, forcing, nu):
    """Energy, injection and dissipation of the initial field (not stored in the trajectory files)."""
    S.set_velocity(velocity); forced = forcing != "none"
    C.FORCING = "cosy" if forcing == "cosy" else "sincos"; C.F_AMP = 0.5 if forced else 0.0; C.NU = nu
    u0, f, _, _ = C.grid_fields(N); uh = C.to_hat(u0.ravel(), N); fh = C.to_hat(f.ravel(), N) if forced else 0 * uh
    kx = C.kappa_signed(N); k2 = np.kron(kx ** 2, np.ones(N)) + np.kron(np.ones(N), kx ** 2)
    return (float(np.sum(abs(uh) ** 2) / (2 * N ** 2)), float(np.sum(np.real(np.conj(uh) * fh)) / N ** 2),
            float(nu * np.sum(k2 * abs(uh) ** 2) / N ** 2))


def trajectories():
    fig = "Fig_2D_accuracy_energy"
    for files, tag in (("caseA_qtraj_qiskit_A_mux_*_local.json", ""), ("caseA_qtraj_qiskit_A_mux_*_n5_*.json", "n32")):
        conv, clos = [], []
        for p in sorted(glob.glob(R("04_trajectories_2d", files))):
            d = json.load(open(p))
            for r in d["rows"]:
                N = 2 ** r["n"]; s = r["series"]
                row = [r["velocity"], r["forcing"], N, r["dt"], r["steps"], r["split_error_vs_caseA_semidiscrete"],
                       r.get("observed_order", ""), r["max_step_err_vs_matrix"], r["mean_P"], r["cx_per_step_compiled"]]
                conv.append(row if tag else row + [d["meta"]["sha256_caseA_qtraj_2d.py"][:8]])
                E0, I0, D0 = t0_budget(N, r["velocity"], r["forcing"], d["meta"]["nu"])
                E = np.r_[E0, s["E"]]; I = np.r_[I0, s["inj"]]; D = np.r_[D0, s["dis"]]; t = r["dt"] * np.arange(len(E))
                cum = E - E0 - np.r_[0, np.cumsum(r["dt"] * 0.5 * ((I - D)[1:] + (I - D)[:-1]))]     # trapezoid rule
                clos.append([r["velocity"], r["forcing"], N, r["dt"], cum[-1], cum[-1] / E0, E0])
                if not tag and (r["velocity"], r["forcing"], N, r["dt"]) == ("tg", "cosy", 16, 0.005):
                    put(fig, "fig3_series_tg_cosy_16_dt0.005.csv", ["t", "E", "injection", "dissipation", "closure_residual", "P_step"],
                        [[t[i], E[i], I[i], D[i], cum[i], s["P"][i - 1] if i else ""] for i in range(len(t))])
        h = ["velocity", "forcing", "N", "dt", "steps", "split_error", "observed_order"]
        put(fig, "traj_convergence_n32.csv" if tag else "fig3_convergence.csv",
            h + (["max_step_err_vs_matrix", "mean_P", "cx_per_step"] if tag
                 else ["max_accumulated_traj_discrepancy", "mean_P", "cx_per_step", "qtraj_sha8"]), conv)
        put(fig, "traj_closure_n32.csv" if tag else "fig3_energy_closure.csv",
            ["velocity", "forcing", "N", "dt", "residual_T", "residual_T_over_E0", "E0"], clos)


def solution_fields():
    for v in ("tg", "vortex"):
        z = np.load(glob.glob(R("13_solution_fields_2d", f"fields_{v}_cosy_n5_dt0.005_*.npz"))[0])
        X, Y = np.meshgrid(z["x"], z["y"], indexing="ij")
        cols = (X, Y, z["u0"], z["u_t1"], z["ref_t1"], z["u_t5"], z["ref_t5"], z["u_t5"] - z["ref_t5"])
        put("Fig_2D_solution", f"fields_{v}.csv", "x,y,u0,u_T1,ref_T1,u_T5,ref_T5,diff_T5".split(","), zip(*(a.T.ravel() for a in cols)))
        S.set_velocity(v); _, _, Ux, Uy = C.grid_fields(32)
        put("Fig_2D_solution", f"velocity_{v}.csv", ["x", "y", "Ux_minus_U0", "Uy"], zip(*(a.T.ravel() for a in (X, Y, Ux - C.U0, Uy))))


def resolution():
    fig = "Fig_2D_resolution"; sp, spl = [], []
    for name in ("nu0.008_cosy", "nu0.008_none", "nu0.002_cosy"):
        d = load("06_vortex_accuracy", f"caseA_vortex_{name}.json"); c = d["config"]
        for N, v in d["caseA"].items():
            sp.append([c["nu"], c["forcing"], int(N), v["space"]])
            spl += [[c["nu"], c["forcing"], int(N), r["dt"], r["split"], r["total"]] for r in v["runs"]]
    put(fig, "fig4_space_error.csv", ["nu", "forcing", "N", "space_error"], sp)
    put(fig, "fig4_split_total.csv", ["nu", "forcing", "N", "dt", "split_error", "total_error"], spl)
    N = 64; S.set_velocity("vortex"); _, _, Ux, Uy = C.grid_fields(N); k = C.kappa_signed(N); KX, KY = np.meshgrid(k, k, indexing="ij")
    om = np.real(np.fft.ifft2(1j * KX * np.fft.fft2(Uy) - 1j * KY * np.fft.fft2(Ux)))
    put(fig, "fig4_vortex_field64.csv", ["x", "y", "Ux", "Uy", "vorticity"],
        [[i / N, j / N, Ux[i, j], Uy[i, j], om[i, j]] for i in range(N) for j in range(N)])
    rows = []
    for p in sorted(glob.glob(R("05_richardson_2d", "caseA_qtraj_richardson_*_local.json"))):
        d = json.load(open(p))
        for r in d["rows"]:
            m = {x["dt"]: x["richardson_error"] for x in r["richardson"]}
            rows += [[d["meta"]["velocity"], d["args"]["forcing"], 2 ** r["n"], b["dt"], b["split_error"], m.get(b["dt"], ""), b["rel_vs_run_caseA"]]
                     for b in r["base"]]
    put(fig, "fig8_richardson.csv", ["velocity", "forcing", "N", "dt", "split_error", "richardson_error_from_dt_and_dt_half", "rel_vs_run_caseA"], rows)


# ---------------------------------------------------------------- circuit resources
def resources():
    fig = "Fig_resources"; keys = ["cx", "depth", "cx_depth"]; res, cost = [], []
    d = load("01_step_resources", "newstep_resources.json")
    for r in d["rows_1d"] + d["rows_2d"]:
        if abs(r["dt"] - 0.02) > 1e-12: continue
        J, M, P = r["joint"], r["modular"], r.get("joint_with_prep", {}); parts = ("advection", "diffusion", "qft", "preparation")
        res.append([r["dim"], r["n"], r["N"], r["variant"], J["cx"], J["depth"], J["cx_depth"], P.get("cx", ""), P.get("depth", ""),
                    *(M[k]["cx"] for k in parts), *(M[k]["depth"] for k in parts), r["joint_minus_modular_cx"], J["width"], J["measure"],
                    r["check_max_abs_error"]])
        if r["variant"] == "new":
            a, b, q = (M[k]["cx"] for k in parts[:3]); t = a + b + q
            cost.append([r["dim"], r["n"], r["N"], a, b, q, M["preparation"]["cx"], t, *(round(100 * v / t, 3) for v in (a, b, q)), J["cx"]])
    cols = ["dim", "n", "N", "variant", "joint_cx", "joint_depth", "joint_cx_depth", "prep_joint_cx", "prep_joint_depth", "mod_adv_cx", "mod_dif_cx",
            "mod_qft_cx", "mod_prep_cx", "mod_adv_depth", "mod_dif_depth", "mod_qft_depth", "mod_prep_depth", "joint_minus_modular_cx", "width",
            "measure", "check_max_abs_error"]
    put(fig, "fig10_resources.csv", cols, res)
    put("Fig_cost_blocks", "cost_blocks.csv", ["dim", "n", "N", "advection_cx", "diffusion_cx", "qft_cx", "prep_cx", "sum_three_blocks",
                                              "advection_pct", "diffusion_pct", "qft_pct", "whole_step_cx"], cost)
    rows = [[r["dim"], r["n"], 2 ** r["n"], r["velocity"], *(r["joint"][k] for k in keys), r["joint"]["oneq"], r["check_max_abs_error"]]
            for r in load("02_velocity_independence", "velocity_independence.json")["rows"]]
    put(fig, "velocity_resources.csv", ["dim", "n", "N", "velocity", "cx", "depth", "cx_depth", "oneq", "check_max_abs_error"], rows)
    rows = []
    for name, dim in (("1d", 1), ("2d", 2), ("2d128only", 2)):
        for r in load("08_steps_vs_N", f"trotter_steps_vs_N_{name}.json")[f"d{dim}"]["rows"]:
            rows += [[dim, r["N"], float(eps), s["K"], s["err_at_K"], r["C"]] for eps, s in r["steps"].items()]
    put(fig, "trotter_K_vs_N.csv", ["dim", "N", "eps", "K", "err_at_K", "C"], rows)
    rows = []
    for p in sorted(glob.glob(R("03_routing_heavy_hex", "routed_*.json"))):
        for r in json.load(open(p))["rows"]:
            if r.get("variant", "new") != "new": continue
            q = [x["twoq"] for x in r["heavyhex_cx"]]; z = [x["depth"] for x in r["heavyhex_cx"]]; nat = r.get("fez_native", {})
            rows.append([r["dim"], r["n"], 2 ** r["n"], r.get("velocity", "sine" if r["dim"] == 1 else "tg"), r["all_to_all"]["cx"], r["all_to_all"]["depth"],
                         min(q), np.mean(q), max(q), min(z), np.mean(z), max(z), nat.get("twoq", ""), nat.get("depth", "")])
    put(fig, "routed.csv", ["dim", "n", "N", "velocity", "a2a_cx", "a2a_depth", "hh_cx_min", "hh_cx_mean", "hh_cx_max", "hh_depth_min",
                            "hh_depth_mean", "hh_depth_max", "native_2q", "native_depth"], rows)


# ---------------------------------------------------------------- finite shots and noise models
def histogram(counts):
    """Distribution of the data register among the shots in which every diffusion outcome is 0."""
    h = np.zeros(16)
    for k, c in counts.items():
        data, flags = k.split()
        if set(flags) == {"0"}: h[int(data, 2)] += c
    return h / h.sum()


def sampling_and_noise():
    fig = "Fig_sampling_noise"; a, b = [], []
    for r in load("09_shot_sampling", "shot_sampling_2d_local.json")["rows"]:
        h = [r["velocity"], r["grid"], r["sampling_circuit_cx"]]; u = r["tvd_uniform_baseline"]
        a += [h + [x["shots"], x["tvd_mean"], x["tvd_std"], x["bound"], u] for x in r["ideal"]]
        b += [h + [x["p2"], x["tvd_mean"], x["tvd_std"], u] for x in r["noisy"]]
    put(fig, "fig9_shots_ideal.csv", ["velocity", "grid", "prep_cx", "shots", "tvd_mean", "tvd_std", "bound", "tvd_uniform"], a)
    put(fig, "fig9_shots_noise.csv", ["velocity", "grid", "prep_cx", "p2", "tvd_mean", "tvd_std", "tvd_uniform"], b)
    z = load("10_noise_models", "r4_caseA_structured_run_R4A_13442464.json"); met, his = [], []
    S.set_velocity("tg"); C.FORCING = "cosy"; C.F_AMP = 0.5; C.NU = 0.008
    v = np.zeros(16, complex); v[[0, 1, 4, 5]] = 0.5                       # (|0,0> + |1,0> + |0,1> + |1,1>) / 2
    out = S.reference_step(2, 0.02, v); pos = C.from_hat(out, 4).ravel(); norm = lambda w: abs(w) ** 2 / np.sum(abs(w) ** 2)
    target = {"fourier": norm(out), "position": norm(pos)}
    for r in z["rows"]:
        name = r["backend"].replace("Fake", ""); nz = r.get("noisy") or {}; tv = "tvd_conditional_on_acceptance"
        met.append([name, r["variant"], r["basis"], r["full"]["two_qubit"], r["full"]["esp"], nz.get(tv, ""), nz.get("acceptance", ""), r["ideal"][tv],
                    r["tvd_ideal_vs_uniform"]])
        if r["variant"] != "A_mux": continue
        t, hi, hn = target[r["basis"]], histogram(r["ideal"]["raw_counts"]), histogram(r["noisy"]["raw_counts"])
        assert abs(0.5 * np.abs(hi - t).sum() - r["ideal"][tv]) < 1e-9     # the stored distance is reproduced
        his += [[name, r["basis"], j, t[j], hi[j], hn[j]] for j in range(16)]
    put(fig, "caseA_noise_metrics.csv", ["backend", "variant", "basis", "two_qubit", "esp_proxy", "tvd_noisy", "acceptance_noisy", "tvd_ideal_aer",
                                        "tvd_target_vs_uniform"], met)
    put(fig, "caseA_noise_histograms.csv", ["backend", "basis", "outcome_index", "p_exact", "p_ideal_aer", "p_noisy"], his)
    e = [x for x in z["exact_checks"] if x["variant"] == "A_mux"][0]; f = [r for r in z["rows"] if r["variant"] == "A_mux"][0]["full"]
    put(fig, "noise_reference.csv", ["dt", "P_ref", "shots", "max_component_error", "ancilla_residue", "success_probability_error", "depth_full",
                                    "measure", "reset"],
        [(z["dt"], z["P_ref"], z["args"]["shots"], e["max_component_error"], e["ancilla_residue"], e["success_probability_error"], f["depth"],
          f["measure"], f["reset"])])


def largest_difference(new, old):
    """Largest relative difference of two tables; infinite if their layout or text differs."""
    if len(new) != len(old) or any(len(a) != len(b) for a, b in zip(new, old)): return np.inf
    worst = 0.0; scale = {}
    num = lambda x: None if str(x) == "" else float(x)
    for j in range(len(new[0])):
        try: col = [(num(a[j]), num(b[j])) for a, b in zip(new, old)]
        except ValueError:
            if any(str(a[j]) != str(b[j]) for a, b in zip(new, old)): return np.inf
            continue
        if any((a is None) != (b is None) for a, b in col): return np.inf
        col = [c for c in col if c[0] is not None and np.isfinite(c[1])]
        s = max([abs(b) for _, b in col] + [1e-300]); worst = max([worst] + [abs(a - b) / s for a, b in col])
    return worst


def main():
    for f in (one_dimension, trajectories, solution_fields, resolution, resources, sampling_and_noise): f()
    write = "--write" in sys.argv; bad = []
    for k, (h, rows) in sorted(OUT.items()):
        fig, name = k.split("/"); p = os.path.join(FIG, fig, "data", name)
        with open(p, newline="", encoding="utf-8") as fh: old = list(csv.reader(fh))
        d = largest_difference(rows, old[1:]); same = h == old[0] and d < 1e-9
        print(f"{k:62s} rows {len(rows):5d}  largest difference {d:.1e}  {'OK' if same else 'DIFFERENT'}")
        if not same: bad.append(k)
        if write:
            with open(p, "w", newline="") as fh: w = csv.writer(fh); w.writerow(h); w.writerows(rows)
    stored = {os.path.relpath(p, FIG).replace(os.sep, "/").replace("/data/", "/") for p in glob.glob(os.path.join(FIG, "Fig_*", "data", "*.csv"))}
    print(len(OUT), "tables;", len(bad), "different; stored but not built here:", sorted(stored - set(OUT)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
