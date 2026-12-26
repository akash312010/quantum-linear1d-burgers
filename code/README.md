# Code

| Study (folder in `results/`) | Script | Job file |
|---|---|---|
| 01 step resources | `caseA_newstep_resources.py`, `caseA_1d_diffusion_crossover.py`, `extract_fig10_resources.py` | run locally |
| 02 velocity independence | `caseA_velocity_independence.py` | `rcc_velindep_20261206.sbatch` |
| 03 routing | `caseA_routed_resources.py`, `caseA_routed_general_velocity.py` | `rcc_routed_20261206.sbatch`, `rcc_f2_routedgen_20261206.sbatch` |
| 04 2D trajectories | `caseA_qtraj_2d.py` | `rcc_qtraj32v_20261206.sbatch` |
| 05 Richardson | `caseA_qtraj_richardson.py` | run locally |
| 06 vortex accuracy | `caseA_velocity_general.py` | run locally |
| 08 steps versus N | `trotter_steps_vs_N.py` | `rcc_trotter_20261206.sbatch` |
| 09 shot sampling | `shot_sampling_2d.py` | run locally |
| 10 noise models | `r4_caseA_structured.py` (helpers: `r4_ibmfake_structured.py`, `ibm_fake_device.py`) | `rcc_r4A_qtrajA.sbatch` |
| 11 1D studies | `oned_current_circuit_check.py` (runs `legacy/paper_results_RC_June10.ipynb` with the circuit of the paper) | `oned_studies.sbatch` |
| 12 appendix | `oned_appendix_rerun.py`, `additional_validation.py` | `rcc_appendix_rerun_20261214.sbatch` |
| 13 2D solution fields | `caseA_qtraj_2d_fields.py` | `rcc_qtraj_fields_20261215.sbatch` |
| 14 classical long run | `long_run_classical.py` (recomputes the stored June tables) | run locally |
| 15 matrix audit | `theory_cost_analysis.py` | run locally |

`make_figure_data.py` builds the plotted numbers of all results figures from `results/`. `compare_1dcheck.py` compared the 1D
runs with the June 2026 tables; those tables are in `../previous_version_Aug2026/results/` (its output: `results/11.../compare_1d.json`).
`qtraj32v` is the job file of the 32x32 vortex runs; the other 32x32 runs used the same command with their own `CFG` line.

There is no folder 07. `bitfactor_diffusion.py` checks the factorized damping law by itself.
Run the scripts from this folder. They import each other and read `legacy/` by relative path.
