# Quantum simulation of variable-velocity transport: code, results and figures

Code and results for the manuscript "Efficient Quantum Simulation of Variable-Velocity Transport with Continuous Source
Injection" by M. M. H. Akash, T. Dev, N.-Q. Nguyen, Y. Chen, H. Wu, and K. Shoele.
Version of 26 December 2026, for forced advection-diffusion in one and two dimensions.

| Folder | Contents |
|---|---|
| `code/` | Python modules and run scripts, `slurm/` job files, `legacy/` the two June notebooks |
| `results/` | raw output of every study (JSON, CSV, logs) |
| `figures/` | one folder per figure: plotted numbers (`data/`), MATLAB script, final graphics (`out/`) |
| `previous_version_Aug2026/` | the code and results published here in August 2026 (one dimension, earlier circuits), unchanged |
| `MANIFEST.csv` | list of all files of the current version with size and sha256 |

Evidence categories: **1** matrix calculation; **2** compiled Qiskit circuit with exact statevector simulation;
**3** Qiskit Aer with a noise model. No quantum hardware was used.

## Where each figure and table comes from

| Paper | Figure folder | Results folder | Category |
|---|---|---|---|
| Fig. 1 | `Fig_circuit_step_1D` | circuit diagram | - |
| Fig. 2 | `Fig_circuit_advection` | circuit diagram | - |
| Fig. 3 | `Fig_circuit_2D` | circuit diagram | - |
| Fig. 4, Tables I, II, VI | `Fig_1D_validation` | `11_1d_current_circuit` | 2 |
| Fig. 5 | `Fig_1D_energy` | `11_1d_current_circuit` | 2 |
| Fig. 6, Table IV | `Fig_1D_postselection` | `11_1d_current_circuit`, `14_long_run_classical` | 2; classical reference |
| Fig. 7 | `Fig_2D_solution` | `13_solution_fields_2d` | 2 |
| Fig. 8 | `Fig_2D_accuracy_energy` | `04_trajectories_2d` | 2 |
| Fig. 9 | `Fig_2D_resolution` | `05_richardson_2d`, `06_vortex_accuracy` | 2 (b), 1 (a, c, d) |
| Fig. 10, Table VIII | `Fig_sampling_noise` | `09_shot_sampling`, `10_noise_models` | 2, 3 |
| Fig. 11, Table X | `Fig_cost_blocks` | `01_step_resources` | 2 |
| Fig. 12, Table V | `Fig_resources` | `01_step_resources`, `02_velocity_independence`, `03_routing_heavy_hex`, `08_steps_vs_N` | 2, 1 (d) |
| Fig. 13 | `Fig_A_validation_nq5` | `11_1d_current_circuit` | 2 |
| Fig. 14 | `Fig_1D_longhorizon_supp` | `11_1d_current_circuit`, `14_long_run_classical` | 2; classical reference |
| Table III | - | columns 3-5: `15_matrix_audit`; last two columns: `12_appendix_rerun/M` | 1 |
| Table VII, App. A (four-harmonic source) | - | `12_appendix_rerun` | 2 |
| Table IX | - | `12_appendix_rerun` | 2 |

## How to run

    pip install -r requirements.txt
    cd code
    python trotter_steps_vs_N.py 1d                    # matrix study
    python caseA_qtraj_2d.py --help                    # 2D circuit trajectories (long; use the job files in slurm/)
    python make_figure_data.py                         # rebuilds the plotted numbers from results/ and compares them
    python long_run_classical.py                       # steady state and classical field of the long 1D run
    python theory_cost_analysis.py --max-nq 8 --outdir OUT    # matrix audit of Table III (a few minutes)
    python ../figures/00_results/results_numbers.py    # recomputes the numbers quoted in the Results section

In the job files, replace `YOUR_QUEUE` and `/path/to/code` with your own values. Figures: in MATLAB, run
`figures/00_results/run_all.m`, or `make_figure.m` in one folder; then `python figures/00_results/make_previews.py` adds the
labels with LaTeX. The order is: study script -> `results/` -> `make_figure_data.py` -> `make_figure.m` -> `make_previews.py`.
The circuit figures 1-3 are drawings, not computed plots.

Windows: clone or unzip into a folder with a short path (for example `C:/QLT`), because some file paths are long.

## Names used in the code
- `caseA` / "Case A" is the method of the paper: centered finite-difference advection. `A_mux` is the multiplexed circuit
  of the paper. `A_orig`, "original" and "legacy" mean the earlier one-rotation-per-pair circuit. It has the same split
  map, it is kept only as an independent check, and it is not shown in the paper.
- `model_1d`, `split_map_1d`, `model_2d`: parameters and matrix form. `circuit_tools_2d`: shared circuit functions.
  `caseA_mux_2d`, `caseA_step_2d`, `caseA_1d_story`, `caseA_newstep_resources`: circuits of the paper.

## Notes on this version
- Shared modules were renamed, and private folder and computer names were replaced (`RUN_DIR`, `local`, `cluster-node`).
  No result value was changed. Some long result file and folder names were shortened; the logs show the original names.
- The sha256 values stored inside the result files identify the scripts at the time of each run, before the renaming.
  They therefore differ from the files in `code/`.
- `results/11_1d_current_circuit/legacy/` is the earlier circuit run on the same studies, for comparison.

## Citation

If you use this code or data, please cite the accompanying paper.
