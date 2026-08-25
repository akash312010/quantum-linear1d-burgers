# Quantum 1D Linear Advection-Diffusion (Burgers) - Code & Results

Code and results accompanying the manuscript by M. M. H. Akash, K. Shoele, and
N.-Q. Nguyen, submitted to Physical Review A.

## Repository layout

```
source/
    Quantum_Burgers_1D.ipynb          Main notebook: quantum algorithm implementation,
                                       state preparation, DAD/Fourier time-stepping,
                                       and Studies A-G driver cells.
    execute_notebook_cells.py         Headless notebook-cell executor used by the
                                       HPC batch jobs (run_all_studies_ag_hpc_v2.slurm).
    pra_additional_validation.py      Study I: additional validation runs.
    pra_theory_cost_analysis.py       Study H: theoretical circuit-cost scaling analysis.
    build_paper_ready_results.py      Collates Studies A-I into the final paper-ready
                                       export (tables/figures as used in the manuscript).
    requirements_reproducibility.txt  Pinned package versions used to produce the
                                       results in the paper.

slurm/
    run_all_studies_ag_hpc_v2.slurm       Runs Studies A-G (validation, convergence,
                                           shots/noise, circuit cost, viscosity sweep,
                                           energy budget, long-horizon).
    run_fullsuite_h_hpc.slurm             Runs Study H (theory cost analysis).
    run_additional_validation_hpc.slurm   Runs Study I (additional validation).
    run_paper_ready_export_hpc.slurm      Collates A-G and H-I outputs into the final
                                           paper-ready export.

    These scripts were run on the authors' institutional SLURM cluster and contain
    placeholder paths (marked "EDIT ME" / wrapped in ${VAR:-default}) in place of the
    original institution-specific paths. Set PYTHON_EXE and SCRATCH_ROOT (and, for
    run_paper_ready_export_hpc.slurm, AG_JOB_ID) to match your own environment before
    submitting, or simply run the underlying Python scripts directly (see below).

results/
    Studies_A_G/    Per-study output folders (StudyA_Validation ... StudyG_LongHorizon):
                     summary spreadsheets, CSVs, and figures for each study.
    Studies_H_I/    StudyH_TheoryCost_fullsuite and StudyI_AdditionalValidation outputs.
    paper_ready_export/  Final collated tables/figures as they appear in the manuscript.

    Each study folder in results/ corresponds to the identically-named section of the
    manuscript's Results and Appendix figures/tables (e.g. StudyC_ShotsNoise ->
    finite-shot convergence figure, StudyD_CircuitCost -> circuit-resource audit table).

## Reproducing the results

1. Create an environment with the pinned versions in
   source/requirements_reproducibility.txt:

   pip install -r source/requirements_reproducibility.txt

2. Either run source/Quantum_Burgers_1D.ipynb directly (e.g. via Jupyter or
   `jupyter nbconvert --execute`), or adapt the slurm/*.slurm scripts to your own
   HPC/SLURM environment (edit the placeholder paths noted above) and submit with
   sbatch.

3. source/build_paper_ready_results.py collates the individual study outputs
   (results/Studies_A_G, results/Studies_H_I) into the final paper-ready tables
   and figures (results/paper_ready_export).

## Notes

- results/ is provided as-generated so the manuscript's figures and tables can be
  checked against the raw output without re-running anything.
- Institution-specific filesystem paths and usernames from the original HPC runs have
  been replaced with generic placeholders throughout slurm/ and in captured notebook
  output; no functional code was changed.

## Citation

If you use this code or data, please cite the accompanying paper (see manuscript for
full citation once published) and, if applicable, this archive's DOI.
