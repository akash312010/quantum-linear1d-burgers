#!/bin/bash
#SBATCH --job-name=pra_export
#SBATCH --partition=backfill2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/path/to/scratch/QuantumComputing_PRA_allruns_20260728   # EDIT ME before submitting
#SBATCH --output=pra_export.%j.out
#SBATCH --error=pra_export.%j.err

set -euo pipefail

python_exe=${PYTHON_EXE:-/path/to/your/venv/bin/python}
ag_root=${SCRATCH_ROOT:-/path/to/scratch/QuantumComputing_PRA_allruns_20260728}/ag_run_${AG_JOB_ID:-<edit_me_ag_job_id>}/paper_results_run
hi_root=${SCRATCH_ROOT:-/path/to/scratch/QuantumComputing_PRA_allruns_20260728}/paper_results_run
output=${SCRATCH_ROOT:-/path/to/scratch/QuantumComputing_PRA_allruns_20260728}/paper_ready_export

test -e "${ag_root}/STUDIES_AG_COMPLETE"
test -e "${hi_root}/StudyH_TheoryCost_fullsuite/HPC_RUN_COMPLETE"
test -e "${hi_root}/StudyI_AdditionalValidation/HPC_RUN_COMPLETE"

"${python_exe}" build_paper_ready_results.py \
    --ag-root "${ag_root}" \
    --hi-root "${hi_root}" \
    --output "${output}"
