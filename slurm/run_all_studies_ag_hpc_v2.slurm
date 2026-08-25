#!/bin/bash
#SBATCH --job-name=pra_studies_ag_v2
#SBATCH --partition=backfill2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/scratch/QuantumComputing_PRA_allruns_20260728   # EDIT ME before submitting
#SBATCH --output=pra_studies_ag_v2.%j.out
#SBATCH --error=pra_studies_ag_v2.%j.err

set -euo pipefail

export MPLBACKEND=Agg
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python_exe=${PYTHON_EXE:-/path/to/your/venv/bin/python}
source_root="${PWD}"
run_dir="${SCRATCH_ROOT:-/path/to/scratch/QuantumComputing_PRA_allruns_20260728}/ag_run_${SLURM_JOB_ID}"
result_dir="${run_dir}/paper_results_run"
marker="${result_dir}/STUDIES_AG_COMPLETE"

mkdir -p "${run_dir}"
cp "${source_root}/Quantum_Burgers_1D.ipynb" "${run_dir}/"
cp "${source_root}/execute_notebook_cells.py" "${run_dir}/"
cd "${run_dir}"

{
    date --iso-8601=seconds
    hostname
    printf 'SLURM_JOB_ID=%s\n' "${SLURM_JOB_ID}"
    printf 'SLURM_JOB_PARTITION=%s\n' "${SLURM_JOB_PARTITION}"
    printf 'SLURM_CPUS_PER_TASK=%s\n' "${SLURM_CPUS_PER_TASK}"
    "${python_exe}" --version
    "${python_exe}" -c "import numpy, scipy, pandas, openpyxl, matplotlib, qiskit, qiskit_aer; print('numpy='+numpy.__version__); print('scipy='+scipy.__version__); print('pandas='+pandas.__version__); print('openpyxl='+openpyxl.__version__); print('matplotlib='+matplotlib.__version__); print('qiskit='+qiskit.__version__); print('qiskit_aer='+qiskit_aer.__version__)"
    sha256sum Quantum_Burgers_1D.ipynb execute_notebook_cells.py
} > studies_ag_hpc_metadata.txt

"${python_exe}" execute_notebook_cells.py \
    Quantum_Burgers_1D.ipynb \
    --timings studies_ag_cell_timings.json

test -s "${result_dir}/StudyA_Validation/studyA_summary.xlsx"
test -s "${result_dir}/StudyB_Convergence/studyB_summary.xlsx"
test -s "${result_dir}/StudyC_ShotsNoise/nq4/studyC_nq4.xlsx"
test -s "${result_dir}/StudyD_CircuitCost/studyD_summary.xlsx"
test -s "${result_dir}/StudyE_ViscositySweep/nq4/studyE_nq4.xlsx"
test -s "${result_dir}/StudyF_EnergyBudget/nq4/studyF_nq4.xlsx"
test -s "${result_dir}/StudyG_LongHorizon/nq4/studyG_nq4_T50.xlsx"

find "${result_dir}" -type f -print0 | sort -z | xargs -0 sha256sum \
    > "${result_dir}/studies_ag_output_sha256.txt"
date --iso-8601=seconds >> studies_ag_hpc_metadata.txt
cp studies_ag_hpc_metadata.txt studies_ag_cell_timings.json "${result_dir}/"
touch "${marker}"
