#!/bin/bash
#SBATCH --job-name=pra_study_h
#SBATCH --partition=backfill2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/path/to/scratch/QuantumComputing_PRA_allruns_20260728   # EDIT ME before submitting
#SBATCH --output=pra_study_h.%j.out
#SBATCH --error=pra_study_h.%j.err

set -euo pipefail

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python_exe=${PYTHON_EXE:-/path/to/your/venv/bin/python}
result_dir=paper_results_run/StudyH_TheoryCost_fullsuite

mkdir -p "${result_dir}"
rm -f "${result_dir}/HPC_RUN_COMPLETE"
{
    date --iso-8601=seconds
    hostname
    printf 'SLURM_JOB_ID=%s\n' "${SLURM_JOB_ID}"
    printf 'SLURM_JOB_PARTITION=%s\n' "${SLURM_JOB_PARTITION}"
    printf 'SLURM_CPUS_PER_TASK=%s\n' "${SLURM_CPUS_PER_TASK}"
    "${python_exe}" --version
    "${python_exe}" -c "import numpy, scipy; print('numpy='+numpy.__version__); print('scipy='+scipy.__version__)"
    sha256sum pra_theory_cost_analysis.py run_fullsuite_h_hpc.slurm
} > "${result_dir}/hpc_run_metadata.txt"

"${python_exe}" pra_theory_cost_analysis.py \
    --max-nq 8 \
    --outdir "${result_dir}"

sha256sum "${result_dir}"/*.csv "${result_dir}"/*.json \
    > "${result_dir}/output_sha256.txt"
date --iso-8601=seconds >> "${result_dir}/hpc_run_metadata.txt"
touch "${result_dir}/HPC_RUN_COMPLETE"
