#!/bin/bash
#SBATCH --job-name=pra_study_i
#SBATCH --partition=backfill2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --chdir=/path/to/scratch/QuantumComputing_PRA_allruns_20260728   # EDIT ME before submitting
#SBATCH --output=pra_study_i.%j.out
#SBATCH --error=pra_study_i.%j.err

set -euo pipefail

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python_exe=${PYTHON_EXE:-/path/to/your/venv/bin/python}
result_dir=paper_results_run/StudyI_AdditionalValidation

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
    sha256sum pra_additional_validation.py run_additional_validation_hpc.slurm
} > "${result_dir}/hpc_run_metadata.txt"

"${python_exe}" pra_additional_validation.py --outdir "${result_dir}"

sha256sum "${result_dir}"/*.csv "${result_dir}"/*.json \
    > "${result_dir}/output_sha256.txt"
date --iso-8601=seconds >> "${result_dir}/hpc_run_metadata.txt"
touch "${result_dir}/HPC_RUN_COMPLETE"
