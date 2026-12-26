#!/bin/bash
# =============================================================================
# RCC job: Case A (main method) evidence on the pinned environment.
#   S0  r4_caseA_structured.py --mode local   exact compiled-step check + ideal Aer shots
#   R4A r4_caseA_structured.py --mode run     one full Case A step, 2D 4x4, four fake IBM backends,
#                                             20000 shots, Fourier and position readout;
#                                             A_mux ideal+noisy, A_orig compiled + ideal only
#   QA  caseA_qtraj_2d.py                     forced/source-free Case A Qiskit trajectories,
#                                             n=3,4 (8x8, 16x16), T=5, pinned-Qiskit record of the
#                                             local runs (same scripts, same asserts)
# Env as for jobs 13408524-13408775 (Qiskit 2.2.3, Aer 0.17.2, qiskit-ibm-runtime 0.43.1).
# =============================================================================
#SBATCH --job-name=r4A_qtrajA
#SBATCH --account=YOUR_QUEUE
#SBATCH --partition=YOUR_QUEUE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --chdir=/path/to/code
#SBATCH --output=/path/to/code/logs/r4A_qtrajA_%j.out
#SBATCH --error=/path/to/code/logs/r4A_qtrajA_%j.err

set -euo pipefail
conda deactivate 2>/dev/null || true
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p results_2d
echo "== job ${SLURM_JOB_ID} on $(hostname) at $(date) in $(pwd)"
python -W ignore -c "import sys, numpy, scipy, qiskit, qiskit_aer, qiskit_ibm_runtime; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'qiskit', qiskit.__version__, 'aer', qiskit_aer.__version__, 'ibm-runtime', qiskit_ibm_runtime.__version__)"
sha256sum caseA_step_2d.py r4_caseA_structured.py caseA_qtraj_2d.py caseA_mux_2d.py caseA_2d_qiskit.py circuit_tools_2d.py model_2d.py r4_ibmfake_structured.py ibm_fake_device.py

echo "== S0";  python -W ignore r4_caseA_structured.py --mode local --tag s0
echo "== R4A"; time python -W ignore r4_caseA_structured.py --mode run --shots 20000 --tag R4A
echo "== QA1"; time python -W ignore caseA_qtraj_2d.py --n 3 4 --dt 0.02 0.01 --T 5 --velocity tg --forcing cosy
echo "== QA2"; time python -W ignore caseA_qtraj_2d.py --n 3 4 --dt 0.02 0.01 --T 5 --velocity tg --forcing none
echo "== QA3"; time python -W ignore caseA_qtraj_2d.py --n 3 4 --dt 0.02 0.01 --T 5 --velocity vortex --forcing cosy
echo "== ALL R4A/QA STAGES COMPLETED at $(date)"
