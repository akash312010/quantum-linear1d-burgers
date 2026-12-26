#!/bin/bash
#SBATCH -J qtraj32v
#SBATCH -p YOUR_QUEUE
#SBATCH -A YOUR_QUEUE
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH --array=0-1
#SBATCH -o logs/qtraj32v_%A_%a.out
#SBATCH -e logs/qtraj32v_%A_%a.err
# Second run of the 32x32 vortex trajectories (13463725 tasks 3-4) with the step-scaled final-map check.
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
cd /path/to/code
export OMP_NUM_THREADS=4
CFG=("vortex cosy" "vortex none")
set -- ${CFG[$SLURM_ARRAY_TASK_ID]}
mkdir -p results_qtraj32_20261206
python -u -W ignore caseA_qtraj_2d.py --n 5 --dt 0.02 0.01 0.005 0.0025 --T 5 --velocity $1 --forcing $2 --tag n5_$1_$2 --out results_qtraj32_20261206
