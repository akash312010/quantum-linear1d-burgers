#!/bin/bash
#SBATCH -J f2routed
#SBATCH -p YOUR_QUEUE
#SBATCH -A YOUR_QUEUE
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH --array=0-3
#SBATCH -o logs/f2routed_%A_%a.out
#SBATCH -e logs/f2routed_%A_%a.err
# F2 (6 Dec 2026): routed resources of the step for general velocities (1D bump/random, 2D vortex/random).
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
cd /path/to/code
export OMP_NUM_THREADS=4
CFG=("1 bump" "1 random" "2 vortex" "2 random")
set -- ${CFG[$SLURM_ARRAY_TASK_ID]}
mkdir -p results_routed_20261206
python -u -W ignore caseA_routed_general_velocity.py --dim $1 --velocity $2
