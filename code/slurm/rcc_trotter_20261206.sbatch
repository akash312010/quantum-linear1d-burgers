#!/bin/bash
#SBATCH --job-name=trotterN
#SBATCH --account=YOUR_QUEUE
#SBATCH --partition=YOUR_QUEUE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/trotter_%x_%j.out
#SBATCH --error=logs/trotter_%x_%j.err
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p results_newstep_20261203
echo "start $(date) which=$WHICH host=$(hostname)"; sha256sum trotter_steps_vs_N.py split_map_1d.py model_1d.py model_2d.py
python trotter_steps_vs_N.py "$WHICH"
echo "end $(date)"
