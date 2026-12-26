#!/bin/bash
#SBATCH -J qfields2d
#SBATCH -p YOUR_QUEUE
#SBATCH -A YOUR_QUEUE
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o logs/qfields2d_%A_%a.out
#SBATCH -e logs/qfields2d_%A_%a.err
# 32x32 trajectories to T = 5 with the solution fields saved at t = 1 and 5, checked against the stored scalar runs.
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
cd /path/to/code
export OMP_NUM_THREADS=4
VEL=(tg vortex)
REF=(results_qtraj32_20261206/caseA_qtraj_qiskit_A_mux_tg_cosy_n5_dt0.02-0.01-0.005-0.0025_n5_tg_cosy_13463726.json
     results_qtraj32_20261206/caseA_qtraj_qiskit_A_mux_vortex_cosy_n5_dt0.02-0.01-0.005-0.0025_n5_vortex_cosy_13464572.json)
i=$SLURM_ARRAY_TASK_ID
python -u -W ignore caseA_qtraj_2d_fields.py --n 5 --dt 0.005 --times 1 5 --velocity ${VEL[$i]} --forcing cosy --stored "${REF[$i]}" --out results_fields_2d_20261215
