#!/bin/bash
# 1D studies with the circuit of the paper (MODE=new) and with the earlier circuit (MODE=legacy).
# Script: oned_current_circuit_check.py. Submit from code/:  sbatch slurm/oned_studies.sbatch
# This file was written for this package; the original runs were submitted with the same two modes.
#SBATCH -J oned_studies
#SBATCH -p YOUR_QUEUE
#SBATCH -A YOUR_QUEUE
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH --array=0-1
#SBATCH -o oned_%A_%a.out
#SBATCH -e oned_%A_%a.err
set -euo pipefail
source ~/quantum/bin/activate
cd /path/to/code
export OMP_NUM_THREADS=4
M=(new legacy); MODE=${M[$SLURM_ARRAY_TASK_ID]}
MODE=$MODE OUT=results_1d/$MODE python -u oned_current_circuit_check.py
