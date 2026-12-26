#!/bin/bash
#SBATCH -J velindep
#SBATCH -p YOUR_QUEUE
#SBATCH -A YOUR_QUEUE
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/velindep_%x_%j.out
#SBATCH -e logs/velindep_%x_%j.err
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
cd /path/to/code
export OMP_NUM_THREADS=8
python -u caseA_velocity_independence.py $ARGS
