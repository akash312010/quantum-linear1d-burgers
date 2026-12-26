#!/bin/bash
# Appendix rerun with the current circuit: four-harmonic Studies A and B (n_q = 4, 5), remainder of the
# ancilla-dissipation relation at four time steps (n_q = 4), and the unchanged matrix studies.
# Script: oned_appendix_rerun.py. Expected run time about 1 h (December 1D rerun: Study A 592 s, Study B 984 s,
# Study F 168 s per 1000 steps; here every step is also compared with the notebook solver).
#SBATCH -J appx_rerun
#SBATCH -p YOUR_QUEUE
#SBATCH -A YOUR_QUEUE
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o logs/appx_rerun_%j.out
#SBATCH -e logs/appx_rerun_%j.err
set -euo pipefail
module load python-uv gnu/13 openmpi/4.1.6
source ~/quantum/bin/activate
cd /path/to/code
export OMP_NUM_THREADS=4
OUT=results_appendix_rerun_20261214 python -u oned_appendix_rerun.py
