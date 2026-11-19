#!/bin/bash
# Pass a prepared continuation bundle. Override time/memory at submission.
#SBATCH --job-name=minidisks_continue
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/minidisks_continue_%j.out
#SBATCH --error=output/slurm_logs/minidisks_continue_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(realpath "${1:?pass a prepared continuation bundle}")
export MPLCONFIGDIR="$root/matplotlib_cache"
exec /home/mjhatto/sailfish-v0.8/.venv/bin/python \
    "$root/continue_minidisks.py" "$root"
