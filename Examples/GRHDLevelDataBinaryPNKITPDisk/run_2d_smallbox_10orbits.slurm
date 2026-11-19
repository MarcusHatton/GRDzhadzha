#!/bin/bash
# Estimated 1-3 hours; checkpointed throughout.
#SBATCH --job-name=kitp_2d_smallbox_10orbits
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/kitp_2d_smallbox_10orbits_%j.out
#SBATCH --error=output/slurm_logs/kitp_2d_smallbox_10orbits_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
example=Examples/GRHDLevelDataBinaryPNKITPDisk
exe="$example/Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex"
srun -n 1 "$example/KITPBenchmarkTest3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex"
root="output/kitp_2d_smallbox_256x256_10orbits_${SLURM_JOB_ID}"
mkdir -p "$root"
git rev-parse HEAD > "$root/base_commit.txt"
git diff -- "$example" Source/Matter/GRHD/Valencia.hpp > "$root/source.patch"
cp "$example/"*.cpp "$example/"*.py "$example/GNUmakefile" \
  "$example/run_2d_smallbox_10orbits.slurm" Source/Matter/GRHD/Valencia.hpp "$root/"
cp "$exe" "$root/simulation.ex"
sha256sum "$root/simulation.ex" > "$root/executable.sha256"
lscpu > "$root/cpu_info.txt"
/usr/bin/time -v srun "$root/simulation.ex" --benchmark sailfish --separation 1000 \
  --num-cells 256 --num-z-cells 1 --domain-in-a 6 --nu 0.001 \
  --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
  --orbits 10 --output-orbits 0.05 --checkpoint-orbits 0.25 \
  --output-dir "$root"
python3 "$root/validate_benchmark.py" "$root"
