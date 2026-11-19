#!/bin/bash
# Estimated 3-5 hours, allowing additional time for timestep and hardware variation.
#SBATCH --job-name=kitp_3d_smallbox_1orbit
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/kitp_3d_smallbox_1orbit_%j.out
#SBATCH --error=output/slurm_logs/kitp_3d_smallbox_1orbit_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
example=Examples/GRHDLevelDataBinaryPNKITPDisk
exe="$example/Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex"
python3 "$example/test_validate_3d.py"
srun -n 1 "$example/KITPBenchmarkTest3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex"
root="output/kitp_3d_smallbox_208x208x53_1orbit_${SLURM_JOB_ID}"
mkdir -p "$root"
git rev-parse HEAD > "$root/base_commit.txt"
git diff -- "$example" Source/Matter/GRHD/Valencia.hpp > "$root/source.patch"
cp "$example/"*.cpp "$example/"*.py "$example/GNUmakefile" \
  "$example/run_3d_smallbox_1orbit.slurm" Source/Matter/GRHD/Valencia.hpp "$root/"
cp "$exe" "$root/simulation.ex"
sha256sum "$root/simulation.ex" > "$root/executable.sha256"
lscpu > "$root/cpu_info.txt"
/usr/bin/time -v srun "$root/simulation.ex" --benchmark sailfish --separation 1000 \
  --num-cells 208 --num-z-cells 53 --domain-in-a 6 --nu 0.001 \
  --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
  --orbits 1 --output-orbits 0.01 --checkpoint-orbits 0.1 \
  --output-dir "$root"
/home/mjhatto/sailfish-v0.8/.venv/bin/python "$root/plot_3d_density.py" "$root" \
  --output "$root/plots/kitp_3d_smallbox_density_1_orbit_magma.png"
python3 "$root/validate_3d.py" "$root"
