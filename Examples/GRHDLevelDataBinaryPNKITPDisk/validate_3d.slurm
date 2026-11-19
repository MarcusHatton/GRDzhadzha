#!/bin/bash
#SBATCH --job-name=kitp_3d_validation
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u
export GRCHOMBO_SOURCE=/home/mjhatto/GRChombo/Source
export OMP_NUM_THREADS=1
example=Examples/GRHDLevelDataBinaryPNKITPDisk
make -C "$example" all -j1
exe="$example/Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex"
srun -n 1 "$example/KITPBenchmarkTest3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex"
root="output/kitp_3d_validation_${SLURM_JOB_ID}"
mkdir -p "$root"
common=(--benchmark sailfish --num-cells 32 --num-z-cells 17 --output-orbits 0.001 --checkpoint-orbits 0.001 --no-frames)
srun -n 4 "$exe" "${common[@]}" --orbits 0.002 --output-dir "$root/direct"
python3 "$example/validate_3d.py" "$root/direct"
srun -n 1 "$exe" "${common[@]}" --orbits 0.001 --output-dir "$root/half"
half=("$root"/half/checkpoints/*.bin)
srun -n 2 "$exe" "${common[@]}" --orbits 0.002 --restart "${half[-1]}" --output-dir "$root/restarted"
direct=("$root"/direct/checkpoints/*.bin)
restarted=("$root"/restarted/checkpoints/*.bin)
python3 "$example/validate_3d.py" --checkpoints "${direct[-1]}" "${restarted[-1]}"

# The existing planar checkpoints must remain readable and dynamically unchanged.
old=output/kitp_validation_17175828
srun -n 2 "$exe" --benchmark paper --num-cells 64 --orbits 0.002 \
  --output-orbits 0.001 --checkpoint-orbits 0.001 --no-frames \
  --restart "$old/half/checkpoints/checkpoint_step_00000004.bin" --output-dir "$root/old_2d_restart"
new=("$root"/old_2d_restart/checkpoints/*.bin)
python3 "$example/validate_3d.py" --checkpoints \
  "$old/direct/checkpoints/checkpoint_step_00000008.bin" "${new[-1]}"

# A somewhat larger smoke test also measures the cost of the 3D operator.
/usr/bin/time -v srun -n 4 "$exe" --benchmark sailfish --num-cells 64 --num-z-cells 33 \
  --orbits 0.005 --output-orbits 0.001 --checkpoint-orbits 0.0025 --no-frames \
  --output-dir "$root/timing"
python3 "$example/validate_3d.py" "$root/timing"
