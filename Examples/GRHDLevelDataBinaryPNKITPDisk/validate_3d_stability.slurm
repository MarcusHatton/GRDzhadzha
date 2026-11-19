#!/bin/bash
#SBATCH --job-name=kitp_3d_stability_check
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/kitp_3d_stability_%j.out
#SBATCH --error=output/slurm_logs/kitp_3d_stability_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
example=Examples/GRHDLevelDataBinaryPNKITPDisk
root="output/kitp_3d_stability_${SLURM_JOB_ID}"
mkdir -p "$root"
cp "$example/Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex" "$root/fixed.ex"
cp output/kitp_3d_smallbox_208x208x53_1orbit_17340942/simulation.ex "$root/old.ex"
cp "$example/"*.cpp "$example/"*.py "$example/validate_3d_stability.slurm" "$root/"
cp Source/Matter/GRHD/FixedBGFArrayBoxFiniteVolume.hpp "$root/"
sha256sum "$root/"*.ex > "$root/executables.sha256"
common=(--benchmark sailfish --separation 1000 --domain-in-a 6 --nu 0.001
        --sink-radius-in-a 0.05 --sink-rate-in-omega 10 --no-frames)
three_d=(--num-cells 64 --num-z-cells 17 --orbits 0.5
         --output-orbits 0.05 --checkpoint-orbits 0.25)
srun -n 8 "$root/fixed.ex" "${common[@]}" "${three_d[@]}" --output-dir "$root/fixed"
python3 "$root/validate_3d.py" "$root/fixed"
checkpoints=("$root/fixed/checkpoints/"*.bin)
test "${#checkpoints[@]}" -eq 2
srun -n 4 "$root/fixed.ex" "${common[@]}" "${three_d[@]}" \
  --restart "${checkpoints[0]}" --output-dir "$root/restarted"
restarted=("$root/restarted/checkpoints/"*.bin)
python3 "$root/validate_3d.py" --checkpoints "${checkpoints[1]}" "${restarted[0]}"
two_d=(--num-cells 32 --num-z-cells 1 --orbits 0.01
       --output-orbits 0.005 --checkpoint-orbits 0.01)
for version in old fixed; do
  srun -n 4 "$root/$version.ex" "${common[@]}" "${two_d[@]}" --output-dir "$root/${version}_2d"
  python3 "$root/validate_benchmark.py" "$root/${version}_2d"
done
old_2d=("$root/old_2d/checkpoints/"*.bin)
fixed_2d=("$root/fixed_2d/checkpoints/"*.bin)
python3 "$root/validate_3d.py" --checkpoints "${old_2d[0]}" "${fixed_2d[0]}"
# The old control is diagnostic: its known failures must not erase fixed-run results.
set +e
srun -n 8 "$root/old.ex" "${common[@]}" "${three_d[@]}" --output-dir "$root/old"
old_status=$?
set -e
printf '%s\n' "$old_status" > "$root/old_exit_status.txt"
printf 'Corrected evolution, cross-rank restart, and 2D equivalence passed. Control exit: %s\n' "$old_status"
