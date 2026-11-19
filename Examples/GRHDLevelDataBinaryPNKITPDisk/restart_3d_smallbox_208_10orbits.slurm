#!/bin/bash
# Continue the saved one-orbit state, including its known numerical issues.
# work1 permits at most 72 hours, rather than unlimited walltime.
#SBATCH --job-name=kitp_3d_smallbox_208_10orbits
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/kitp_3d_smallbox_208_10orbits_%j.out
#SBATCH --error=output/slurm_logs/kitp_3d_smallbox_208_10orbits_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
example=Examples/GRHDLevelDataBinaryPNKITPDisk
parent=output/kitp_3d_smallbox_208x208x53_1orbit_17340942
checkpoint="$parent/checkpoints/checkpoint_step_00009660.bin"
test -s "$checkpoint"
test -x "$parent/simulation.ex"
sha256sum --check "$parent/executable.sha256"
root="output/kitp_3d_smallbox_208x208x53_10orbits_${SLURM_JOB_ID}"
mkdir -p "$root"
cp "$parent/simulation.ex" "$root/simulation.ex"
cp "$parent/"*.cpp "$parent/GNUmakefile" "$parent/Valencia.hpp" \
  "$parent/base_commit.txt" "$parent/source.patch" "$root/"
cp "$example/"*.py "$example/restart_3d_smallbox_208_10orbits.slurm" "$root/"
# The validator compares the original initial condition with the new final state.
cp "$parent"/leveldata_binary_pn_kitp_disk_initial_{columns,xz}_rank*.csv "$root/"
sha256sum "$root/simulation.ex" > "$root/executable.sha256"
printf 'parent_run %s\ncheckpoint %s\nstart_orbits 1\ntarget_orbits 10\n' \
  "$parent" "$checkpoint" > "$root/restart_origin.txt"
lscpu > "$root/cpu_info.txt"
/usr/bin/time -v srun "$root/simulation.ex" --benchmark sailfish --separation 1000 \
  --num-cells 208 --num-z-cells 53 --domain-in-a 6 --nu 0.001 \
  --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
  --orbits 10 --output-orbits 0.01 --checkpoint-orbits 0.25 \
  --restart "$checkpoint" --output-dir "$root"
/home/mjhatto/sailfish-v0.8/.venv/bin/python "$root/plot_3d_density.py" "$root" \
  --output "$root/plots/kitp_3d_smallbox_density_10_orbits_magma.png"
python3 "$root/validate_3d.py" "$root"
