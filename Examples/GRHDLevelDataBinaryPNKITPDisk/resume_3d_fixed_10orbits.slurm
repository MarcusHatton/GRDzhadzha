#!/bin/bash
# Resume the corrected 208^2 x 53 run; every requeue gets a new output directory.
#SBATCH --job-name=kitp_3d_resume_10orbits
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/kitp_3d_resume_10orbits_%j.out
#SBATCH --error=output/slurm_logs/kitp_3d_resume_10orbits_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(realpath "${1:?pass the prepared restart directory}")
parent=/scratch/mjhatto/GRDzhadzha/output/kitp_3d_fixed_208x208x53_10orbits_20261019T150310Z
seed="$parent/orbits_01_to_10/checkpoints/checkpoint_step_00120458.bin"
python=/home/mjhatto/sailfish-v0.8/.venv/bin/python
export MPLCONFIGDIR="$root/matplotlib_cache"
sha256sum --check "$root/executable.sha256"
checkpoint=$("$python" "$root/choose_restart_checkpoint.py" "$seed" "$root")
attempt=$(mktemp -d "$root/attempt_${SLURM_RESTART_COUNT:-0}_XXXXXX")
printf '%s\n' "$SLURM_JOB_ID" > "$root/job_id.txt"
printf '%s\n' "$attempt" > "$root/latest_attempt.txt"
printf 'checkpoint %s\ntarget_orbits 10\n' "$checkpoint" > "$attempt/restart_origin.txt"
cp "$parent/orbit_01"/leveldata_binary_pn_kitp_disk_initial_{columns,xz}_rank*.csv "$attempt/"
printf 'Starting restart attempt %s from %s\n' "$attempt" "$checkpoint"
/usr/bin/time -v srun "$root/simulation.ex" --benchmark sailfish --separation 1000 \
  --num-cells 208 --num-z-cells 53 --domain-in-a 6 --nu 0.001 \
  --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
  --output-orbits 0.05 --checkpoint-orbits 0.25 \
  --orbits 10 --restart "$checkpoint" --output-dir "$attempt"
printf '%s\n' "$attempt" > "$root/evolution_complete.txt"
"$python" "$root/plot_3d_density.py" "$attempt" --cmap magma --log-min -3 --log-max 0.5 \
  --output "$root/plots/density_10_orbits_magma.png"
status=0
"$python" "$root/validate_3d.py" "$attempt" > "$attempt/validation.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$attempt/validation_exit_status.txt"
cat "$attempt/validation.log"
printf 'Evolution reached ten orbits; validation exit: %s\n' "$status"
exit "$status"
