#!/bin/bash
# Inviscid Sailfish minidisks on the prescribed circular PN binary metric.
# Pass a prepared run bundle containing simulation.ex and the seed checkpoint.
#SBATCH --job-name=minidisks_2d_10orbits
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/minidisks_2d_10orbits_%j.out
#SBATCH --error=output/slurm_logs/minidisks_2d_10orbits_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(realpath "${1:?pass the prepared minidisk run directory}")
python=/home/mjhatto/sailfish-v0.8/.venv/bin/python
export MPLCONFIGDIR="$root/matplotlib_cache"
sha256sum --check "$root/executable.sha256"
seed="$root/seed/checkpoints/checkpoint_step_00000000.bin"
checkpoint=$("$python" "$root/choose_restart_checkpoint.py" "$seed" "$root")
attempt=$(mktemp -d "$root/attempt_${SLURM_RESTART_COUNT:-0}_XXXXXX")
printf '%s\n' "$SLURM_JOB_ID" > "$root/job_id.txt"
printf '%s\n' "$attempt" > "$root/latest_attempt.txt"
restart_args=()
if [[ "$checkpoint" != "$seed" ]]; then
    restart_args=(--restart "$checkpoint")
    cp "$root/seed/leveldata_binary_pn_kitp_disk_initial_slice_rank0000.csv" "$attempt/"
fi
# A fresh start preserves Sailfish's host-only initial disk pressure.
printf 'checkpoint_candidate %s\ntarget_orbits 10\n' "$checkpoint" > "$attempt/restart_origin.txt"
lscpu > "$attempt/cpu_info.txt"
/usr/bin/time -v srun "$root/simulation.ex" \
  --benchmark sailfish --initial-data minidisks --separation 1000 \
  --num-cells 128 --num-z-cells 1 --domain-in-a 2 \
  --minidisk-rin 0 --minidisk-rout 0.3 \
  --minidisk-density 1 --minidisk-atmosphere 1e-6 \
  --nu 0 --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
  --orbits 10 --output-orbits 0.05 --checkpoint-orbits 0.25 \
  "${restart_args[@]}" --output-dir "$attempt"
printf '%s\n' "$attempt" > "$root/evolution_complete.txt"
"$python" "$root/plot_final_density.py" "$attempt" \
  --output "$root/plots/minidisks_10orbits_magma.png" \
  --cmap magma --log-colorbar --vmin 0.001 --vmax 3.1622776601683795 \
  --zoom-vmin 0.001 --zoom-vmax 3.1622776601683795
status=0
"$python" "$root/validate_minidisks.py" "$attempt" > "$attempt/validation.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$attempt/validation_exit_status.txt"
cat "$attempt/validation.log"
printf 'Evolution reached ten orbits; validation exit: %s\n' "$status"
exit "$status"
