#!/bin/bash
# Validate the first 0.01 orbit before continuing the exploratory 3D run.
# Optional second argument: --continue-diagnostic (resume despite failed preflight).
#SBATCH --job-name=minidisks_3d_1orbit
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/minidisks_3d_1orbit_%j.out
#SBATCH --error=output/slurm_logs/minidisks_3d_1orbit_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(realpath "${1:?pass the prepared run directory}")
mode=${2:-validate}
case "$mode" in
    validate|--continue-diagnostic) ;;
    *) printf 'Unknown continuation mode: %s\n' "$mode" >&2; exit 2 ;;
esac
python=/home/mjhatto/sailfish-v0.8/.venv/bin/python
export MPLCONFIGDIR="$root/matplotlib_cache"
sha256sum --check "$root/executable.sha256"
seed="$root/seed/checkpoints/checkpoint_step_00000000.bin"
printf '%s\n' "$SLURM_JOB_ID" > "$root/job_id.txt"
run_segment() {
    target=$1
    checkpoint=$("$python" "$root/choose_restart_checkpoint.py" "$seed" "$root")
    if [[ "$mode" == --continue-diagnostic && "$checkpoint" == "$seed" ]]; then
        printf 'Diagnostic continuation requires an evolved checkpoint.\n' >&2
        exit 2
    fi
    attempt=$(mktemp -d "$root/attempt_${SLURM_RESTART_COUNT:-0}_XXXXXX")
    printf '%s\n' "$attempt" > "$root/latest_attempt.txt"
    printf 'checkpoint_candidate %s\ntarget_orbits %s\n' "$checkpoint" "$target" > "$attempt/restart_origin.txt"
    printf '%s\n' "$mode" > "$attempt/validation_policy.txt"
    restart_args=()
    if [[ "$checkpoint" != "$seed" ]]; then
        restart_args=(--restart "$checkpoint")
        cp "$root/seed/"leveldata_binary_pn_kitp_disk_initial_{columns,xz}_rank0000.csv "$attempt/"
    fi
    lscpu > "$attempt/cpu_info.txt"
    remaining=$((27900 - SECONDS))
    if ((remaining <= 0)); then
        printf 'No evolution time left before postprocessing reserve\n'
        exit 124
    fi
    simulation_status=0
    timeout --signal=TERM --kill-after=60s "${remaining}s" /usr/bin/time -v srun "$root/simulation.ex" \
      --benchmark sailfish --initial-data minidisks --separation 1000 \
      --num-cells 96 --num-z-cells 25 --domain-in-a 2 \
      --nu 0 --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
      --orbits "$target" --output-orbits 0.02 --checkpoint-orbits 0.1 \
      "${restart_args[@]}" --output-dir "$attempt" || simulation_status=$?
    printf '%s\n' "$simulation_status" > "$attempt/simulation_exit_status.txt"
    if [[ -f "$attempt/leveldata_binary_pn_kitp_disk_summary.txt" ]]; then
        "$python" "$root/plot_3d_density.py" "$attempt" --cmap magma --log-min -3 --log-max 0.5 \
          --output "$root/plots/minidisks_${target}orbits_magma.png"
    fi
    if ((simulation_status != 0)); then exit "$simulation_status"; fi
    validation_status=0
    "$python" "$root/validate_minidisks_3d.py" "$attempt" > "$attempt/validation.log" 2>&1 || validation_status=$?
    printf '%s\n' "$validation_status" > "$attempt/validation_exit_status.txt"
    cat "$attempt/validation.log"
}
if [[ "$mode" == --continue-diagnostic ]]; then
    printf 'User-requested diagnostic continuation: bypassing preflight stop, not validation.\n'
elif [[ ! -f "$root/preflight_passed.txt" ]]; then
    run_segment 0.01
    if ((validation_status != 0)); then
        printf 'Early 3D validation failed; not continuing the long run.\n'
        exit "$validation_status"
    fi
    printf '%s\n' "$attempt" > "$root/preflight_passed.txt"
fi
run_segment 1
printf '%s\n' "$attempt" > "$root/evolution_complete.txt"
printf 'One-orbit evolution complete; validation exit: %s\n' "$validation_status"
exit "$validation_status"
