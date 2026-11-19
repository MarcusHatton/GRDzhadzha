#!/bin/bash
# Prepared, frozen inviscid minidisk run; render even if validation fails.
# Arguments: prepared_run_directory [num_cells=64] [domain_in_a=2].
#SBATCH --job-name=minidisks_2d_2orbits
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/minidisks_2d_2orbits_%j.out
#SBATCH --error=output/slurm_logs/minidisks_2d_2orbits_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(realpath "${1:?pass the prepared run directory}")
num_cells=${2:-64}
domain_in_a=${3:-2}
python=/home/mjhatto/sailfish-v0.8/.venv/bin/python
export MPLCONFIGDIR="$root/matplotlib_cache"
sha256sum --check "$root/executable.sha256"
"$python" - "$root" "$num_cells" "$domain_in_a" <<'PY'
import math
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from validate_benchmark import summary
config = summary(Path(sys.argv[1])/"seed")
assert config["initial_data"] == "minidisks" and int(config["num_z_cells"]) == 1
assert int(config["num_cells"]) == int(sys.argv[2]), "seed grid differs from requested grid"
assert math.isclose(float(config["domain_length"])/float(config["separation"]),
                    float(sys.argv[3]), rel_tol=1e-12), "seed box differs from requested box"
PY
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
printf 'checkpoint_candidate %s\ntarget_orbits 2\n' "$checkpoint" > "$attempt/restart_origin.txt"
lscpu > "$attempt/cpu_info.txt"
simulation_status=0
# Leave fifteen minutes for rendering and diagnostics before Slurm's hard cap.
timeout --signal=TERM --kill-after=60s 13500s /usr/bin/time -v srun "$root/simulation.ex" \
  --benchmark sailfish --initial-data minidisks --separation 1000 \
  --num-cells "$num_cells" --num-z-cells 1 --domain-in-a "$domain_in_a" \
  --minidisk-rin 0 --minidisk-rout 0.3 \
  --minidisk-density 1 --minidisk-atmosphere 1e-6 \
  --nu 0 --sink-radius-in-a 0.05 --sink-rate-in-omega 10 \
  --orbits 2 --output-orbits 0.01 --checkpoint-orbits 0.1 \
  "${restart_args[@]}" --output-dir "$attempt" || simulation_status=$?
printf '%s\n' "$simulation_status" > "$attempt/simulation_exit_status.txt"
if (( simulation_status == 0 )); then
    printf '%s\n' "$attempt" > "$root/evolution_complete.txt"
    movie="$(dirname "$root")/$(basename "$root")_magma.mp4"
else
    movie="$root/partial_$(basename "$attempt")_magma.mp4"
fi
shopt -s nullglob
frames=("$root/seed/leveldata_binary_pn_kitp_disk_frames"
        "$root"/attempt_*/leveldata_binary_pn_kitp_disk_frames)
movie_status=0
"$python" "$root/make_2d_minidisk_movie.py" "$root/seed" "${frames[@]}" \
  --output "$movie" --preview-dir "$attempt/movie_previews" > "$attempt/movie.log" 2>&1 || movie_status=$?
printf '%s\n' "$movie_status" > "$attempt/movie_exit_status.txt"
cat "$attempt/movie.log"
if (( movie_status == 0 )); then
    printf '%s\n' "$movie" > "$root/movie_path.txt"
fi
validation_status=0
"$python" "$root/validate_minidisks.py" "$attempt" > "$attempt/validation.log" 2>&1 || validation_status=$?
printf '%s\n' "$validation_status" > "$attempt/validation_exit_status.txt"
cat "$attempt/validation.log"
if [[ -f "$attempt/leveldata_binary_pn_kitp_disk_summary.txt" ]]; then
    "$python" "$root/plot_final_density.py" "$attempt" \
      --output "$attempt/minidisks_final_magma.png" --cmap magma --log-colorbar \
      --vmin 0.001 --vmax 3.1622776601683795 --zoom-vmin 0.001 --zoom-vmax 3.1622776601683795
fi
printf 'Simulation exit: %s; movie exit: %s; validation exit: %s\n' \
  "$simulation_status" "$movie_status" "$validation_status"
(( simulation_status == 0 && movie_status == 0 && validation_status == 0 ))
