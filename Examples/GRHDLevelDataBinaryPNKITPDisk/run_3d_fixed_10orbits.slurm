#!/bin/bash
# Fresh corrected evolution; save the one-orbit plot before continuing to ten.
# Submit with a prepared, immutable run directory as the first argument.
#SBATCH --job-name=kitp_3d_fixed_10orbits
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --chdir=/scratch/mjhatto/GRDzhadzha
#SBATCH --output=output/slurm_logs/kitp_3d_fixed_10orbits_%j.out
#SBATCH --error=output/slurm_logs/kitp_3d_fixed_10orbits_%j.err
set -e
source /home/mjhatto/Chombo/env_grchombo.sh
set -u -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(realpath "${1:?pass the prepared run directory}")
export MPLCONFIGDIR="$root/matplotlib_cache"
python=/home/mjhatto/sailfish-v0.8/.venv/bin/python
test -x "$root/simulation.ex"
test -x "$root/benchmark_test.ex"
test ! -e "$root/orbit_01"
test ! -e "$root/orbits_01_to_10"
sha256sum --check "$root/executables.sha256"
printf '%s\n' "$SLURM_JOB_ID" > "$root/job_id.txt"
lscpu > "$root/cpu_info.txt"
"$python" "$root/test_validate_3d.py"
srun -n 1 "$root/benchmark_test.ex"
common=(--benchmark sailfish --separation 1000 --num-cells 208
        --num-z-cells 53 --domain-in-a 6 --nu 0.001
        --sink-radius-in-a 0.05 --sink-rate-in-omega 10
        --output-orbits 0.05 --checkpoint-orbits 0.25)

first="$root/orbit_01"
/usr/bin/time -v srun "$root/simulation.ex" "${common[@]}" \
  --orbits 1 --output-dir "$first"
"$python" "$root/plot_3d_density.py" "$first" --cmap magma --log-min -3 --log-max 0.5 \
  --output "$root/plots/density_1_orbit_magma.png"
printf 'ONE-ORBIT PLOT READY: %s/plots/density_1_orbit_magma.png\n' "$root"
# Preserve validation findings without silently abandoning the requested evolution.
validation_status=0
if "$python" "$root/validate_3d.py" "$first" > "$first/validation.log" 2>&1; then
  printf '0\n' > "$first/validation_exit_status.txt"
else
  validation_status=$?
  printf '%s\n' "$validation_status" > "$first/validation_exit_status.txt"
  printf 'WARNING: one-orbit validation flagged issues; inspect %s/validation.log\n' "$first"
fi
cat "$first/validation.log"

shopt -s nullglob
checkpoints=("$first/checkpoints/"*.bin)
test "${#checkpoints[@]}" -gt 0
checkpoint="${checkpoints[${#checkpoints[@]}-1]}"
continuation="$root/orbits_01_to_10"
mkdir -p "$continuation"
cp "$first"/leveldata_binary_pn_kitp_disk_initial_{columns,xz}_rank*.csv "$continuation/"
printf 'checkpoint %s\nstart_orbits 1\ntarget_orbits 10\n' "$checkpoint" \
  > "$continuation/restart_origin.txt"
/usr/bin/time -v srun "$root/simulation.ex" "${common[@]}" \
  --orbits 10 --restart "$checkpoint" --output-dir "$continuation"
"$python" "$root/plot_3d_density.py" "$continuation" --cmap magma --log-min -3 --log-max 0.5 \
  --output "$root/plots/density_10_orbits_magma.png"
if "$python" "$root/validate_3d.py" "$continuation" > "$continuation/validation.log" 2>&1; then
  printf '0\n' > "$continuation/validation_exit_status.txt"
else
  validation_status=$?
  printf '%s\n' "$validation_status" > "$continuation/validation_exit_status.txt"
fi
cat "$continuation/validation.log"
printf 'Ten-orbit evolution and plots complete. Validation exit: %s\n' "$validation_status"
exit "$validation_status"
