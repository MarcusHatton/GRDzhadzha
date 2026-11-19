#!/usr/bin/env python3
"""Resume frozen analytic-binary minidisks, retaining failed validation results."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from choose_restart_checkpoint import choose, read_candidate
from validate_benchmark import summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root/"continuation.json").read_text())
    for name, expected in config["sha256"].items():
        with (root/name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("Frozen file changed: " + name)
    seed = root/"restart_seed.bin"
    seed_time = read_candidate(seed)[4]
    if not math.isclose(seed_time/config["period"], config["start_orbits"], abs_tol=1e-10):
        raise ValueError("Seed does not match the requested continuation time")
    if not config["start_orbits"] < config["target_orbits"]:
        raise ValueError("Target must be later than seed")
    if args.check_only:
        print("Verified frozen continuation:", root)
        print(json.dumps({k: v for k, v in config.items() if k != "sha256"}, indent=2))
        return
    if int(os.environ.get("SLURM_NTASKS", "0")) != config["ranks"]:
        raise ValueError("Run this bundle with its specified Slurm task count")
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/"evolution_complete.txt").exists():
            raise ValueError("This continuation has already completed")
        checkpoint = choose(seed, root)
        if read_candidate(checkpoint)[4] >= config["target_orbits"]*config["period"]:
            raise ValueError("Checkpoint already at or beyond target; inspect before rerunning")
        attempt = Path(tempfile.mkdtemp(
            prefix="attempt_"+os.environ.get("SLURM_RESTART_COUNT", "0")+"_", dir=root))
        (root/"latest_attempt.txt").write_text(str(attempt)+"\n")
        (root/"job_id.txt").write_text(os.environ["SLURM_JOB_ID"]+"\n")
        for path in (root/"reference").glob("*initial*rank*.csv"):
            shutil.copy2(path, attempt/path.name)
        command = ["timeout", "--signal=TERM", "--kill-after=60s",
                   str(config["wall_seconds"]-900)+"s", "/usr/bin/time", "-v", "srun",
                   str(root/"simulation.ex"), *config["simulation_args"],
                   "--orbits", str(config["target_orbits"]),
                   "--restart", str(checkpoint), "--output-dir", str(attempt)]
        (attempt/"command.json").write_text(json.dumps(command, indent=2)+"\n")
        (attempt/"restart_origin.json").write_text(json.dumps({
            "checkpoint": str(checkpoint), "parent_run": config["parent_run"],
            "target_orbits": config["target_orbits"],
            "validation_policy": "diagnostic continuation; strict validator unchanged",
            "known_parent_issues": config["known_parent_issues"]}, indent=2)+"\n")
        start = time.monotonic()
        result = {"status": "running", "simulation_exit": None, "validation_exit": None}
        def save():
            (attempt/"completion.json").write_text(json.dumps(result, indent=2)+"\n")
        save()
        print("Starting diagnostic continuation:", command, flush=True)
        result["simulation_exit"] = subprocess.run(command, cwd=root).returncode
        result["evolution_seconds"] = time.monotonic()-start
        result["status"] = "evolution_failed"
        save()
        if (attempt/"leveldata_binary_pn_kitp_disk_summary.txt").exists():
            final = summary(attempt)
            result["final_orbits"] = float(final["final_orbits"])
            reached = math.isclose(result["final_orbits"], config["target_orbits"], abs_tol=1e-10)
            if result["simulation_exit"] == 0 and reached:
                result["status"] = "evolution_complete"
                (root/"evolution_complete.txt").write_text(str(attempt)+"\n")
            is_3d = int(final["num_z_cells"]) > 1
            validator = "validate_minidisks_3d.py" if is_3d else "validate_minidisks.py"
            with (attempt/"validation.log").open("w") as log:
                result["validation_exit"] = subprocess.run(
                    [sys.executable, str(root/validator), str(attempt)],
                    stdout=log, stderr=subprocess.STDOUT).returncode
            if result["status"] == "evolution_complete":
                result["status"] = "complete" if result["validation_exit"] == 0 else "complete_validation_failed"
            save()
            plot = [sys.executable, str(root/("plot_3d_density.py" if is_3d else "plot_final_density.py")),
                    str(attempt), "--output", str(attempt/"minidisks_final_magma.png"), "--cmap", "magma"]
            plot += (["--log-min", "-3", "--log-max", "0.5"] if is_3d else
                     ["--log-colorbar", "--vmin", "0.001", "--vmax", "3.1622776601683795",
                      "--zoom-vmin", "0.001", "--zoom-vmax", "3.1622776601683795"])
            with (attempt/"plot.log").open("w") as log:
                result["plot_exit"] = subprocess.run(plot, stdout=log, stderr=subprocess.STDOUT).returncode
        save()
        print(json.dumps(result, indent=2), flush=True)
        if result["status"] != "complete" or result.get("plot_exit", 0) != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
