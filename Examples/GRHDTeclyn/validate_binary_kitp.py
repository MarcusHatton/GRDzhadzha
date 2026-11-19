#!/usr/bin/env python3
"""Bounded evolved-NR KITP startup checks, not a resolved accretion validation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import time
from validate_michel import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--continue-to", type=float,
                        help="Optional bounded continuation of the fine startup")
    parser.add_argument("--coarse-control", action="store_true",
                        help="Also run the known-failing 64x64x32 diagnostic")
    args = parser.parse_args()
    if args.continue_to is not None and not (.1 < args.continue_to <= 1):
        parser.error("--continue-to must be greater than 0.1 and at most 1")
    exe, root = args.executable.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(exe, root/"simulation.ex")
    exe = root/"simulation.ex"
    with exe.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    (root/"executable.sha256").write_text(f"{checksum}  simulation.ex\n")
    params = Path(__file__).resolve().with_name("params_binary_kitp.txt")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    results = {}

    def save():
        (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")

    def run_case(name, *options, failure=None, units=False, target=.1):
        d = root/name
        d.mkdir()
        cmd = [str(exe), str(params), f"grteclyn.output_path={d}",
               "amrex.signal_handling=0", *options]
        (d/"command.json").write_text(json.dumps(cmd, indent=2)+"\n")
        start = time.monotonic()
        results[name] = dict(status="running", passed=False)
        save()
        with (root/f"{name}.log").open("w") as log:
            try:
                code = subprocess.run(cmd, cwd=d, env=env, stdout=log,
                                      stderr=subprocess.STDOUT,
                                      timeout=1800 if target > .1 else 900).returncode
            except subprocess.TimeoutExpired:
                results[name].update(status="timeout", seconds=time.monotonic()-start)
                save()
                raise
        result = dict(status="checking", exit_code=code, seconds=time.monotonic()-start, passed=False)
        results[name] = result
        save()
        assert (code == 0) == (failure is None), (name, code, root/f"{name}.log")
        log = (root/f"{name}.log").read_text()
        if failure:
            assert failure in log
        elif units:
            assert "Binary KITP unit tests passed" in log
        else:
            data, hydro = read_csv(d/"binary_kitp.csv"), read_csv(d/"hydro.csv")
            assert all(math.isfinite(v) for row in data+hydro for v in row.values())
            assert abs(data[-1]["time"]-target) < 1.e-12
            assert all(r["resets"] == r["added_mass"] == r["removed_mass"] == 0 for r in hydro)
            assert max(r["max_v2"] for r in data) < 1
            assert data[-1]["max_shift_component"] > 0 and data[-1]["max_abs_K"] > 0
            assert data[-1]["ham_disk_max"] < 2*data[0]["ham_disk_max"]
            integral = sum(.5*(b["time"]-a["time"])*
                           (a["outer_outward_flux"]+b["outer_outward_flux"])
                           for a,b in zip(data,data[1:]))
            budget = abs(data[-1]["mass"]-data[0]["mass"]+integral)/data[0]["mass"]
            assert budget < 1.e-6, budget
            residuals = re.findall(r"Newton: it=\d+\s+\|F\|=([\deE+.-]+)", log)
            if not any(o.startswith("amr.restart=") for o in options):
                assert residuals and float(residuals[-1]) <= 1.1e-10, residuals
                result["initial_solver_residual"] = float(residuals[-1])
                settings = {}
                for line in (d/"parameters_and_version.txt").read_text().splitlines():
                    if "=" in line:
                        key, value = line.split("=", 1)
                        settings[key.strip()] = value.strip()
                sigma = float(settings["kitp.surface_density"])
                delta = float(settings["kitp.cavity_fraction"])
                a = float(settings["two_punctures.offset_plus"])-float(settings["two_punctures.offset_minus"])
                rcav = a*float(settings["kitp.cavity_radius_in_a"])
                atmosphere = float(settings["hydro.atmosphere_density"])*float(settings["geometry.prob_extent"].split()[2])
                errors = []
                for row in read_csv(min(d.glob("binary_columns_*.csv"))):
                    r = math.hypot(row["x"],row["y"])
                    arg = 2*(r/a-float(settings["kitp.outer_radius_in_a"]))
                    tail = math.exp(-abs(arg))
                    cutoff = tail/(1+tail) if arg >= 0 else 1/(1+tail)
                    expected = sigma*((1-delta)*math.exp(-(rcav/r)**12)+delta)*cutoff+atmosphere
                    errors.append(abs(row["sigma_coordinate"]/expected-1))
                assert max(errors) < 2.e-12, max(errors)
                result["initial_column_max_relative_error"] = max(errors)
            result.update(initial=data[0], final=data[-1], mass_budget_relative_error=budget)
        result["passed"] = True
        result["status"] = "passed"
        save()
        print(name, result, flush=True)

    def run(name, *options, **checks):
        try:
            return run_case(name, *options, **checks)
        except Exception as error:
            result = results.setdefault(name, {})
            if result.get("status") != "timeout":
                result["status"] = "failed"
            result.update(passed=False, error=str(error))
            save()
            raise

    run("kernels", "hydro.unit_tests=true", units=True)
    if args.coarse_control:
        run("coarse64", "amr.n_cell=64 64 32")
    run("fine96")
    reference = max((root/"fine96/plots").glob("plt[0-9]*"))
    run("restart", f"amr.restart={root/'fine96/checkpoints/chk00001'}",
        f"hydro.reference_plotfile={reference}")
    run("reject_changed_disk", f"amr.restart={root/'fine96/checkpoints/chk00001'}",
        "kitp.surface_density=2e-9", failure="Incompatible/missing GRHD restart metadata")
    run("reject_frozen_metric", "hydro.evolve_metric=false",
        failure="Binary KITP requires an evolved metric")
    if args.continue_to is not None:
        checkpoint = max((root/"fine96/checkpoints").glob("chk[0-9]*"))
        run("fine96_continued", "amr.n_cell=96 96 48",
            f"amr.restart={checkpoint}",
            f"evolution.stop_time={args.continue_to}",
            "amr.check_int=5", "amr.plot_int=5", "hydro.slice_interval=5",
            target=args.continue_to)
    print("All binary KITP startup checks passed:", root, flush=True)


if __name__ == "__main__":
    main()
