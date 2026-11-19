#!/usr/bin/env python3
"""Small serial regressions for the single-level CPU GRTeclyn/GRHD adapter."""
import argparse
import csv
import json
import math
import os
import resource
from pathlib import Path
import subprocess


def flrw_reference(time, gamma=5/3, hubble=0.01):
    rho = 3*hubble*hubble/(8*math.pi*(1+0.1/(gamma-1)))
    y = [1., hubble, rho, 0.1*rho]  # scale factor, H, rho, pressure

    def rhs(v):
        a, h, r, p = v
        return [a*h, -4*math.pi*(r+p/(gamma-1)+p), -3*h*r, -3*gamma*h*p]

    dt = time/1000
    for _ in range(1000):
        k1 = rhs(y)
        k2 = rhs([v+dt*k/2 for v, k in zip(y, k1)])
        k3 = rhs([v+dt*k/2 for v, k in zip(y, k2)])
        k4 = rhs([v+dt*k for v, k in zip(y, k3)])
        y = [v+dt*(a+2*b+2*c+d)/6 for v, a, b, c, d in zip(y, k1, k2, k3, k4)]
    a, h, r, p = y
    return dict(chi=a**-2, K=-3*h, rho=r, pressure=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    exe = args.executable.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    params = Path(__file__).resolve().with_name("params_test.txt")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    results = {}

    def run(name, *options, expected_failure=None, rows=True):
        directory = root/name
        directory.mkdir()
        command = [str(exe), str(params), f"grteclyn.output_path={directory}",
                   "amrex.signal_handling=0", *options]
        with (root/f"{name}.log").open("w") as log:
            status = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=300).returncode
        assert (status == 0) == (expected_failure is None), (name, status, root/f"{name}.log")
        results[name] = dict(exit_code=status)
        if expected_failure is not None:
            assert expected_failure in (root/f"{name}.log").read_text(), name
            return None
        if not rows:
            return None
        with (directory/"hydro.csv").open() as stream:
            data = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        assert len(data) >= 2, name
        assert all(math.isfinite(v) for row in data for v in row.values()), name
        assert all(row["resets"] == 0 and row["added_mass"] == 0 and row["removed_mass"] == 0 for row in data), name
        mass_error = max(abs(row["mass"]/data[0]["mass"]-1) for row in data)
        assert mass_error < 1e-10, (name, mass_error)
        results[name].update(final=data[-1], mass_relative_error=mass_error)
        print(name, "passed; mass relative error", mass_error, flush=True)
        return data

    run("kernels", "hydro.unit_tests=1", rows=False)
    coupled = run("flrw")
    reference = flrw_reference(coupled[-1]["time"])
    errors = {key: abs(coupled[-1][key]/value-1) for key, value in reference.items()}
    assert max(errors.values()) < 2e-8, errors
    assert max(row["ham_max"] for row in coupled) < 1e-10
    assert coupled[-1]["chi"] < coupled[0]["chi"] and coupled[-1]["rho"] < coupled[0]["rho"]
    results["flrw"]["analytic_relative_errors"] = errors
    run("flrw_half", "evolution.max_steps=4")
    checkpoint = root/"flrw_half/checkpoints/chk00004"
    reference_plot = root/"flrw/plots/plt00008"
    restart = run("restart", f"amr.restart={checkpoint}", f"hydro.reference_plotfile={reference_plot}")
    restart_error = max(abs(restart[-1][key]-coupled[-1][key])/max(abs(coupled[-1][key]), 1e-10)
                        for key in coupled[-1] if key != "ham_max")
    assert restart[-1]["ham_max"] < 1e-10
    assert restart_error < 1e-11, restart_error
    results["restart"]["relative_error"] = restart_error
    run("bad_restart", f"amr.restart={checkpoint}", "hydro.gamma=1.4",
        expected_failure="Incompatible/missing GRHD restart metadata")
    run("reject_amr", "amr.max_level=1", expected_failure="GRHD port currently requires amr.max_level=0")
    run("reject_boundary", "geometry.is_periodic=0 0 0",
        "boundary.lo_condition=REFLECTIVE_BC REFLECTIVE_BC REFLECTIVE_BC",
        "boundary.hi_condition=REFLECTIVE_BC REFLECTIVE_BC REFLECTIVE_BC",
        expected_failure="Initial GRHD port tests require periodic boundaries")

    flat = ("hydro.evolve_metric=0", "hydro.G_Newton=0", "amr.check_int=-1", "amr.plot_int=-1")
    run("uniform", *flat, "hydro.problem=uniform")
    coarse = run("contact16", *flat, "hydro.problem=contact", "amr.n_cell=16 8 8",
                 "geometry.prob_extent=1 0.5 0.5", "evolution.max_steps=10000", "evolution.stop_time=0.5")
    fine = run("contact32", *flat, "hydro.problem=contact", "amr.n_cell=32 8 8",
               "geometry.prob_extent=1 0.25 0.25", "evolution.max_steps=10000", "evolution.stop_time=0.5")
    ratio = coarse[-1]["contact_l1"]/fine[-1]["contact_l1"]
    assert ratio > 2, ratio
    results["contact32"]["error_reduction"] = ratio
    single_box = run("contact_single_box", *flat, "hydro.problem=contact", "amr.max_grid_size=16", "amr.plot_int=8")
    reference_plot = root/"contact_single_box/plots/plt00008"
    multi_box = run("contact_multi_box", *flat, "hydro.problem=contact", "amr.max_grid_size=8",
                    f"hydro.reference_plotfile={reference_plot}")
    for key in single_box[-1]:
        assert math.isclose(single_box[-1][key], multi_box[-1][key], rel_tol=1e-10, abs_tol=1e-12), key
    run("shock", *flat, "hydro.problem=shock", "evolution.max_steps=10000", "evolution.stop_time=0.1")
    (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")
    print("All single-level CPU port regressions passed:", root, flush=True)


if __name__ == "__main__":
    main()
