#!/usr/bin/env python3
"""Bounded serial tests for the controlled GRTeclyn Michel benchmark."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time


def read_csv(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    exe, root = args.executable.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    params = Path(__file__).resolve().with_name("params_michel.txt")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    results = {}

    def run(name, *options, failure=None):
        directory = root/name
        directory.mkdir()
        command = [str(exe), str(params), f"grteclyn.output_path={directory}",
                   "amrex.signal_handling=0", *options]
        start = time.monotonic()
        with (root/f"{name}.log").open("w") as log:
            status = subprocess.run(command, cwd=directory, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=900).returncode
        assert (status == 0) == (failure is None), (name, status)
        results[name] = dict(exit_code=status, seconds=time.monotonic()-start)
        if failure:
            assert failure in (root/f"{name}.log").read_text(), name
            return
        hydro = read_csv(directory/"hydro.csv")
        rows = read_csv(directory/"michel.csv")
        assert all(math.isfinite(v) for row in hydro+rows for v in row.values()), name
        assert all(row["resets"] == row["added_mass"] == row["removed_mass"] == 0 for row in hydro), name
        assert rows[-1]["rho_relative_l1"] < 0.05, (name, rows[-1])
        assert all(row["max_outward_transport"] == 0 for row in rows), name
        assert all(row["outer_outward_flux"] < 0 and row["inner_into_mask_flux"] > 0 for row in rows), name
        mdot = 4*math.pi*8**2*1.e-8*math.sqrt(1/16)
        mdot_error = abs(rows[-1]["mdot_r4"]/mdot-1)
        assert mdot_error < 0.1, (name, mdot_error)
        # Independent finite-volume control-volume budget using trapezoidal
        # time integration of reported fluxes (not an exact RK-stage budget).
        integral = sum(0.5*(b["time"]-a["time"])*
                       (a["outer_outward_flux"]+a["inner_into_mask_flux"]+
                        b["outer_outward_flux"]+b["inner_into_mask_flux"])
                       for a, b in zip(rows, rows[1:]))
        budget = abs(rows[-1]["active_mass"]-rows[0]["active_mass"]+integral)
        budget /= mdot*max(rows[-1]["time"]-rows[0]["time"], 1.e-10)
        assert budget < 1.e-3, (name, budget)
        results[name].update(final=rows[-1], mdot_relative_error=mdot_error,
                             trapezoid_budget_relative_error=budget)
        print(name, "passed", results[name], flush=True)
        return rows

    coarse = run("fixed32")
    fine = run("fixed48", "amr.n_cell=48 48 48")
    ratio = coarse[-1]["rho_relative_l1"]/fine[-1]["rho_relative_l1"]
    assert ratio > 1.5, ("density convergence", ratio)
    results["fixed48"]["density_error_reduction"] = ratio
    evolved_coarse = run("evolved32", "hydro.evolve_metric=true", "hydro.G_Newton=1.0")
    evolved_fine = run("evolved48", "hydro.evolve_metric=true", "hydro.G_Newton=1.0", "amr.n_cell=48 48 48")
    assert evolved_fine[-1]["ham_exterior_max"] < evolved_coarse[-1]["ham_exterior_max"]
    assert evolved_fine[-1]["chi_relative_l1"] < evolved_coarse[-1]["chi_relative_l1"]
    assert evolved_fine[-1]["rho_relative_l1"] < evolved_coarse[-1]["rho_relative_l1"]
    final_step = max((root/"fixed32/plots").glob("plt[0-9]*")).name
    checkpoint = root/"fixed32/checkpoints/chk00010"
    run("restart", f"amr.restart={checkpoint}",
        f"hydro.reference_plotfile={root/'fixed32/plots'/final_step}")
    run("reject_changed_inner", f"amr.restart={checkpoint}", "hydro.inner_radius=1.2",
        failure="Incompatible/missing GRHD restart metadata")
    run("reject_sommerfeld",
        "boundary.hi_condition=SOMMERFELD_BC SOMMERFELD_BC SOMMERFELD_BC",
        failure="Michel requires FIRST_ORDER_EXTRAPOLATION_BC")
    (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")
    print("All Michel tests passed:", root, flush=True)


if __name__ == "__main__":
    main()
