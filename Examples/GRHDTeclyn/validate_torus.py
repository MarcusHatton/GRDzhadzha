#!/usr/bin/env python3
"""Short, serial rotating-torus checks; not an orbital stability claim."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time
from validate_michel import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extend-to", type=float, default=1.,
                        help="Experimental coarse evolved-metric continuation; known to fail before t=5M")
    args = parser.parse_args()
    if not math.isfinite(args.extend_to) or args.extend_to < 1:
        parser.error("--extend-to must be finite and at least 1")
    exe, root = args.executable.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    params = Path(__file__).resolve().with_name("params_torus.txt")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    results = {}

    def run(name, *options, failure=None):
        directory = root/name
        directory.mkdir()
        command = [str(exe), str(params), f"grteclyn.output_path={directory}",
                   "amrex.signal_handling=0", "evolution.stop_time=1", "amr.check_int=100000", *options]
        (directory/"command.json").write_text(json.dumps(command, indent=2)+"\n")
        start = time.monotonic()
        with (root/f"{name}.log").open("w") as log:
            code = subprocess.run(command, cwd=directory, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=1200).returncode
        result = dict(exit_code=code, seconds=time.monotonic()-start,
                      expected_failure=failure, passed=False)
        results[name] = result
        (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")
        assert (code == 0) == (failure is None), (name, code, root/f"{name}.log")
        if failure:
            assert failure in (root/f"{name}.log").read_text(), name
            result["passed"] = True
            (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")
            return
        rows, hydro = read_csv(directory/"torus.csv"), read_csv(directory/"hydro.csv")
        assert len(rows) >= 2
        assert all(math.isfinite(v) for row in rows+hydro for v in row.values()), name
        assert all(r["resets"] == r["added_mass"] == r["removed_mass"] == 0 for r in hydro), name
        changes = {k: rows[-1][k]/rows[0][k]-1 for k in
                   ("active_mass", "angular_momentum", "r_mean", "r90", "z_rms")}
        assert abs(changes["active_mass"]) < .01, changes
        assert abs(changes["angular_momentum"]) < .02, changes
        assert abs(changes["r90"]) < .05 and abs(changes["z_rms"]) < .15, changes
        assert rows[-1]["rho_relative_l1"] < .15, rows[-1]
        flux_integral = sum(.5*(b["time"]-a["time"])*
                            (a["outer_outward_flux"]+a["inner_into_mask_flux"]+
                             b["outer_outward_flux"]+b["inner_into_mask_flux"])
                            for a, b in zip(rows, rows[1:]))
        budget = abs(rows[-1]["active_mass"]-rows[0]["active_mass"]+flux_integral)/rows[0]["active_mass"]
        assert budget < 1.e-5, budget
        result.update(passed=True, final=rows[-1], relative_changes=changes, mass_budget_relative_error=budget)
        (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")
        print(name, "passed:", result, flush=True)
        return rows

    run("fixed48", "hydro.evolve_metric=false", "hydro.G_Newton=0")
    coarse = run("evolved48", "amr.check_int=4")
    fine = run("evolved64", "amr.n_cell=64 64 32")
    assert fine[-1]["rho_relative_l1"] < coarse[-1]["rho_relative_l1"]
    assert fine[-1]["ham_disk_max"] < coarse[-1]["ham_disk_max"]
    reference = max((root/"evolved48/plots").glob("plt[0-9]*"))
    run("restart", f"amr.restart={root/'evolved48/checkpoints/chk00004'}",
        f"hydro.reference_plotfile={reference}")
    run("reject_changed_torus", f"amr.restart={root/'evolved48/checkpoints/chk00004'}",
        "hydro.torus_peak=8.1", failure="Incompatible/missing GRHD restart metadata")
    run("reject_open_torus", "hydro.torus_inner=4",
        failure="Torus surface is not on a closed outer equilibrium lobe")
    run("reject_unresolved_interior", "amr.n_cell=16 16 8",
        failure="Torus grid does not resolve the held inner region")
    if args.extend_to > 1:
        last_checkpoint = max((root/"evolved48/checkpoints").glob("chk[0-9]*"))
        run("evolved48_extended", f"amr.restart={last_checkpoint}",
            f"evolution.stop_time={args.extend_to}", "amr.check_int=20")
    (root/"results.json").write_text(json.dumps(results, indent=2)+"\n")
    print("All short torus tests passed:", root, flush=True)


if __name__ == "__main__":
    main()
