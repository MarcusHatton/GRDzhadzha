#!/usr/bin/env python3
"""Validate stratified minidisk columns, initial profile, and 3D diagnostics."""
import csv
import math
from pathlib import Path
import sys

from validate_benchmark import summary
from validate_3d import read_rows, indexed_grid, vertical_reflection_error, validate_vertical_diode


def validate(directory):
    config = summary(directory)
    assert config["initial_data"] == "minidisks"
    n, nz = int(config["num_cells"]), int(config["num_z_cells"])
    assert nz > 1
    dx, a = float(config["dx"]), float(config["separation"])
    masses = [float(config["mass_1"]), float(config["mass_2"])]
    assert masses[0] == masses[1]
    phase = float(config["binary_phase"])+float(config["binary_angular_velocity"])*float(config["binary_time"])
    centers = [(s*0.5*a*math.cos(phase), s*0.5*a*math.sin(phase)) for s in (1, -1)]
    rin, rout = [a*float(config[key]) for key in ("minidisk_inner_radius_in_a", "minidisk_outer_radius_in_a")]
    sigma, ambient = [float(config[key]) for key in ("minidisk_density", "minidisk_atmosphere")]
    soft = float(config["softening_radius"])
    divisor = float(config["mach"])**2*float(config["pressure_divisor"])
    def disk(x, y):
        return any(rin < math.hypot(x-cx, y-cy) < rout for cx, cy in centers)
    columns = read_rows(directory, "initial_columns", ("x", "y"))
    assert len(columns) == n*n
    column_error = max(abs(row["sigma"]/(sigma if disk(x,y) else ambient)-1)
                       for (x,y), row in columns.items())
    assert column_error < 1e-8, column_error
    initial = read_rows(directory, "initial_xz", ("x", "z"))
    assert len(initial) == n*nz
    profile_error, pressure_error = 0.0, 0.0
    for (x,z), row in initial.items():
        y = row["y"]
        r2 = [(x-cx)**2+(y-cy)**2+soft**2 for cx,cy in centers]
        rho = ambient/(nz*dx)
        if disk(x,y):
            depth = sum(m/math.sqrt(r) for m,r in zip(masses,r2))
            omega2 = sum(m/r**1.5 for m,r in zip(masses,r2))
            h = math.sqrt(depth/(divisor*omega2))
            lo, hi = (z-0.5*dx)/(math.sqrt(2)*h), (z+0.5*dx)/(math.sqrt(2)*h)
            if lo >= 0:
                integral = 0.5*(math.erfc(lo)-math.erfc(hi))
            elif hi <= 0:
                integral = 0.5*(math.erfc(-hi)-math.erfc(-lo))
            else:
                integral = 0.5*(math.erf(hi)-math.erf(lo))
            rho += (sigma-ambient)*integral/(dx*math.erf(0.5*nz*dx/(math.sqrt(2)*h)))
        pressure = max(float(config["pressure_floor"]),
                       rho*sum(m/math.sqrt(r+z*z) for m,r in zip(masses,r2))/divisor)
        profile_error = max(profile_error, abs(row["rho"]/rho-1))
        pressure_error = max(pressure_error, abs(row["pressure"]/pressure-1))
    assert profile_error < 1e-8, profile_error
    assert pressure_error < 1e-6, pressure_error
    for suffix in ("initial_xz", "final_xz"):
        plane = indexed_grid(read_rows(directory, suffix, ("x", "z")), (n,nz), dx)
        assert len(plane) == n*nz
        error = vertical_reflection_error(plane, nz)
        assert error < 1e-6, (suffix, error)
    with (Path(directory)/"leveldata_binary_pn_kitp_disk_benchmark_diagnostics.csv").open() as stream:
        diagnostics = list(csv.DictReader(stream))
    assert diagnostics
    validate_vertical_diode(diagnostics)
    thermal = max(float(row["thermal_relative_error"]) for row in diagnostics)
    assert thermal < 1e-10, thermal
    assert int(config["failed_recoveries"]) == 0, config["failed_recoveries"]
    with (Path(directory)/"leveldata_binary_pn_kitp_disk_floor_audit.txt").open() as stream:
        audit = dict(line.split() for line in stream if line.strip())
    assert 0 <= float(audit["added_mass_fraction"]) < 1e-8, audit
    assert float(audit["max_changed_D_in_floor_units"]) < 1.01, audit
    assert float(audit["removed_mass"]) == 0, audit
    print("3D minidisk relative errors: column={}, vertical profile={}, pressure={}".format(
        column_error, profile_error, pressure_error))
    print("Vertical symmetry, no-inflow flux, thermal closure, recovery and floor checks pass")


if __name__ == "__main__":
    validate(sys.argv[1])
