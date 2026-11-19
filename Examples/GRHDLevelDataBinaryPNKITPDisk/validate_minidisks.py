#!/usr/bin/env python3
"""Independently check exported planar Sailfish minidisk initial conditions."""
import csv
import math
from pathlib import Path
import sys

from validate_benchmark import rows, summary


def validate(directory):
    config = summary(directory)
    assert config["initial_data"] == "minidisks"
    assert int(config["num_z_cells"]) == 1
    a = float(config["separation"])
    mass = float(config["mass_1"])
    assert mass == float(config["mass_2"])
    omega = float(config["binary_angular_velocity"])
    phase = float(config["binary_phase"]) + omega*float(config["binary_time"])
    centers = [(sign*0.5*a*math.cos(phase), sign*0.5*a*math.sin(phase)) for sign in (1, -1)]
    rin, rout = [a*float(config[key]) for key in ("minidisk_inner_radius_in_a", "minidisk_outer_radius_in_a")]
    density, ambient = [float(config[key]) for key in ("minidisk_density", "minidisk_atmosphere")]
    soft = float(config["softening_radius"])
    divisor = float(config["mach"])**2*float(config["pressure_divisor"])
    errors = dict(rho=0.0, pressure=0.0, transport_vx=0.0, transport_vy=0.0)
    initial = rows(str(directory), "initial_slice")
    assert len(initial) == int(config["num_cells"])**2
    counts = [0, 0]
    for (x, y), row in initial.items():
        distances = [math.hypot(x-cx, y-cy) for cx, cy in centers]
        owner = next((i for i, r in enumerate(distances) if rin < r < rout), None)
        if owner is None:
            rho = ambient
            potential = -sum(mass/math.hypot(r, soft) for r in distances)
            r = math.hypot(x, y)
            scale = math.sqrt(2*mass/r)/r if r > 0.5*a+rout else 0.0
            vx, vy = -scale*y, scale*x
        else:
            counts[owner] += 1
            rho = density
            cx, cy = centers[owner]
            r = distances[owner]
            scale = math.sqrt(mass/r)/r
            vx, vy = -omega*cy-scale*(y-cy), omega*cx+scale*(x-cx)
            potential = -mass/math.hypot(r, soft)
        expected = dict(rho=rho, pressure=max(float(config["pressure_floor"]), -rho*potential/divisor),
                        transport_vx=vx, transport_vy=vy)
        for key, value in expected.items():
            norm = abs(value) if key in ("rho", "pressure") else math.sqrt(2*mass/a)
            errors[key] = max(errors[key], abs(row[key]-value)/max(norm, 1e-30))
    assert counts[0] == counts[1] and counts[0] > 0, counts
    assert max(errors.values()) < 1e-6, errors
    with open(Path(directory)/"leveldata_binary_pn_kitp_disk_benchmark_diagnostics.csv") as stream:
        evolved = [row for row in csv.DictReader(stream) if float(row["time"]) > 0]
    # Sailfish's initial host-only pressure differs deliberately from the subsequent reset.
    assert all(float(row["thermal_relative_error"]) < 1e-10 for row in evolved)
    for field in ("failed_recoveries", "floored_primitives", "conserved_resets"):
        assert int(config[field]) == 0, (field, config[field])
    print("Minidisk initial-data errors:", errors)
    print("Disk cells per body:", counts, "; no failed recoveries, floors, or resets")


if __name__ == "__main__":
    validate(sys.argv[1])
