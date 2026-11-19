#!/usr/bin/env python3
"""Check exported initial conditions and restart equivalence independently."""
import csv
import glob
import math
import sys
from pathlib import Path


def rows(directory, suffix):
    result = {}
    for path in glob.glob(str(Path(directory) / ("leveldata_binary_pn_kitp_disk_" + suffix + "*.csv"))):
        with open(path) as stream:
            for row in csv.DictReader(stream):
                row = {key: float(value) for key, value in row.items()}
                key = (row["x"], row["y"])
                if key in result:
                    raise ValueError("duplicate cell in slices; check for stale output files: " + str(path))
                result[key] = row
    if not result:
        raise RuntimeError("no slices in " + directory)
    return result


def summary(directory):
    with open(Path(directory) / "leveldata_binary_pn_kitp_disk_summary.txt") as stream:
        return dict(line.strip().split(" ", 1) for line in stream if line.strip())


def check_initial(directory):
    config = summary(directory)
    if config.get("initial_data", "kitp") != "kitp":
        raise ValueError("use validate_minidisks.py for minidisk initial data")
    if int(config["num_z_cells"]) != 1:
        raise ValueError("initial-profile validation requires a planar run")
    a = float(config["separation"])
    unit_v = math.sqrt(1.0 / a)
    divisor = float(config["pressure_divisor"])
    errors = dict(rho=0.0, pressure=0.0, transport_vx=0.0, transport_vy=0.0)
    initial = rows(directory, "initial_slice")
    assert len(initial) == int(config["num_cells"]) ** 2
    for row in initial.values():
        x, y = row["x"] / a, row["y"] / a
        r = math.hypot(x, y)
        phi = math.atan2(y, x)
        sigma = (1-1e-5) * math.exp(-(2.5/r)**12) + 1e-5 + 1e-10
        potential = -0.5 / math.sqrt((x-0.5)**2+y*y+0.05**2) - 0.5 / math.sqrt((x+0.5)**2+y*y+0.05**2)
        pressure = sigma * (-potential) / (a * 100 * divisor)
        vr = 1e-4 * math.sin(phi) * r * math.exp(-(r/3.5)**6)
        omega0 = math.sqrt(0.99 / r**3)
        vp = r * (1 + omega0**-4)**-0.25
        expected = dict(rho=sigma, pressure=pressure,
                        transport_vx=unit_v*(vr*math.cos(phi)-vp*math.sin(phi)),
                        transport_vy=unit_v*(vr*math.sin(phi)+vp*math.cos(phi)))
        for key, value in expected.items():
            scale = abs(value) if key in ("rho", "pressure") else unit_v
            errors[key] = max(errors[key], abs(row[key]-value)/max(scale, 1e-30))
    assert max(errors.values()) < 1e-6, errors
    with open(Path(directory) / "leveldata_binary_pn_kitp_disk_benchmark_diagnostics.csv") as stream:
        diagnostics = list(csv.DictReader(stream))
    assert max(float(r["thermal_relative_error"]) for r in diagnostics) < 1e-10
    assert int(config["failed_recoveries"]) == 0, config["failed_recoveries"]
    assert int(config["floored_primitives"]) == 0, config["floored_primitives"]
    assert int(config["conserved_resets"]) == 0, config["conserved_resets"]
    print("initial profile and thermal closure:", directory, errors)


def compare_restart(direct, restarted):
    a = rows(direct, "final_slice")
    b = rows(restarted, "final_slice")
    assert a.keys() == b.keys()
    error = 0.0
    for key in a:
        for field in ("rho", "pressure", "D", "Sx", "Sy", "tau"):
            error = max(error, abs(a[key][field]-b[key][field]) / max(abs(a[key][field]), 1e-12))
    assert error < 1e-8, error
    print("restart relative error:", error)


if __name__ == "__main__":
    check_initial(sys.argv[1])
    if len(sys.argv) == 3:
        compare_restart(sys.argv[1], sys.argv[2])
