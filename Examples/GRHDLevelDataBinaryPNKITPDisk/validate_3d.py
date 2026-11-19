#!/usr/bin/env python3
"""Check 3D column normalization, vertical symmetry, and full restart states."""
import argparse
import array
import csv
import glob
import math
from pathlib import Path
import struct
import sys

from validate_benchmark import summary


def read_rows(directory, suffix, coordinates):
    result = {}
    for path in glob.glob(str(Path(directory)/("leveldata_binary_pn_kitp_disk_"+suffix+"_rank*.csv"))):
        with open(path) as stream:
            for row in csv.DictReader(stream):
                values = {key: float(value) for key, value in row.items()}
                key = tuple(values[name] for name in coordinates)
                if key in result:
                    raise ValueError("duplicate output coordinate in " + path)
                result[key] = values
    if not result:
        raise ValueError("no output for " + suffix)
    return result


def indexed_grid(rows, shape, dx):
    """Identify cells by index; reflected floating-point coordinates can differ."""
    result = {}
    for coordinates, row in rows.items():
        if len(coordinates) != len(shape):
            raise ValueError("coordinate dimension does not match the grid")
        indices = []
        for coordinate, size in zip(coordinates, shape):
            index = round(coordinate/dx + (size-1)/2)
            expected = (index + 0.5 - size/2)*dx
            if not 0 <= index < size or abs(coordinate-expected) > 1e-8*dx:
                raise ValueError("coordinate is not on the expected cell-centered grid")
            indices.append(index)
        key = tuple(indices)
        if key in result:
            raise ValueError("duplicate grid cell")
        result[key] = row
    return result


def vertical_reflection_error(plane, nz):
    odd_fields = ("vz", "Sz")
    peaks = {field: max(abs(row[field]) for row in plane.values())
             for field in odd_fields}
    error = 0.0
    for (i, k), row in plane.items():
        mirror = plane[(i, nz-1-k)]
        for field in ("rho", "pressure", "D", "Sx", "Sy", "tau", "vx", "vy"):
            scale = max(abs(row[field]), abs(mirror[field]), 1e-30)
            error = max(error, abs(row[field]-mirror[field])/scale)
        for field in odd_fields:
            # At a zero crossing, permit roundoff of 1e-12 of the field peak
            # when the caller applies the 1e-6 relative-error threshold.
            scale = max(abs(row[field]), abs(mirror[field]), 1e-6*peaks[field], 1e-30)
            error = max(error, abs(row[field]+mirror[field])/scale)
    return error


def validate_vertical_diode(diagnostics):
    for row in diagnostics:
        for field in ("top_net_out", "bottom_net_out"):
            flux = float(row[field])
            assert math.isfinite(flux) and flux >= 0.0, (field, flux)


def validate(directory):
    config = summary(directory)
    a = float(config["separation"])
    n, nz = int(config["num_cells"]), int(config["num_z_cells"])
    if nz <= 1:
        raise ValueError("expected a 3D run")
    rho_floor = float(config["rho_floor"])
    dx = float(config["dx"])
    sigma0 = float(config["rho_peak"])
    columns = read_rows(directory, "initial_columns", ("x", "y"))
    assert len(columns) == n*n
    error = 0.0
    for (x, y), row in columns.items():
        r = math.hypot(x, y)/a
        target = sigma0*((1-1e-5)*math.exp(-(2.5/r)**12)+1e-5) + rho_floor*nz*dx
        error = max(error, abs(row["sigma"]-target)/target)
    assert error < 1e-8, error
    symmetry = 0.0
    for suffix in ("initial_xz", "final_xz"):
        plane = indexed_grid(read_rows(directory, suffix, ("x", "z")), (n, nz), dx)
        assert len(plane) == n*nz
        symmetry = max(symmetry, vertical_reflection_error(plane, nz))
    assert symmetry < 1e-6, symmetry
    with open(Path(directory)/"leveldata_binary_pn_kitp_disk_benchmark_diagnostics.csv") as stream:
        diagnostics = list(csv.DictReader(stream))
    assert diagnostics
    if config.get("vertical_boundary") == "no_inflow_numerical_flux":
        assert config.get("vertical_flux_diagnostic") == "reconstructed_face"
        validate_vertical_diode(diagnostics)
    thermal = max(float(row["thermal_relative_error"]) for row in diagnostics)
    assert thermal < 1e-10, thermal
    assert int(config["failed_recoveries"]) == 0, config["failed_recoveries"]
    with open(Path(directory)/"leveldata_binary_pn_kitp_disk_floor_audit.txt") as stream:
        audit = dict(line.split() for line in stream if line.strip())
    added = float(audit["added_mass_fraction"])
    max_changed = float(audit["max_changed_D_in_floor_units"])
    # A stratified atmosphere can cross the floor. Reject appreciable mass
    # injection or changes to cells significantly denser than the floor.
    assert 0 <= added < 1e-8, added
    assert 0 <= max_changed < 1.01, max_changed
    assert float(audit["removed_mass"]) == 0, audit["removed_mass"]
    print("3D column normalization relative error:", error)
    print("3D vertical reflection error:", symmetry)
    print("thermal closure error:", thermal)
    print("floor events:", config["floored_primitives"])
    print("gross floor-added mass / initial mass:", added)
    print("largest floor-modified D / rho_floor:", max_changed)


def checkpoint_header(stream):
    def read(fmt):
        return struct.unpack("<"+fmt, stream.read(struct.calcsize("<"+fmt)))
    if stream.read(8) != b"KITPCHK1":
        raise ValueError("not a KITP checkpoint")
    version, components, n, nz, ghosts, steps, frame = read("Iiiiiii")
    if version != 1 or sys.byteorder != "little":
        raise ValueError("unsupported checkpoint format or host endianness")
    time, output_time, checkpoint_time = read("ddd")
    read("QQQQ")
    read("dddddddQQQ")
    signature = stream.read(read("Q")[0])
    count = read("Q")[0]
    if count != components*(n+2*ghosts)**2*(nz+2*ghosts):
        raise ValueError("invalid checkpoint size")
    return (components, n, nz, ghosts, time, signature, count)


def compare_checkpoints(first, second):
    error = 0.0
    with open(first, "rb") as left, open(second, "rb") as right:
        metadata = checkpoint_header(left)
        assert metadata == checkpoint_header(right), "checkpoint metadata differ"
        remaining = metadata[-1]
        while remaining:
            count = min(65536, remaining)
            a, b = array.array("d"), array.array("d")
            a.fromfile(left, count)
            b.fromfile(right, count)
            for x, y in zip(a, b):
                assert math.isfinite(x) and math.isfinite(y)
                error = max(error, abs(x-y)/max(abs(x), abs(y), 1e-20))
            remaining -= count
        assert left.read(1) == b"" and right.read(1) == b""
    assert error < 1e-8, error
    print("full checkpoint relative error (all components and ghost cells):", error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?")
    parser.add_argument("--checkpoints", nargs=2)
    args = parser.parse_args()
    if args.directory:
        validate(args.directory)
    if args.checkpoints:
        compare_checkpoints(*args.checkpoints)
    if not (args.directory or args.checkpoints):
        parser.error("provide a run directory or two checkpoints")
