#!/usr/bin/env python3
"""Compare matched Cartesian 2D outputs in binary units, without resampling."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from validate_benchmark import rows, summary


def compare(grhd_dir, product, initial):
    config = summary(grhd_dir)
    if config["benchmark"] != "sailfish" or int(config["num_z_cells"]) != 1:
        raise ValueError("comparison requires the planar Sailfish preset")
    a = float(config["separation"])
    unit_v = np.sqrt(1.0 / a)
    length = float(config["domain_length"]) / a
    n = int(config["num_cells"])
    grhd = rows(grhd_dir, "initial_slice" if initial else "final_slice")
    if len(grhd) != n*n:
        raise ValueError("incomplete GRHD slice")
    with h5py.File(str(product), "r") as source:
        reference_time = float(source["__time__"][()])
        grhd_time = 0.0 if initial else float(config["final_orbits"])
        if abs(reference_time - grhd_time) > 1e-12:
            raise ValueError("orbital times differ: {} vs {}".format(grhd_time, reference_time))
        xv = source["x_vertices"][()]
        yv = source["y_vertices"][()]
        x = 0.25*(xv[:-1, :-1]+xv[1:, :-1]+xv[:-1, 1:]+xv[1:, 1:])
        y = 0.25*(yv[:-1, :-1]+yv[1:, :-1]+yv[:-1, 1:]+yv[1:, 1:])
        if x.shape != (n, n):
            raise ValueError("grid shapes differ")
        keys = {"rho": "mass_density", "pressure": "gas_pressure",
                "transport_vx": "x_velocity", "transport_vy": "y_velocity"}
        reference = {key: source[value][()] for key, value in keys.items()}
        actual = {key: np.full((n, n), np.nan) for key in keys}
        for row in grhd.values():
            i = round(((row["x"]/a)+length/2)*n/length - 0.5)
            j = round(((row["y"]/a)+length/2)*n/length - 0.5)
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError("cell outside reference grid")
            if max(abs(x[i, j]-row["x"]/a), abs(y[i, j]-row["y"]/a)) > 1e-12:
                raise ValueError("cell centers differ")
            for key in keys:
                unit = 1.0 if key == "rho" else unit_v**2 if key == "pressure" else unit_v
                actual[key][i, j] = row[key]/unit
        for key in keys:
            if not (np.all(np.isfinite(actual[key])) and np.all(np.isfinite(reference[key]))):
                raise ValueError("nonfinite or missing field: " + key)
        result = {"orbits": reference_time, "source": str(product), "regions": {}}
        radius = np.hypot(x, y)
        masks = {"all": np.ones((n, n), dtype=bool), "cavity_r_lt_2a": radius < 2,
                 "disk_2a_to_5a": (radius >= 2) & (radius < 5)}
        for region, mask in masks.items():
            metrics = {}
            for key in keys:
                error = np.abs(actual[key][mask]-reference[key][mask])
                if key in ("rho", "pressure"):
                    metrics[key + "_relative_L1"] = float(np.sum(error)/np.sum(np.abs(reference[key][mask])))
                else:
                    metrics[key + "_mean_absolute_in_aOmega"] = float(np.mean(error))
            result["regions"][region] = metrics
        if initial:
            for key in ("rho", "pressure"):
                error = np.max(np.abs(actual[key]-reference[key])/np.maximum(np.abs(reference[key]), 1e-30))
                if error > 2e-5:
                    raise ValueError("initial {} mismatch: {}".format(key, error))
            for key in ("transport_vx", "transport_vy"):
                if np.max(np.abs(actual[key]-reference[key])) > 1e-12:
                    raise ValueError("initial velocity mismatch: " + key)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grhd_dir")
    parser.add_argument("sailfish_dir")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    products = sorted(Path(args.sailfish_dir).glob("prods.*.h5"))
    if len(products) < 2:
        raise ValueError("need initial and evolved Sailfish products")
    report = {"initial": compare(args.grhd_dir, products[0], True),
              "evolved": compare(args.grhd_dir, products[-1], False)}
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if args.report:
        args.report.write_text(encoded + "\n")


if __name__ == "__main__":
    main()
