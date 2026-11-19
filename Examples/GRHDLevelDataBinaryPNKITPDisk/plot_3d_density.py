#!/usr/bin/env python3
"""Plot a KITP 3D column-density map and meridional volume-density slice."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from validate_benchmark import summary
from validate_3d import read_rows


def image_grid(data, field, dx, a):
    xs = sorted({key[0] for key in data})
    ys = sorted({key[1] for key in data})
    if len(data) != len(xs)*len(ys):
        raise ValueError("incomplete projection")
    values = np.array([[data[(x, y)][field] for x in xs] for y in ys])
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("invalid density")
    extent = [(xs[0]-dx/2)/a, (xs[-1]+dx/2)/a,
              (ys[0]-dx/2)/a, (ys[-1]+dx/2)/a]
    return values, extent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("initial", "final"), default="final")
    parser.add_argument("--log-min", type=float, default=-3.0)
    parser.add_argument("--log-max", type=float, default=0.5)
    parser.add_argument("--cmap", choices=tuple(matplotlib.colormaps), default="magma")
    args = parser.parse_args()
    if not np.isfinite([args.log_min, args.log_max]).all() or args.log_min >= args.log_max:
        parser.error("logarithmic color limits must be finite and increasing")
    config = summary(args.run_dir)
    n, nz = int(config["num_cells"]), int(config["num_z_cells"])
    if nz <= 1:
        parser.error("requires a 3D run")
    a, dx = float(config["separation"]), float(config["dx"])
    sigma0 = float(config["rho_peak"])
    columns = read_rows(args.run_dir, args.stage+"_columns", ("x", "y"))
    plane = read_rows(args.run_dir, args.stage+"_xz", ("x", "z"))
    if len(columns) != n*n or len(plane) != n*nz:
        raise ValueError("unexpected projection size")
    sigma, xy_extent = image_grid(columns, "sigma", dx, a)
    rho, xz_extent = image_grid(plane, "rho", dx, a)
    time = next(iter(columns.values()))["time"]
    orbits = time/float(config["binary_period"])
    y = next(iter(plane.values()))["y"]/a
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    setup = "Minidisks" if config.get("initial_data") == "minidisks" else "KITP"
    fig.suptitle("{} 3D: {} density, t/P = {:.5f}\n{} x {} x {} cells".format(
        setup, args.stage, orbits, n, n, nz), fontsize=14)
    panels = ((sigma/sigma0, xy_extent, r"$\log_{10}(\Sigma/\Sigma_0)$", "Column density", "y/a"),
              (rho*a/sigma0, xz_extent, r"$\log_{10}[\rho/(\Sigma_0/a)]$",
               "Vertical slice: y/a = {:.4f}".format(y), "z/a"))
    for ax, (data, extent, label, title, ylabel) in zip(axes, panels):
        im = ax.imshow(np.log10(data), origin="lower", extent=extent, cmap=args.cmap,
                       interpolation="nearest", norm=Normalize(args.log_min, args.log_max))
        ax.set(xlabel="x/a", ylabel=ylabel, title=title, aspect="equal")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label=label, extend="both")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.output), dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
