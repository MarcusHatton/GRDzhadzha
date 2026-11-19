#!/usr/bin/env python3
"""Render a planar KITP final density slice, including MPI-split CSV outputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Circle
import numpy as np

from validate_benchmark import rows, summary
from validate_3d import checkpoint_header


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        help="Plot saved primitive density using run_dir's compatible metadata")
    parser.add_argument("--vmin", type=float, default=1e-6)
    parser.add_argument("--vmax", type=float, default=1.1)
    parser.add_argument("--zoom-vmin", type=float, default=1e-6)
    parser.add_argument("--zoom-vmax", type=float, default=1e-4)
    parser.add_argument("--cmap", choices=tuple(matplotlib.colormaps), default="viridis")
    parser.add_argument("--log-colorbar", action="store_true",
                        help="Label the colorbar in log10 of normalized density")
    args = parser.parse_args()
    if not (0 < args.vmin < args.vmax and 0 < args.zoom_vmin < args.zoom_vmax):
        parser.error("color limits must be positive and increasing")
    config = summary(args.run_dir)
    if int(config["num_z_cells"]) != 1:
        raise ValueError("this surface-density plot requires a planar run")
    n = int(config["num_cells"])
    dx = float(config["dx"])
    if args.checkpoint:
        references = sorted((args.run_dir/"checkpoints").glob("*.bin"))
        if not references:
            raise ValueError("run_dir must contain a checkpoint to verify configuration compatibility")
        with references[0].open("rb") as stream:
            reference = checkpoint_header(stream)
        with args.checkpoint.open("rb") as stream:
            header = checkpoint_header(stream)
            if header[:4] != reference[:4] or header[5:] != reference[5:]:
                raise ValueError("checkpoint configuration differs from run_dir")
            components, nx, nz, ghosts, time, _, count = header
            if components != 36 or nx != n or nz != 1:
                raise ValueError("unsupported planar checkpoint variable layout")
            values = np.fromfile(stream, dtype="<f8", count=count)
            if values.size != count or stream.read(1):
                raise ValueError("checkpoint size mismatch")
        state = values.reshape(nz+2*ghosts, n+2*ghosts, n+2*ghosts, components)
        # UserVariables.hpp: rho is the sixth of the final eleven GRHD fields.
        rho = state[ghosts, ghosts:ghosts+n, ghosts:ghosts+n, components-6].copy()
        x = y = (np.arange(n)+0.5-n/2)*dx
        config["final_binary_time"] = float(config["binary_time"]) + time
        config["final_orbits"] = time/float(config["binary_period"])
    else:
        data = rows(str(args.run_dir), "final_slice")
        x = sorted({key[0] for key in data})
        y = sorted({key[1] for key in data})
        if len(x) != n or len(y) != n or len(data) != n*n:
            raise ValueError("incomplete final slice")
        rho = np.array([[data[(xi, yi)]["rho"] for xi in x] for yi in y])
    rho /= float(config["rho_peak"])
    if not np.all(np.isfinite(rho) & (rho > 0)):
        raise ValueError("density contains nonpositive or nonfinite values")
    a = float(config["separation"])
    extent = [(x[0]-dx/2)/a, (x[-1]+dx/2)/a,
              (y[0]-dx/2)/a, (y[-1]+dx/2)/a]
    phase = float(config["binary_phase"]) + float(config["binary_angular_velocity"])*float(config["final_binary_time"])
    masses = [float(config["mass_1"]), float(config["mass_2"])]
    radii = [masses[1]/sum(masses), -masses[0]/sum(masses)]
    sink_size = float(config["sink_size"])
    orbits = float(config["final_orbits"])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.2))
    fig.subplots_adjust(left=0.065, right=0.92, bottom=0.15, top=0.80, wspace=0.40)
    setup = "Sailfish minidisks" if config.get("initial_data") == "minidisks" else "KITP"
    stage = "initial" if orbits == 0.0 else ("snapshot" if args.checkpoint else "final")
    fig.suptitle(setup + ": " + stage + " surface density", fontsize=18, y=0.96)
    fig.text(0.5, 0.895,
             "t / P_bin = {:.5f}    |    {} x {} cells    |    fixed circular binary".format(orbits, n, n),
             ha="center", fontsize=11)
    panels = [(axes[0], args.vmin, args.vmax, "Full domain", None),
              (axes[1], args.zoom_vmin, args.zoom_vmax, "Binary region", 1.25)]
    for ax, vmin, vmax, title, limit in panels:
        values = np.log10(rho) if args.log_colorbar else rho
        norm = (Normalize(np.log10(vmin), np.log10(vmax)) if args.log_colorbar
                else LogNorm(vmin=vmin, vmax=vmax))
        im = ax.imshow(values, origin="lower", extent=extent, interpolation="nearest",
                       cmap=args.cmap, norm=norm)
        for radius, mass in zip(radii, masses):
            bx, by = radius*np.cos(phase), radius*np.sin(phase)
            ax.plot(bx, by, "+", color="white", markersize=8, markeredgewidth=1.2)
            ax.add_patch(Circle((bx, by), sink_size*mass/a, fill=False,
                                edgecolor="white", linewidth=0.8, linestyle="--"))
        if limit:
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x/a$")
        ax.set_ylabel(r"$y/a$")
        ax.set_title(title, fontsize=13, pad=10)
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, extend="both")
        bar.set_label(r"$\log_{10}(\Sigma / \Sigma_0)$" if args.log_colorbar
                      else r"$\Sigma / \Sigma_0$ (log scale)", fontsize=10)
    ranges = "same" if (args.vmin, args.vmax) == (args.zoom_vmin, args.zoom_vmax) else "different"
    fig.text(0.5, 0.045,
             "White +: binary positions; dashed circles: sink radii. Panels use {} color ranges.\n"
             "Cell values are shown without spatial smoothing.".format(ranges), ha="center", fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.output), dpi=180, facecolor="white")
    plt.close(fig)
    print("output:", args.output)
    print("orbits:", orbits)
    print("density / Sigma0 min, max:", float(rho.min()), float(rho.max()))


if __name__ == "__main__":
    main()
