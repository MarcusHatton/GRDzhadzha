#!/usr/bin/env python3
"""Plot actual binary KITP columns; initial puncture markers are not horizons."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    params = {}
    for line in (args.run/"parameters_and_version.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            params[k.strip()] = v.strip()
    plus, minus = (float(params["two_punctures.offset_"+s]) for s in ("plus", "minus"))
    a = plus-minus
    sigma = float(params["kitp.surface_density"])
    paths = sorted(args.run.glob("binary_columns_*.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), constrained_layout=True)
    for ax, path in zip(axes, (paths[0], paths[-1])):
        data = np.genfromtxt(path, names=True, delimiter=",")
        data = np.sort(data, order=["y", "x"])
        x, y = np.unique(data["x"])/a, np.unique(data["y"])/a
        assert len(data) == len(x)*len(y)
        dx = x[1]-x[0]
        im = ax.imshow(np.log10(data["sigma_coordinate"].reshape(len(y),len(x))/sigma),
                       origin="lower", cmap="inferno", vmin=-3, vmax=.5,
                       extent=(x[0]-dx/2,x[-1]+dx/2,y[0]-dx/2,y[-1]+dx/2))
        ax.scatter([minus/a,plus/a],[0,0],marker="x",color="cyan",s=35,
                   label="Initial puncture positions")
        ax.set(xlabel="x / a", ylabel="y / a", title=f"t = {data['time'][0]:.3f} M")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.colorbar(im, ax=axes, label=r"$\log_{10}[(\int\rho\,dz)/\Sigma_0]$", shrink=.8)
    fig.suptitle("GRTeclyn + GRHD: KITP around an evolved NR binary\n"
                 "Uniform-grid startup test; horizons unresolved")
    target=args.run/"binary_kitp_density.png"
    fig.savefig(target,dpi=160,bbox_inches="tight")
    plt.close(fig)
    print(target)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), constrained_layout=True)
    for ax, plane, ordinate, fixed in zip(axes, ("xy", "xz"), ("y", "z"), ("z", "y")):
        latest = max(args.run.glob(f"binary_{plane}_*_rank*.csv"))
        stem = latest.name.split("_rank")[0]
        data = np.concatenate([np.atleast_1d(np.genfromtxt(p, names=True, delimiter=","))
                               for p in sorted(args.run.glob(stem+"_rank*.csv"))])
        data = np.sort(data, order=[ordinate, "x"])
        x, y = np.unique(data["x"])/a, np.unique(data[ordinate])/a
        assert len(data) == len(x)*len(y)
        dx, dy = x[1]-x[0], y[1]-y[0]
        im = ax.imshow(np.log10(data["rho"].reshape(len(y),len(x))*a/sigma),
                       origin="lower", cmap="inferno", vmin=-3, vmax=.5,
                       extent=(x[0]-dx/2,x[-1]+dx/2,y[0]-dy/2,y[-1]+dy/2))
        ax.set(xlabel="x / a", ylabel=f"{ordinate} / a",
               title=f"{fixed}/a = {data[fixed][0]/a:.3f}; t = {data['time'][0]:.3f} M")
    fig.colorbar(im, ax=axes, label=r"$\log_{10}(\rho a/\Sigma_0)$", shrink=.8)
    fig.suptitle("Binary KITP: near-central volume-density slices\n"
                 "Uniform-grid startup test; horizons unresolved")
    target = args.run/"binary_kitp_slices.png"
    fig.savefig(target,dpi=160,bbox_inches="tight")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
