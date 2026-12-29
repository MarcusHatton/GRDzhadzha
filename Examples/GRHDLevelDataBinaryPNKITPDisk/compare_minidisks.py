#!/usr/bin/env python3
"""Compare planar minidisks in binary units on each code's native grid.

This is a morphology/primitive-density comparison, not a conserved GR mass
budget or a claim of convergence. Parameter differences are saved explicitly.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from make_2d_minidisk_movie import load_frame
from validate_benchmark import summary


def plain(value):
    if isinstance(value, bytes):
        return value.decode()
    return value.tolist() if hasattr(value, "tolist") else value


def sailfish_frame(path):
    with h5py.File(path) as f:
        config = {k: plain(v[()]) for k, v in f["__config__"].items()
                  if isinstance(v, h5py.Dataset) and v.size < 10}
        a = config["a"]
        xv, yv = f["x_vertices"][()]/a, f["y_vertices"][()]/a
        if not (np.allclose(xv, xv[:, :1]) and np.allclose(yv, yv[:1, :])):
            raise ValueError("requires an unrotated Cartesian Sailfish grid")
        x, y = (xv[:-1, 0]+xv[1:, 0])/2, (yv[0, :-1]+yv[0, 1:])/2
        density = f["mass_density"][()].T / config["minidisks_density"]
        time = float(f["__time__"][()])
        # Product time is in reporting units, which must be orbital periods.
        if config["tunits"] != -1 or config["mesh"] != "cartesian":
            raise ValueError("requires tunits=-1 and mesh=cartesian")
        if not np.all(np.isfinite(density)) or np.any(density <= 0):
            raise ValueError("invalid Sailfish density: " + str(path))
        if density.shape != (len(y), len(x)):
            raise ValueError("density/grid mismatch")
        for axis in (x, y):
            if not np.allclose(np.diff(axis), config["dx"]/a):
                raise ValueError("nonuniform or inconsistent grid")
        positions = [(float(f[f"M{i}_x"][()].item())/a,
                      float(f[f"M{i}_y"][()].item())/a) for i in (1, 2)]
    return time, density, x, y, positions, config


def metrics(density, x, y, positions, common_half):
    xx, yy = np.meshgrid(x, y)
    cell_area = (x[1]-x[0])*(y[1]-y[0])
    radius = np.minimum.reduce([np.hypot(xx-px, yy-py) for px, py in positions])
    common = (abs(xx) < common_half) & (abs(yy) < common_half)
    weights = density[common]*cell_area
    order = np.argsort(radius[common])
    cumulative = np.cumsum(weights[order])
    total = float(cumulative[-1])
    r90 = float(radius[common][order][np.searchsorted(cumulative, .9*total)])
    edges = np.linspace(0, .5, 26)
    counts = np.histogram(radius[common], bins=edges)[0]
    sums = np.histogram(radius[common], bins=edges, weights=density[common])[0]
    profile = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts>0)
    return dict(common_density_integral=total,
                full_density_integral=float(np.sum(density)*cell_area),
                common_mass_inside_0p3a=float(np.sum(weights[radius[common]<.3])),
                common_nearest_bh_r90=r90), (edges[:-1]+edges[1:])/2, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_dir", type=Path)
    parser.add_argument("grhd_manifest", type=Path)
    parser.add_argument("sailfish_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="Existing Sailfish: parameters differ")
    parser.add_argument("--times", type=float, nargs="+", default=[0, 1, 2, 5, 10])
    parser.add_argument("--time-tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    if args.times[0] != 0 or np.any(np.diff(args.times) <= 0) or args.time_tolerance <= 0:
        parser.error("times must start at zero and increase; tolerance must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    config = summary(args.metadata_dir)
    if config.get("initial_data") != "minidisks" or int(config["num_z_cells"]) != 1:
        raise ValueError("requires planar minidisk metadata")
    frames = json.loads(args.grhd_manifest.read_text())
    products = []
    for path in sorted(args.sailfish_dir.glob("prods.*.h5")):
        with h5py.File(path) as f:
            products.append((float(f["__time__"][()]), path))
    if not products:
        raise ValueError("no Sailfish products")
    period = float(config["binary_period"])
    a, n = float(config["separation"]), int(config["num_cells"])
    axis = (np.arange(n)+.5-n/2)*float(config["dx"])/a
    grhalf = float(config["domain_length"])/a/2
    rows, sources, profiles = [], [], []
    reference_config = None
    fig, axs = plt.subplots(2, len(args.times), figsize=(3.3*len(args.times), 7.5),
                            squeeze=False, layout="constrained")
    fig.get_layout_engine().set(h_pad=.12, w_pad=.04, hspace=.08)
    for col, requested in enumerate(args.times):
        gf = min(frames, key=lambda f: abs(f["orbits"]-requested))
        st, sp = min(products, key=lambda p: abs(p[0]-requested))
        gt, gd = load_frame(Path(gf["source"]), config)
        gt /= period
        if max(abs(gt-requested), abs(st-requested), abs(st-gt)) > args.time_tolerance:
            raise ValueError(f"unmatched output times at {requested}: {gt}, {st}")
        st, sd, sx, sy, spos, sc = sailfish_frame(sp)
        if reference_config is None:
            reference_config = sc
        elif sc != reference_config:
            changes = {key: [reference_config.get(key), value] for key, value in sc.items()
                       if reference_config.get(key) != value}
            raise ValueError(f"mixed Sailfish configurations at {sp}: {changes}")
        if sc["mass_ratio"] != 1 or sc["eccentricity"] != 0:
            raise ValueError("requires equal-mass circular binary")
        phase = float(config["binary_phase"])+float(config["binary_angular_velocity"])*(gt*period+float(config["binary_time"]))
        gpos = [(s*.5*np.cos(phase), s*.5*np.sin(phase)) for s in (1, -1)]
        # Compare the actual stored orbit, not an assumed plot orientation.
        expected = sorted([(s*.5*np.cos(2*np.pi*st), s*.5*np.sin(2*np.pi*st)) for s in (1,-1)])
        if not np.allclose(sorted(spos), expected, rtol=0, atol=1e-9):
            raise ValueError("Sailfish binary phase does not match the comparison convention")
        shalf = min(abs(sc["domain"][0]), abs(sc["domain"][1]))/sc["a"]
        common_half = min(grhalf, shalf)
        for row, (name, time, density, x, y, pos) in enumerate([
                ("GRDzhadzha", gt, gd, axis, axis, gpos),
                ("Sailfish", st, sd, sx, sy, spos)]):
            ax = axs[row, col]
            dx, dy = x[1]-x[0], y[1]-y[0]
            im = ax.imshow(np.log10(density), origin="lower", interpolation="nearest",
                           extent=(x[0]-dx/2,x[-1]+dx/2,y[0]-dy/2,y[-1]+dy/2),
                           cmap="magma", norm=Normalize(-3, .5))
            ax.set(xlim=(-grhalf, grhalf), ylim=(-grhalf, grhalf),
                   title=f"{name}: {time:.3f} orbits\n{len(x)} x {len(y)} cells", aspect="equal")
            ax.title.set_fontsize(11)
            if row == 1:
                ax.set_xlabel("x/a")
            ax.set_facecolor("#d0d0d0")
            if col == 0:
                ax.set_ylabel("y/a")
            for px, py in pos:
                ax.plot(px, py, "+", color="white", markersize=5)
            result, r, profile = metrics(density, x, y, pos, common_half)
            rows.append(dict(code=name,requested_orbits=requested,actual_orbits=time,
                             common_half_width=common_half,**result))
            profiles.append((name, requested, r, profile))
        sources.append(dict(requested_orbits=requested,grhd=gf["source"],sailfish=str(sp)))
    fig.colorbar(im, ax=axs, label=r"$\log_{10}(\Sigma/\Sigma_0)$", shrink=.8, extend="both")
    fig.suptitle(args.label + "\nNative grids; grey = outside saved domain", fontsize=12)
    fig.savefig(args.output/"density_comparison.png", dpi=160)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for name in ("GRDzhadzha", "Sailfish"):
        selected = [r for r in rows if r["code"] == name]
        initial = selected[0]["common_density_integral"]
        axs[0].plot([r["actual_orbits"] for r in selected],
                    [r["common_density_integral"]/initial for r in selected], "o-", label=name)
        axs[1].plot([r["actual_orbits"] for r in selected],
                    [r["common_nearest_bh_r90"] for r in selected], "o-", label=name)
        _, _, r, p = [v for v in profiles if v[0]==name][-1]
        axs[2].semilogy(r, p, label=name)
    axs[0].set(xlabel="Orbits", ylabel="Integral / initial integral", title="Density retained in common box")
    axs[1].set(xlabel="Orbits", ylabel="r90/a", title="90% radius to nearest BH")
    axs[2].set(xlabel="Distance to nearest BH / a", ylabel="Mean density / initial disk density",
               title=f"Radial profile at {args.times[-1]:g} orbits")
    for ax in axs:
        ax.legend(); ax.grid(alpha=.2)
    fig.suptitle(args.label + "\nPrimitive-density area integrals, not GR conserved mass")
    fig.savefig(args.output/"diagnostics_comparison.png", dpi=160)
    plt.close(fig)
    with (args.output/"metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    report = dict(label=args.label,grhd_config=config,sailfish_config=sc,sources=sources,
                  metrics=rows,definition="Integral of primitive density / Sigma0 over coordinate area / a^2; not conserved GR rest mass")
    (args.output/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
