#!/usr/bin/env python3
"""Plot actual native-run CSV diagnostics and a near-equatorial density slice."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--evolved", action="store_true")
    args = parser.parse_args()
    files = sorted(args.run.glob("slice_*_rank0.csv"))
    if not files:
        raise SystemExit("No slice output found")
    last = files[-1].name.split("_rank")[0]
    data = np.concatenate([np.atleast_1d(np.genfromtxt(f, delimiter=",", names=True))
                           for f in sorted(args.run.glob(last+"_rank*.csv"))])
    data = np.sort(data, order=["y", "x"])
    x, y = np.unique(data["x"]), np.unique(data["y"])
    if len(data) != len(x)*len(y):
        raise ValueError("Incomplete or duplicated slice")
    shape = (len(y), len(x))
    dx = x[1]-x[0]
    extent = (x[0]-dx/2, x[-1]+dx/2, y[0]-dx/2, y[-1]+dx/2)
    # Read model values from the exact parameter record produced by GRTeclyn.
    params = {}
    for line in (args.run/"parameters_and_version.txt").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            params[key.strip()] = value.split("#",1)[0].strip()
    mass = float(params.get("hydro.bh_mass", "1.0"))
    rhoc = float(params.get("hydro.sonic_density", "1.e-8"))
    rc = float(params.get("hydro.sonic_radius", "8.0"))
    inner = float(params.get("hydro.inner_radius", "1.0"))
    x, y = x/mass, y/mass
    extent = tuple(v/mass for v in extent)
    radius = np.sqrt(data["x"]**2+data["y"]**2+data["z"]**2)
    mask = data["held"].astype(bool).reshape(shape)
    density = np.ma.array(np.log10(data["rho"].reshape(shape)/rhoc), mask=mask)
    error = np.ma.array((data["rho"]/data["rho_exact"]-1).reshape(shape)*100, mask=mask)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    im = axes[0,0].imshow(density, origin="lower", extent=extent, cmap="inferno", vmin=-0.3, vmax=1.5)
    fig.colorbar(im, ax=axes[0,0], label=r"$\log_{10}(\rho/\rho_s)$")
    stride = max(1,len(x)//16)
    vx = np.ma.array(data["transport_x"].reshape(shape),mask=mask)
    vy = np.ma.array(data["transport_y"].reshape(shape),mask=mask)
    axes[0,0].quiver(x[::stride], y[::stride], vx[::stride,::stride], vy[::stride,::stride],
                     color="white", scale=4, width=0.004)
    limit = max(1, np.percentile(abs(error.compressed()), 98))
    im = axes[0,1].imshow(error, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
    fig.colorbar(im, ax=axes[0,1], extend="both", label="Density departure from initial solution (%)")
    for ax in axes[0]:
        ax.add_patch(Circle((0,0),np.sqrt(max(0,4*mass**2-data['z'][0]**2))/mass,
                            fill=False, color="cyan", linestyle="--", label="Initial r=2M"))
        ax.add_patch(Circle((0,0),np.sqrt(max(0,inner**2-data['z'][0]**2))/mass,
                            facecolor="0.5", edgecolor="white", hatch="///", label="Held interior"))
        ax.set(xlabel="x / M", ylabel="y / M", aspect="equal")
    axes[0,0].legend(loc="upper right", fontsize=8)
    active = radius >= 2*mass
    order = np.argsort(radius[active])
    axes[1,0].plot(radius[active][order]/mass, data["rho_exact"][active][order]/rhoc, color="black", label="Michel reference")
    axes[1,0].scatter(radius[active]/mass,data["rho"][active]/rhoc,s=6,alpha=.4,color="#d64b30",label="Numerical slice")
    axes[1,0].set(xlabel="r / M",ylabel=r"$\rho/\rho_s$",yscale="log")
    axes[1,0].legend()
    history = np.atleast_1d(np.genfromtxt(args.run/"michel.csv", delimiter=",", names=True))
    mdot=4*np.pi*rc**2*rhoc*np.sqrt(mass/(2*rc))
    axes[1,1].plot(history["time"]/mass,history["mdot_r4"]/mdot,label="Inflow near r=4M")
    axes[1,1].plot(history["time"]/mass,history["inner_into_mask_flux"]/mdot,label="Into held interior")
    axes[1,1].plot(history["time"]/mass,-history["outer_outward_flux"]/mdot,label="Outer boundary inflow")
    axes[1,1].axhline(1,color="black",ls=":",label="Analytic rate")
    axes[1,1].set(xlabel="t / M",ylabel="Accretion rate / analytic rate")
    axes[1,1].legend(fontsize=8)
    evolved = params.get("hydro.evolve_metric", "false").lower() in ("1", "true")
    if args.evolved and not evolved:
        raise ValueError("--evolved contradicts the recorded run parameters")
    mode = "evolved CCZ4 metric, fixed gauge" if evolved else "fixed Kerr-Schild metric"
    fig.suptitle(f"GRTeclyn / GRHD: spherical accretion, t={data['time'][0]/mass:.3f} M\n"
                 f"{mode}; slice z={data['z'][0]/mass:.3f} M; {len(x)} cubed grid",fontsize=13)
    target = args.run/"michel_final.png"
    fig.savefig(target,dpi=160)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
