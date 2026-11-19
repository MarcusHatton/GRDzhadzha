#!/usr/bin/env python3
"""Visualize the actual near-equatorial and meridional torus slice output."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def read_plane(root, plane):
    files = sorted(root.glob(f"torus_{plane}_*_rank0.csv"))
    prefix = files[-1].name.split("_rank")[0]
    rows = np.concatenate([np.atleast_1d(np.genfromtxt(f, names=True, delimiter=","))
                           for f in sorted(root.glob(prefix+"_rank*.csv"))])
    vertical = "y" if plane == "xy" else "z"
    rows = np.sort(rows, order=[vertical, "x"])
    x, y = np.unique(rows["x"]), np.unique(rows[vertical])
    if len(rows) != len(x)*len(y):
        raise ValueError("Incomplete slice")
    return rows, x, y, (len(y), len(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    params = {}
    for line in (args.run/"parameters_and_version.txt").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            params[key.strip()] = value.strip()
    mass = float(params["hydro.bh_mass"])
    inner = float(params["hydro.inner_radius"])/mass
    peak = float(params["hydro.torus_density"])
    evolved = params["hydro.evolve_metric"].lower() in ("true", "1")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for row, plane in enumerate(("xy", "xz")):
        data, x, y, shape = read_plane(args.run, plane)
        x, y = x/mass, y/mass
        dx = x[1]-x[0]
        extent = (x[0]-dx/2, x[-1]+dx/2, y[0]-dx/2, y[-1]+dx/2)
        mask = data["held"].astype(bool).reshape(shape)
        offset = data["z" if plane == "xy" else "y"][0]/mass
        for col, key in enumerate(("rho_reference", "rho")):
            ax = axes[row,col]
            density = np.ma.array(np.log10(data[key].reshape(shape)/peak), mask=mask)
            im = ax.imshow(density, origin="lower", extent=extent, cmap="inferno", vmin=-4, vmax=0.1)
            ax.add_patch(Circle((0,0),np.sqrt(max(0,4-offset**2)),fill=False,ls="--",ec="cyan",lw=1,label="Initial r=2M"))
            ax.add_patch(Circle((0,0),np.sqrt(max(0,inner**2-offset**2)),fc="0.5",ec="white",hatch="///",label="Held interior"))
            ax.set(xlabel="x / M",ylabel=("y" if plane=="xy" else "z")+" / M",aspect="equal")
            ax.set_title(("Initial" if col==0 else f"t = {data['time'][0]/mass:.2f} M")+
                         f" ({plane}, offset {offset:.3f} M)",fontsize=11)
        if plane == "xy":
            stride=max(1,len(x)//16)
            velocity_mask=mask | (data["rho"].reshape(shape)<.01*peak)
            vx=np.ma.array(data["transport_x"].reshape(shape),mask=velocity_mask)
            vy=np.ma.array(data["transport_y"].reshape(shape),mask=velocity_mask)
            axes[0,1].quiver(x[::stride],y[::stride],vx[::stride,::stride],vy[::stride,::stride],color="white",scale=6,width=.004)
            axes[0,0].legend(loc="upper right",fontsize=8)
    fig.colorbar(im,ax=axes,label=r"$\log_{10}(\rho/\rho_{\rm peak,0})$",shrink=.8)
    mode="evolved CCZ4 spacetime, fixed gauge" if evolved else "fixed Schwarzschild spacetime"
    grid = params["amr.n_cell"].replace(" ", " x ")
    fig.suptitle("GRTeclyn / GRHD: single-hole rotating torus\n"+mode+"; "+grid,fontsize=13)
    target=args.run/"torus_density.png"
    fig.savefig(target,dpi=160,bbox_inches="tight")
    plt.close(fig)
    h=np.atleast_1d(np.genfromtxt(args.run/"torus.csv",names=True,delimiter=","))
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for key,label in (("active_mass","Rest mass"),("angular_momentum","Angular momentum")):
        axes[0,0].plot(h["time"]/mass,100*(h[key]/h[key][0]-1),label=label)
    axes[0,0].set(ylabel="Change from run start (%)")
    axes[0,0].legend()
    for key,label in (("r_mean","Mean R"),("r90","R90"),("z_rms","RMS thickness")):
        axes[0,1].plot(h["time"]/mass,100*(h[key]/h[key][0]-1),label=label)
    axes[0,1].set(ylabel="Morphology change (%)")
    axes[0,1].legend()
    axes[1,0].plot(h["time"]/mass,100*h["rho_relative_l1"])
    axes[1,0].set(ylabel="Density departure L1 (%)")
    axes[1,1].plot(h["time"]/mass,h["ham_disk_max"])
    axes[1,1].set(ylabel="Max |Hamiltonian| in initial dense disk")
    for ax in axes.flat: ax.set(xlabel="t / M")
    fig.suptitle("Short startup test: not a full orbit")
    fig.savefig(args.run/"torus_diagnostics.png",dpi=160)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
