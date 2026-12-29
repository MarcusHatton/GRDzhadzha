#!/usr/bin/env python3
"""Read-only, configuration-matched diagnostics for a partially restored sink sweep."""
import argparse
import csv
import json
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from audit_minidisk_sinks import binary_units, canonical_config, decay_fit
from minidisk_spiral_profiles import load_profiles


SETTINGS = ("0.1", "0.5", "1.0", "2.0")
COLORS = ("#1764ab", "#e18116", "#299453", "#a23a9b")


def full_config(group):
    result = {}
    for key, dataset in group.items():
        if isinstance(dataset, h5py.Group):
            result[key] = full_config(dataset)
            continue
        value = dataset[()]
        result[key] = value.decode() if isinstance(value, bytes) else value.tolist()
    result.pop("outdir", None)
    return canonical_config(result)


def signature(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns)


def stable_stamp(path):
    stamp = signature(path)
    if time.time_ns() - stamp[1] < 60_000_000_000:
        raise ValueError("file modified in the last minute; may still be syncing")
    return stamp


def verify_stamp(path, stamp):
    if signature(path) != stamp:
        raise ValueError("file changed during read")


def cumulative_trapezoid(values, t):
    return np.r_[0., np.cumsum(.5*(values[1:]+values[:-1])*np.diff(t))]


def read_history(path, expected):
    stamp = stable_stamp(path)
    with h5py.File(path) as f:
        if full_config(f["config"]) != expected:
            raise ValueError("checkpoint configuration mismatch")
        names = ("time", "Mdisk", "Mdot1", "Mdot2")
        data = {key: f["timeseries/"+key][()] for key in names}
    verify_stamp(path, stamp)
    t, mass = data["time"], data["Mdisk"]
    if len(t) < 2 or any(v.shape != t.shape or not np.all(np.isfinite(v)) for v in data.values()):
        raise ValueError("invalid time-series arrays")
    if np.any(np.diff(t) <= 0) or np.any(mass <= 0):
        raise ValueError("nonmonotone time or nonpositive mass")
    units = binary_units(expected)
    data["orbits"] = t*units["reported_time_to_orbits"]
    data["sink_per_orbit"] = (data["Mdot1"]+data["Mdot2"])*units["period"]
    return data, dict(path=str(path),bytes=stamp[0],mtime_ns=stamp[1])


def check_history_mass(history, samples):
    for sample in samples:
        time = sample["orbits"]
        i = int(np.argmin(abs(history["orbits"]-time)))
        if abs(history["orbits"][i]-time) > 1e-8:
            raise ValueError("checkpoint does not contain the product's actual sample time")
        if not np.isclose(history["Mdisk"][i],sample["mass"],rtol=1e-8,atol=1e-12):
            raise ValueError("checkpoint history disagrees with integrated snapshot mass")


def inventory(root):
    runs, skipped = [], []
    baseline = None
    for setting, color in zip(SETTINGS, COLORS):
        directory = root/("sink_"+setting+"M_Cart")
        anchor = directory/"prods.0010.h5"
        stamp = stable_stamp(anchor)
        with h5py.File(anchor) as f:
            expected = full_config(f["__config__"])
        verify_stamp(anchor, stamp)
        common = {k:v for k,v in expected.items() if k != "sink_size"}
        if baseline is None:
            baseline = common
        if common != baseline or expected["sink_size"] != float(setting):
            raise ValueError("one-orbit anchors do not define a matched sink sweep")
        products = {}
        for path in sorted(directory.glob("prods.*.h5")):
            try:
                stamp = stable_stamp(path)
                with h5py.File(path) as f:
                    if full_config(f["__config__"]) != expected:
                        raise ValueError("product configuration mismatch")
                    t = float(f["__time__"][()])*binary_units(expected)["reported_time_to_orbits"]
                    index = int(path.stem.split(".")[1])
                    if abs(t-index/10) > 1e-4:
                        raise ValueError("unexpected product time")
                    if f["mass_density"].shape != (2000,2000):
                        raise ValueError("unexpected grid shape")
                verify_stamp(path, stamp)
                products[index] = dict(path=str(path),orbits=t,bytes=stamp[0],mtime_ns=stamp[1])
            except (OSError, ValueError, KeyError) as exc:
                skipped.append(dict(path=str(path),reason=str(exc)))
        # Matching input parameters do not prove that files came from the same run.
        # Check actual trajectory samples before accepting a checkpoint history.
        anchors=[]
        for index in sorted(set((10,30,max(products)))):
            entry=products[index];path=Path(entry["path"])
            stamp=(entry["bytes"],entry["mtime_ns"]);verify_stamp(path,stamp)
            with h5py.File(path) as f:
                rho=f["mass_density"][()]
                if not np.all(np.isfinite(rho)) or np.any(rho<=0):
                    raise ValueError(f"invalid density in {path}")
                mass=float(rho.sum()*expected["dx"]**2)
            verify_stamp(path,stamp)
            anchors.append(dict(path=str(path),orbits=entry["orbits"],mass=mass))
        for path in sorted(directory.glob("chkpt.*.h5"), reverse=True):
            try:
                history, provenance = read_history(path, expected)
                check_history_mass(history,anchors)
                break
            except (OSError, ValueError, KeyError) as exc:
                skipped.append(dict(path=str(path),reason=str(exc)))
        else:
            raise ValueError(f"no readable matching history in {directory}")
        runs.append(dict(setting=setting,color=color,config=expected,units=binary_units(expected),
                         products=products,history=history,checkpoint=provenance,mass_checks=anchors))
        print(setting, "matching products",len(products),"history orbits",history["orbits"][-1],flush=True)
    return runs, skipped


def label(run):
    return f'$r_s/a={run["units"]["rs1_a"]:g}$'


def histories_plot(runs, output):
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    rows = []
    for run in runs:
        h=run["history"]; t=h["orbits"]; m=h["Mdisk"]; rate=h["sink_per_orbit"]
        kw=dict(color=run["color"],label=label(run))
        axes[0,0].semilogy(t,m/m[0],**kw)
        mask=t>=.5
        axes[0,1].semilogy(t[mask],rate[mask]/m[mask],**kw)
        # Exclude the initial sink turn-on, which the 0.1-orbit sampling cannot resolve.
        mask=t>=1-1e-4
        tx=t[mask]; mx=m[mask]; rx=rate[mask]
        accreted=cumulative_trapezoid(rx,tx)
        axes[1,0].plot(tx,accreted/mx[0],**kw)
        residual=(mx[0]-mx-accreted)/mx[0]
        axes[1,1].plot(tx,residual,**kw)
        fit=decay_fit(t,m,2,5)
        if fit is None:
            raise ValueError("history does not cover the common 2-5 orbit fitting window")
        cut=(t>=2-1e-4)&(t<=5+1e-4)
        x=t[cut]; drain=rate[cut]/m[cut]
        mean_drain=float(cumulative_trapezoid(drain,x)[-1]/(x[-1]-x[0]))
        rows.append(dict(setting=run["setting"],rs_a=run["units"]["rs1_a"],
                         last_orbit=float(t[-1]),mass_fraction_final=float(m[-1]/m[0]),
                         mass_fraction_7orbit=float(np.interp(7,t,m)/m[0]),
                         depletion_k_per_orbit=fit["k_per_orbit"],sink_drain_per_orbit=mean_drain,
                         log_mass_fit_rms=fit["log_mass_rms"],
                         mass_budget_residual_final=float(residual[-1])))
        early=decay_fit(t,m,1,2)
        cut=(t>=1-1e-4)&(t<=2+1e-4)
        x=t[cut];drain=rate[cut]/m[cut]
        rows[-1].update(early_depletion_k_per_orbit=early["k_per_orbit"],
                        early_sink_drain_per_orbit=float(cumulative_trapezoid(drain,x)[-1]/(x[-1]-x[0])),
                        early_log_mass_fit_rms=early["log_mass_rms"])
        np.savez_compressed(output/("history_sink_"+run["setting"]+".npz"),**h)
    axes[0,0].set(ylabel="$M_{grid}/M_{grid}(0)$",title="Total grid mass")
    axes[0,1].set(ylabel="$P (\\dot M_1+\\dot M_2)/M_{grid}$",title="Fractional sink accretion rate")
    axes[1,0].set(ylabel="Accreted mass / grid mass at orbit 1",title="Integrated sink accretion since orbit 1")
    axes[1,1].set(ylabel="Unaccounted depletion / grid mass at orbit 1",title="Mass decrease minus integrated sink accretion")
    for ax in axes.flat:
        ax.set(xlabel="Binary orbits");ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle("Matched Newtonian sink sweep: 2000 x 2000, inviscid, Mach 10\n"
                 "Residual includes boundary exchange, numerical changes and 0.1-orbit quadrature error")
    fig.savefig(output/"mass_and_accretion.png",dpi=160);plt.close(fig)
    with (output/"rates.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    rs=np.array([r["rs_a"] for r in rows])
    for ax,prefix,window in zip(axes,("early_",""),("1-2","2-5")):
        k=np.array([r[prefix+"depletion_k_per_orbit"] for r in rows])
        drain=np.array([r[prefix+"sink_drain_per_orbit"] for r in rows])
        ax.plot(rs,k,"o-",label="Grid-mass log-slope")
        ax.plot(rs,drain,"s--",label="Mean fractional sink rate")
        ax.set(xlabel="Sink kernel radius / a",ylabel="Fractional rate per binary orbit",
               yscale="log",title=f"Orbits {window}")
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Sink-size dependence: early evolution versus later depletion\nDescriptive rates, not calibrated spiral alpha; no exponential law assumed")
    fig.savefig(output/"sink_size_dependence.png",dpi=160);plt.close(fig)
    return rows


def density_plots(runs, indices, output, used):
    fig,axes=plt.subplots(len(runs),len(indices),figsize=(13,11),layout="constrained")
    zoom,zaxes=plt.subplots(1,4,figsize=(15,4.4),layout="constrained")
    for i,run in enumerate(runs):
        for j,index in enumerate(indices):
            entry=run["products"][index];path=Path(entry["path"])
            stamp=(entry["bytes"],entry["mtime_ns"]);verify_stamp(path,stamp)
            with h5py.File(path) as f:
                a=run["config"]["a"];sigma0=run["config"]["minidisks_density"]
                rho=f["mass_density"][()]/sigma0
                xv=f["x_vertices"][:,0]/a;yv=f["y_vertices"][0,:]/a
                bodies=[(float(f[f"M{b}_x"][()].item())/a,float(f[f"M{b}_y"][()].item())/a) for b in (1,2)]
            verify_stamp(path,stamp)
            if not np.all(np.isfinite(rho)) or np.any(rho<=0):
                raise ValueError(f"invalid density in {path}")
            sample=dict(path=str(path),orbits=entry["orbits"],
                        mass=float(rho.sum()*sigma0*run["config"]["dx"]**2))
            check_history_mass(run["history"],[sample])
            run["mass_checks"].append(sample)
            extent=[xv[0],xv[-1],yv[0],yv[-1]]
            image=axes[i,j].imshow(np.log10(rho).T,origin="lower",extent=extent,cmap="magma",vmin=-3,vmax=.5)
            for x,y in bodies:
                axes[i,j].add_patch(Circle((x,y),run["units"]["rs1_a"],fill=False,color="cyan",lw=.7))
            axes[i,j].set(xlim=(-.85,.85),ylim=(-.4,.4),xlabel="x/a",ylabel="y/a",
                          title=f'{label(run)}, {entry["orbits"]:.1f} orbits')
            if j==0:
                x,y=bodies[0]
                zoom_image=zaxes[i].imshow(np.log10(rho).T,origin="lower",extent=[extent[0]-x,extent[1]-x,extent[2]-y,extent[3]-y],
                                          cmap="magma",vmin=-3,vmax=.5)
                zaxes[i].add_patch(Circle((0,0),run["units"]["rs1_a"],fill=False,color="cyan",lw=1))
                zaxes[i].set(xlim=(-.27,.27),ylim=(-.27,.27),xlabel="(x - x_BH) / a",ylabel="(y - y_BH) / a",title=label(run))
            used.append(entry)
    fig.colorbar(image,ax=axes,label=r"$\log_{10}(\Sigma/\Sigma_0)$",shrink=.8)
    fig.suptitle("Matched sink-size evolution; cyan circles mark sink kernel radii")
    fig.savefig(output/"density_comparison.png",dpi=170);plt.close(fig)
    zoom.colorbar(zoom_image,ax=zaxes,label=r"$\log_{10}(\Sigma/\Sigma_0)$",shrink=.75)
    zoom.suptitle(f"One minidisk at {indices[0]/10:g} binary orbits; identical density scale")
    zoom.savefig(output/"minidisk_zoom.png",dpi=180);plt.close(zoom)


def averaged_profiles(runs, output, used, start=20, stop=50, step=5):
    indices=range(start,stop+1,step)
    suffix="_early" if start==10 else ""
    edges=np.linspace(0,.3,61)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for run in runs:
        samples=[]
        for index in indices:
            entry=run["products"][index];path=Path(entry["path"])
            stamp=(entry["bytes"],entry["mtime_ns"]);verify_stamp(path,stamp)
            _,_,_,profiles=load_profiles(path,edges)
            verify_stamp(path,stamp)
            samples.append({k:.5*(profiles[0][k]+profiles[1][k]) for k in profiles[0]})
            used.append(entry)
        # Uniform sampling, trapezoidal time average of BH-averaged annuli.
        weights=np.ones(len(samples));weights[[0,-1]]=.5;weights/=weights.sum()
        avg={k:np.average([p[k] for p in samples],axis=0,weights=weights) for k in samples[0]}
        avg["alpha_reynolds"]=avg["stress"]/avg["pressure"]
        r=avg["r_a"];rs=run["units"]["rs1_a"]
        safe=(r>=max(4*run["units"]["dx_a"],1.5*rs))&(avg["cells"]>=20)
        for ax,key in zip(axes.flat,("sigma","alpha_reynolds","mdot_in_per_orbit","m2_amplitude")):
            mask=np.ones(len(r),dtype=bool) if key=="sigma" else safe
            ax.plot(r[mask],avg[key][mask],color=run["color"],label=label(run))
            values=np.array([s[key] for s in samples])
            if key=="alpha_reynolds":
                values=np.array([s["stress"]/s["pressure"] for s in samples])
            lo,hi=np.percentile(values,[16,84],axis=0)
            ax.fill_between(r[mask],lo[mask],hi[mask],color=run["color"],alpha=.12,lw=0)
        axes[0,0].axvline(rs,color=run["color"],ls=":",alpha=.6)
        rows=[{k:float(v[n]) for k,v in avg.items()}|dict(outside_sink_cut=bool(safe[n])) for n in range(len(r))]
        with (output/("mean_profiles_sink_"+run["setting"]+suffix+".csv")).open("w") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    axes[0,0].set(yscale="log",ylabel=r"$\langle\Sigma\rangle/\Sigma_0$",title="Mean density; dotted lines: sink radii",ylim=(1e-6,10))
    axes[0,1].set(ylabel=r"$\langle W_{r\phi}\rangle_t/\langle p\rangle_t$",title="Reynolds stress / pressure")
    axes[1,0].set(ylabel=r"$P\dot M_{in}/(\Sigma_0 a^2)$",title="Annular advective flux; positive inward")
    for ax in (axes[0,1],axes[1,0]):ax.set_yscale("symlog",linthresh=1e-3)
    axes[1,1].set(ylabel="Normalized density m=2 amplitude",title="Two-armed density asymmetry",ylim=(0,1))
    for ax in axes.flat:
        ax.set(xlim=(0,.3),xlabel="Distance from host BH / a");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f"Spiral profiles: {len(indices)} snapshots over {start/10:g}-{stop/10:g} orbits, both minidisks\n"
                 "Shading: snapshot 16-84% range, not error bars; stress is not a shock-dissipation measurement")
    fig.savefig(output/("spiral_profiles_averaged"+suffix+".png"),dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    runs,skipped=inventory(args.root)
    common=set.intersection(*(set(r["products"]) for r in runs))
    last=max(i for i in common if i%10==0)
    indices=sorted(set((10,30,last)))
    if not set(indices).issubset(common) or not (set(range(20,51,5))|set(range(10,21,2))).issubset(common):
        raise ValueError("missing common snapshots required for diagnostics")
    used=[]
    rows=histories_plot(runs,args.output)
    print("Saved histories and rates",flush=True)
    density_plots(runs,indices,args.output,used)
    print("Saved density comparisons",flush=True)
    averaged_profiles(runs,args.output,used)
    averaged_profiles(runs,args.output,used,10,20,2)
    provenance=dict(created_unix=time.time(),runs=[{k:v for k,v in r.items() if k!="history"} for r in runs],
                    used_products=used,skipped=skipped,rates=rows,
                    profile_windows=[dict(start=1,stop=2,spacing=.2),dict(start=2,stop=5,spacing=.5)],
                    cautions=["Metadata equality does not establish executable identity for historical output.",
                              "Cartesian boundary flux fields are placeholders; the mass residual is not a direct boundary flux.",
                              "Sink integrals use instantaneous diagnostics sampled every 0.1 orbit, not accumulated removed mass.",
                              "Sparse 0.5-orbit profiles do not resolve rapid variability or establish convergence.",
                              "Source size/mtime verified before and after reads; source data may subsequently be replaced by syncing."])
    (args.output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps(rows,indent=2),flush=True)


if __name__=="__main__":
    main()
