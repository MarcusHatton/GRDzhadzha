#!/usr/bin/env python3
"""Instantaneous Newtonian BH-centred diagnostics; not a shock-heating estimator."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_minidisk_sinks import binary_units, config


def annular_profiles(rho, pressure, vr, vp, phi, radius, edges):
    index=np.searchsorted(edges,radius.ravel(),side="right")-1
    valid=(index>=0)&(index<len(edges)-1)
    idx=index[valid]
    count=np.bincount(idx,minlength=len(edges)-1)
    def mean(values):
        total=np.bincount(idx,weights=np.asarray(values).ravel()[valid],minlength=len(count))
        return np.divide(total,count,out=np.full(len(count),np.nan),where=count>0)
    density=mean(rho)
    p=mean(pressure)
    rv=mean(rho*vr)
    pv=mean(rho*vp)
    stress=mean(rho*vr*vp)-rv*pv/density
    r=.5*(edges[1:]+edges[:-1])
    a2=np.hypot(mean(rho*np.cos(2*phi)),mean(rho*np.sin(2*phi)))/density
    return dict(r_a=r,cells=count,sigma=density,pressure=p,
                mean_vr=rv/density,mean_vphi=pv/density,stress=stress,
                alpha_reynolds=stress/p,m2_amplitude=a2,
                mdot_in_per_orbit=-4*np.pi**2*r*rv)


def load_profiles(path,edges):
    with h5py.File(path) as f:
        c=config(f["__config__"])
        if c["mesh"]!="cartesian" or c["central_object"]!="binary" or c["mass_ratio"]!=1 or c["eccentricity"]!=0 or c["mesh_omega"]!=0 or c["mesh_wobble"] or c["mesh_contract"]:
            raise ValueError("requires fixed, nonrotating Cartesian equal-mass circular binary")
        units=binary_units(c)
        a, sigma0=c["a"],c["minidisks_density"]
        time=float(f["__time__"][()])*units["reported_time_to_orbits"]
        xv=f["x_vertices"][:,0]/a;yv=f["y_vertices"][0,:]/a
        for vertices in (xv,yv):
            if not np.allclose(np.diff(vertices),units["dx_a"],rtol=0,atol=1e-12):
                raise ValueError("inconsistent grid spacing")
        x=.5*(xv[1:]+xv[:-1]);y=.5*(yv[1:]+yv[:-1])
        profiles=[]
        for body in (1,2):
            px=float(f[f"M{body}_x"][()].item())/a
            py=float(f[f"M{body}_y"][()].item())/a
            if abs(np.hypot(px,py)-.5)>1e-9:
                raise ValueError("unexpected body position")
            extent=edges[-1]+2*units["dx_a"]
            i0,i1=np.searchsorted(x,[px-extent,px+extent])
            j0,j1=np.searchsorted(y,[py-extent,py+extent])
            if min(i0,j0)==0 or i1==len(x) or j1==len(y):
                raise ValueError("annuli extend beyond output domain")
            xx,yy=np.meshgrid(x[i0:i1]-px,y[j0:j1]-py,indexing="ij")
            radius=np.hypot(xx,yy);phi=np.arctan2(yy,xx)
            data={key:f[key][i0:i1,j0:j1] for key in ("mass_density","gas_pressure","x_velocity","y_velocity")}
            if any(not np.all(np.isfinite(v)) for v in data.values()) or np.any(data["mass_density"]<=0) or np.any(data["gas_pressure"]<=0):
                raise ValueError("nonfinite or nonpositive primitive data")
            # Translate into the moving BH frame, without rotating the axes.
            # In binary units the body's orbital velocity is (-y_b, x_b).
            vx=data["x_velocity"]*np.sqrt(a)+py
            vy=data["y_velocity"]*np.sqrt(a)-px
            vr=vx*np.cos(phi)+vy*np.sin(phi)
            vp=-vx*np.sin(phi)+vy*np.cos(phi)
            rho=data["mass_density"]/sigma0
            pressure=data["gas_pressure"]*a/sigma0
            profiles.append(annular_profiles(rho,pressure,vr,vp,phi,radius,edges))
    return c,units,time,profiles


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    edges=np.linspace(0,.3,61)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    baseline=None
    records=[]
    for setting in ("0.1","0.5","1.0","2.0"):
        path=args.root/("sink_"+setting+"M_Cart")/"prods.0010.h5"
        c,u,time,profiles=load_profiles(path,edges)
        # Compare all saved configuration datasets, not just the audit subset.
        with h5py.File(path) as f:
            full={k:repr(v[()]) for k,v in f["__config__"].items()
                  if isinstance(v,h5py.Dataset) and k not in ("sink_size","outdir")}
        if baseline is None:baseline=full
        if full!=baseline or abs(time-1)>1e-4:
            raise ValueError("snapshots are not a controlled one-orbit sequence")
        rs=u["rs1_a"]
        label=f"rs/a = {rs:g}"
        avg={k:.5*(profiles[0][k]+profiles[1][k]) for k in profiles[0]}
        radius=avg["r_a"]
        # Alpha is formed from averaged stresses/pressures, not averaged ratios.
        avg["alpha_reynolds"]=avg["stress"]/avg["pressure"]
        safe=(radius>=max(4*u["dx_a"],1.5*rs)) & (avg["cells"]>=20)
        line,=axes[0,0].semilogy(radius,avg["sigma"],label=label)
        color=line.get_color()
        axes[0,0].axvline(rs,color=color,linestyle=":",alpha=.5)
        axes[0,1].plot(radius[safe],avg["alpha_reynolds"][safe],color=color,label=label)
        axes[1,0].plot(radius[safe],avg["mdot_in_per_orbit"][safe],color=color,label=label)
        axes[1,1].plot(radius[safe],avg["m2_amplitude"][safe],color=color,label=label)
        rows=[]
        for body,p in enumerate(profiles,1):
            for index in range(len(radius)):
                rows.append(dict(body=body,outside_sink_cut=bool(safe[index]),**{k:float(v[index]) for k,v in p.items()}))
        with (args.output/("profiles_sink_"+setting+".csv")).open("w") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        records.append(dict(source=str(path),config=c,units=u,orbits=time,display_inner_cut=max(4*u["dx_a"],1.5*rs)))
    axes[0,0].set(ylabel="Mean surface density / initial disk density",ylim=(1e-6,10),title="Density; dotted lines mark sink kernel radii")
    axes[0,1].set(ylabel="W_rphi / mean pressure",title="Instantaneous Reynolds-stress proxy")
    axes[0,1].set_yscale("symlog",linthresh=1e-3)
    axes[1,0].set(ylabel="Inward mass flux per orbit / (Sigma0 a^2)",title="Annular advective flux estimate, not sink Mdot")
    axes[1,0].set_yscale("symlog",linthresh=1e-3)
    axes[1,1].set(ylabel="|density m=2 mode| / axisymmetric mode",title="Two-armed density asymmetry",ylim=(0,1))
    for ax in axes.flat:
        ax.set(xlabel="Distance from host BH / a",xlim=(0,.3));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Matched 2000 x 2000 Newtonian snapshots at one orbit\nBH-frame profiles, averaged over both disks; no time average or shock-dissipation measurement")
    fig.savefig(args.output/"spiral_profiles_1orbit.png",dpi=150)
    plt.close(fig)
    record=dict(snapshots=records,
                definitions=dict(stress="<Sigma vr vphi> - <Sigma vr><Sigma vphi>/<Sigma>",
                                 alpha_reynolds="W_rphi/<p>; not automatically a local viscosity or irreversible heating",
                                 mdot="-2*pi*r*<Sigma vr>, converted to mass per binary orbit",
                                 mask="r>=max(4dx,1.5rs); mask is a diagnostic cut, not an excision"))
    (args.output/"provenance.json").write_text(json.dumps(record,indent=2)+"\n")
    print('Saved profiles for four configuration-matched snapshots')


if __name__=="__main__":
    main()
