#!/usr/bin/env python3
"""Time-radius diagnostics and a continuum angular-momentum budget from snapshots.

Use a translating, nonrotating BH frame. Length, velocity and density units are
a, sqrt(GM/a), Sigma0; time derivatives and fluxes are per binary orbit.
With mu=2*pi*r*<Sigma>, J=2*pi*r*<Sigma*l>, and outward fluxes Fm,FJ:
  dt(mu) + dr(Fm) = Sm
  dt(J) + dr(FJ) = torque + Sj
Subtract a fixed reference l0(r) times continuity to obtain
  Mdot_in*l0' = dt(J-l0*mu) + dr(FJ-l0*Fm) - torque - (Sj-l0*Sm).
This reconstruction is NOT a replay of the numerical finite-volume fluxes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
import numpy as np

from compare_minidisk_sinks import check_history_mass, full_config, verify_stamp


def reference_angular_momentum(r, epsilon, mass=.5):
    l0=np.sqrt(mass)*r*r/(r*r+epsilon*epsilon)**.75
    derivative=np.sqrt(mass)*r*(.5*r*r+2*epsilon*epsilon)/(r*r+epsilon*epsilon)**1.75
    return l0,derivative


def bilinear(values, x, y, x0, y0, dx):
    u=(x-x0)/dx;v=(y-y0)/dx
    i=np.floor(u).astype(int);j=np.floor(v).astype(int)
    if i.min()<0 or j.min()<0 or i.max()+1>=values.shape[0] or j.max()+1>=values.shape[1]:
        raise ValueError("polar samples extend outside the loaded slab")
    u=u-i;v=v-j
    return ((1-u)*(1-v)*values[i,j]+u*(1-v)*values[i+1,j]
            +(1-u)*v*values[i,j+1]+u*v*values[i+1,j+1])


def polar_moments(rho, pressure, vr, vp, phi, r, acceleration_phi, sink_lambda, l0, companion_angle):
    mean=lambda x:np.mean(x,axis=-1)
    sigma=mean(rho);p=mean(pressure)
    rv=mean(rho*vr);pv=mean(rho*vp)
    stress=mean(rho*vr*vp)-rv*pv/sigma
    ell=r[:,None]*vp
    circumference=2*np.pi*r
    period=2*np.pi
    c2=mean(rho*np.exp(-2j*phi))/sigma
    c2_binary=c2*np.exp(2j*companion_angle)
    return dict(sigma=sigma,pressure=p,stress=stress,
                c2_real=c2_binary.real,c2_imag=c2_binary.imag,
                mu=circumference*sigma,J=circumference*mean(rho*ell),
                # Evaluate excess quantities directly to avoid subtracting large fluxes later.
                D=circumference*mean(rho*(ell-l0[:,None])),
                Fm=period*circumference*rv,
                FJ=period*circumference*mean(rho*vr*ell),
                Fex=period*circumference*mean(rho*vr*(ell-l0[:,None])),
                torque=period*circumference*r*mean(rho*acceleration_phi),
                Sm=-period*circumference*mean(sink_lambda*rho),
                Sj=-period*circumference*mean(sink_lambda*rho*ell),
                Sex=-period*circumference*mean(sink_lambda*rho*(ell-l0[:,None])))


def relative_acceleration(x, y, bx, by, ox, oy, epsilon):
    ax=np.full_like(x,bx);ay=np.full_like(y,by)
    # The prescribed BH acceleration is (-bx,-by) in binary units.
    for px,py in ((bx,by),(ox,oy)):
        dx=x-px;dy=y-py
        factor=-.5/(dx*dx+dy*dy+epsilon*epsilon)**1.5
        ax+=factor*dx;ay+=factor*dy
    return ax,ay


def snapshot(entry, run, history, r, nphi):
    path=Path(entry["path"]);stamp=(entry["bytes"],entry["mtime_ns"])
    verify_stamp(path,stamp)
    c=run["config"];u=run["units"]
    if (c["mass_ratio"]!=1 or c["eccentricity"]!=0 or c["central_object"]!="binary"
            or c["mesh"]!="cartesian" or c["mesh_omega"]!=0 or c["mesh_wobble"] or c["mesh_contract"]
            or c["nu"]!=0 or c["alpha"]!=0 or c["beta"]!=0):
        raise ValueError("requires a fixed equal-mass circular binary, stationary Cartesian grid, inviscid")
    phi=np.arange(nphi)*2*np.pi/nphi
    cos=np.cos(phi);sin=np.sin(phi)
    l0,_=reference_angular_momentum(r,u["epsilon1_a"])
    with h5py.File(path) as f:
        if full_config(f["__config__"])!=c:
            raise ValueError("snapshot configuration changed")
        time=float(f["__time__"][()])*u["reported_time_to_orbits"]
        rho_full=f["mass_density"][()]
        if not np.all(np.isfinite(rho_full)) or np.any(rho_full<=0):
            raise ValueError("invalid density")
        mass=float(rho_full.sum()*c["dx"]**2)
        check_history_mass(history,[dict(orbits=time,mass=mass)])
        xv=f["x_vertices"][:,0]/c["a"];yv=f["y_vertices"][0,:]/c["a"]
        dx=u["dx_a"]
        if any(not np.allclose(np.diff(v),dx,rtol=0,atol=1e-12) for v in (xv,yv)):
            raise ValueError("unexpected grid spacing")
        x=.5*(xv[1:]+xv[:-1]);y=.5*(yv[1:]+yv[:-1])
        positions=[(float(f[f"M{b}_x"][()].item())/c["a"],float(f[f"M{b}_y"][()].item())/c["a"]) for b in (1,2)]
        if not np.allclose(np.sum(positions,axis=0),0,atol=1e-10) or any(abs(np.hypot(*p)-.5)>1e-9 for p in positions):
            raise ValueError("unexpected binary positions")
        profiles=[]
        for body,(bx,by) in enumerate(positions):
            ox,oy=positions[1-body]
            extent=r[-1]+3*dx
            i0,i1=np.searchsorted(x,[bx-extent,bx+extent]);j0,j1=np.searchsorted(y,[by-extent,by+extent])
            xx=bx+r[:,None]*cos;yy=by+r[:,None]*sin
            def sample(data):return bilinear(data,xx,yy,x[i0],y[j0],dx)
            rho=sample(rho_full[i0:i1,j0:j1])/c["minidisks_density"]
            data={k:f[k][i0:i1,j0:j1] for k in ("gas_pressure","x_velocity","y_velocity")}
            if any(not np.all(np.isfinite(v)) for v in data.values()) or np.any(data["gas_pressure"]<=0):
                raise ValueError("invalid primitives")
            p=sample(data["gas_pressure"])*c["a"]/c["minidisks_density"]
            vx=sample(data["x_velocity"])*np.sqrt(c["a"])+by
            vy=sample(data["y_velocity"])*np.sqrt(c["a"])-bx
            vr=vx*cos+vy*sin;vp=-vx*sin+vy*cos
            ax,ay=relative_acceleration(xx,yy,bx,by,ox,oy,u["epsilon1_a"])
            ap=-ax*sin+ay*cos
            rs=u["rs1_a"]
            other_distance=np.hypot(xx-ox,yy-oy)
            lam=u["sink_rate_omega"]*(np.exp(-(r[:,None]/rs)**c["sink_shape"])
                                      +np.exp(-(other_distance/rs)**c["sink_shape"]))
            profiles.append(polar_moments(rho,p,vr,vp,phi,r,ap,lam,l0,np.arctan2(oy-by,ox-bx)))
    verify_stamp(path,stamp)
    return time,mass,profiles


def budget(data, t, r, dl0):
    dt=lambda v:np.gradient(v,t,axis=0,edge_order=2)
    dr=lambda v:np.gradient(v,r,axis=-1,edge_order=2)
    storage=dt(data["D"])
    transport=dr(data["Fex"])
    steady=(transport-data["torque"]-data["Sex"])/dl0
    correction=storage/dl0
    observed=-data["Fm"]
    return dict(observed=observed,inferred=steady+correction,steady=steady,
                storage_correction=correction,transport=transport/dl0,
                tidal=-data["torque"]/dl0,sink=-data["Sex"]/dl0,
                mass_residual=dt(data["mu"])+dr(data["Fm"])-data["Sm"],
                J_residual=dt(data["J"])+dr(data["FJ"])-data["torque"]-data["Sj"],
                storage=storage)


def centre_edges(x):
    mid=.5*(x[:-1]+x[1:])
    return np.r_[x[0]-(mid[0]-x[0]),mid,x[-1]+(x[-1]-mid[-1])]


def time_average(values, t):
    return np.sum(.5*(values[1:]+values[:-1])*np.diff(t)[:,None],axis=0)/(t[-1]-t[0])


def window_budget(data, t, r, dl0):
    average={k:time_average(v,t) for k,v in data.items()}
    steady=(np.gradient(average["Fex"],r,edge_order=2)-average["torque"]-average["Sex"])/dl0
    storage=(data["D"][-1]-data["D"][0])/(t[-1]-t[0])/dl0
    return dict(observed=-average["Fm"],inferred=steady+storage,steady=steady,storage_correction=storage)


def radial_window_budget(data, t, r, epsilon, edges):
    avg={k:time_average(v,t) for k,v in data.items()}
    l0,dl0=reference_angular_momentum(r,epsilon)
    boundary_l,_=reference_angular_momentum(edges,epsilon)
    denominator=np.diff(boundary_l)
    def integral(values):
        cumulative=np.r_[0,np.cumsum(.5*(values[1:]+values[:-1])*np.diff(r))]
        return np.diff(np.interp(edges,r,cumulative))
    steady=(np.diff(np.interp(edges,r,avg["Fex"]))-integral(avg["torque"]+avg["Sex"]))/denominator
    storage=integral((data["D"][-1]-data["D"][0])/(t[-1]-t[0]))/denominator
    return dict(observed=integral(-avg["Fm"]*dl0)/denominator,
                inferred=steady+storage,steady=steady,storage_correction=storage)


def assemble(reduced):
    data=reduced["profiles"];r=reduced["r"];t=reduced["t"]
    avg={k:v.mean(axis=1) for k,v in data.items()}
    _,dl0=reference_angular_momentum(r,reduced["run"]["units"]["epsilon1_a"])
    result=budget(avg,t,r,dl0)
    result["sigma"]=avg["sigma"]
    result["alpha"]=avg["stress"]/avg["pressure"]
    result["a2"]=np.hypot(data["c2_real"],data["c2_imag"]).mean(axis=1)
    # Show one disk's orientation, not an angle averaged across unequal disks.
    result["phase"]=-.5*np.arctan2(data["c2_imag"][:,0],data["c2_real"][:,0])
    result["phase_amplitude"]=np.hypot(data["c2_real"][:,0],data["c2_imag"][:,0])
    result["phase_density"]=data["sigma"][:,0]
    rs=reduced["run"]["units"]["rs1_a"]
    safe=(r>=max(4*reduced["run"]["units"]["dx_a"],1.5*rs))
    safe[:2]=False;safe[-2:]=False
    result["valid"]=(avg["sigma"]>=1e-4)&safe[None,:]
    result["valid"][[0,-1]]=False
    return result


def maps(reductions, results, output):
    flux_norm=SymLogNorm(linthresh=.001,vmin=-.1,vmax=.1)
    stress_norm=SymLogNorm(linthresh=.001,vmin=-1,vmax=1)
    groups=[("density_flux",[("sigma","log10 mean density / Sigma0","magma",Normalize(-3,.5)),
                              ("observed","Inward mass flux / (Sigma0 a^2) per orbit","RdBu_r",flux_norm)]),
            ("spiral_structure",[("alpha","Reynolds stress / pressure","RdBu_r",stress_norm),
                                  ("a2","Mean per-disk m=2 amplitude","viridis",Normalize(0,.5)),
                                  ("phase","BH1 arm angle relative to companion [rad]","twilight",Normalize(-np.pi/2,np.pi/2))]),
            ("accretion_budget",[("observed","Measured inward flux","RdBu_r",flux_norm),
                                  ("inferred","Inferred, including time dependence","RdBu_r",flux_norm),
                                  ("difference","Inferred minus measured","RdBu_r",flux_norm)]),
            ("budget_terms",[("transport","Excess AM-flux gradient / l0'","RdBu_r",flux_norm),
                              ("storage_correction","Time-dependent correction / l0'","RdBu_r",flux_norm),
                              ("tidal","Negative tidal torque / l0'","RdBu_r",flux_norm),
                              ("sink","Negative excess sink source / l0'","RdBu_r",flux_norm)])]
    for name,columns in groups:
        fig,axes=plt.subplots(4,len(columns),figsize=(5*len(columns),12),layout="constrained",squeeze=False)
        for i,(red,res) in enumerate(zip(reductions,results)):
            for j,(key,title,cmap,norm) in enumerate(columns):
                v=res["inferred"]-res["observed"] if key=="difference" else res[key]
                mask=~res["valid"]
                if key=="sigma":v=np.log10(v);mask=np.zeros(v.shape,dtype=bool)
                if key=="phase":mask=mask|(res["phase_amplitude"]<.01)|(res["phase_density"]<1e-4)
                im=axes[i,j].pcolormesh(centre_edges(red["r"]),centre_edges(red["t"]),np.ma.array(v,mask=mask),
                                       cmap=plt.get_cmap(cmap).with_extremes(bad="#dddddd"),norm=norm,rasterized=True,shading="flat")
                axes[i,j].set(xlabel="Radius from BH / a",ylabel="Binary orbits",xlim=(0,.3),ylim=(0,red["t"][-1]))
                axes[i,j].set_title(f"rs/a={red['run']['units']['rs1_a']:g}"+(f"\n{title}" if i==0 else ""),fontsize=10)
                axes[i,j].axvline(red["run"]["units"]["rs1_a"],ls=":",color="cyan",lw=.8)
                if i==3:fig.colorbar(im,ax=axes[:,j],location="bottom",shrink=.85,extend="both")
        titles=dict(density_flux="Density and net radial flow: averages of the two minidisks",
                    spiral_structure="Spiral structure: amplitude and BH1 orientation, modulo pi",
                    accretion_budget="Continuum angular-momentum reconstruction: rates per binary orbit",
                    budget_terms="Contributions to inferred inward mass flux: rates per binary orbit")
        fig.suptitle(titles[name]+"\n0.1-orbit samples; masked diagnostics: inner sink region, low density, derivative edges")
        fig.savefig(output/(name+".png"),dpi=150);plt.close(fig)


def validation(reductions, results, output):
    fig,axes=plt.subplots(4,2,figsize=(12,12),layout="constrained")
    ringfig,ringaxes=plt.subplots(4,2,figsize=(12,12),layout="constrained")
    scores=[]
    for i,(red,res) in enumerate(zip(reductions,results)):
        r=red["r"];t=red["t"]
        for j,(lo,hi) in enumerate(((1,2),(3,4))):
            sel=(t>=lo-1e-4)&(t<=hi+1e-4)
            valid=res["valid"][sel].all(axis=0)
            _,dl0=reference_angular_momentum(r,red["run"]["units"]["epsilon1_a"])
            window=window_budget({k:v[sel].mean(axis=1) for k,v in red["profiles"].items()},t[sel],r,dl0)
            edges=np.arange(.01,.291,.02)
            ring=radial_window_budget({k:v[sel].mean(axis=1) for k,v in red["profiles"].items()},t[sel],r,
                                     red["run"]["units"]["epsilon1_a"],edges)
            centres=.5*(edges[1:]+edges[:-1])
            ring_valid=np.array([valid[(r>=a)&(r<=b)].all() for a,b in zip(edges[:-1],edges[1:])])
            for key,label,color in (("observed","Measured","black"),("inferred","Full budget","#1764ab"),("steady","Without storage","#d87818")):
                v=window[key]
                axes[i,j].plot(r[valid],v[valid],label=label,color=color)
                ringaxes[i,j].plot(centres[ring_valid],ring[key][ring_valid],".-",label=label,color=color)
            axes[i,j].set(xlabel="Radius / a",ylabel="Inward mass per orbit / (Sigma0 a^2)",
                          title=f"rs/a={red['run']['units']['rs1_a']:g}, orbits {lo}-{hi}",xlim=(0,.3))
            axes[i,j].set_yscale("symlog",linthresh=.001);axes[i,j].grid(alpha=.2);axes[i,j].legend(fontsize=8)
            ringaxes[i,j].set(xlabel="Radius / a",ylabel="l0'-weighted inward mass flux per orbit",
                              title=f"rs/a={red['run']['units']['rs1_a']:g}, orbits {lo}-{hi}",xlim=(0,.3))
            ringaxes[i,j].set_yscale("symlog",linthresh=.001);ringaxes[i,j].grid(alpha=.2);ringaxes[i,j].legend(fontsize=8)
            mask=res["valid"]&sel[:,None]
            observed=res["observed"][mask]
            scale=np.sqrt(np.mean(observed**2))
            scores.append(dict(setting=red["run"]["setting"],window=[lo,hi],samples=int(mask.sum()),
                               observed_rms=float(scale),
                               full_relative_rms=float(np.sqrt(np.mean((res["inferred"][mask]-observed)**2))/scale),
                               no_storage_relative_rms=float(np.sqrt(np.mean((res["steady"][mask]-observed)**2))/scale),
                               window_full_relative_rms=float(np.linalg.norm((window["inferred"]-window["observed"])[valid])/np.linalg.norm(window["observed"][valid])),
                               window_no_storage_relative_rms=float(np.linalg.norm((window["steady"]-window["observed"])[valid])/np.linalg.norm(window["observed"][valid])),
                               radial_bin_full_relative_rms=float(np.linalg.norm((ring["inferred"]-ring["observed"])[ring_valid])/np.linalg.norm(ring["observed"][ring_valid])),
                               radial_bin_no_storage_relative_rms=float(np.linalg.norm((ring["steady"]-ring["observed"])[ring_valid])/np.linalg.norm(ring["observed"][ring_valid]))))
    fig.suptitle("Measured versus inferred radial accretion\nTrapezoidal time averages; storage from interval endpoints, not averaged finite differences")
    fig.savefig(output/"budget_profiles.png",dpi=160);plt.close(fig)
    ringfig.suptitle("Accretion budget integrated over 0.02a-wide radial bins\nBoundary flux differences and endpoint storage; no pointwise radial differentiation")
    ringfig.savefig(output/"budget_radial_bins.png",dpi=160);plt.close(ringfig)
    # Coarsen saved samples to test sensitivity without claiming convergence.
    cadence=[]
    for red,res in zip(reductions,results):
        avg={k:v.mean(axis=1) for k,v in red["profiles"].items()}
        _,dl0=reference_angular_momentum(red["r"],red["run"]["units"]["epsilon1_a"])
        coarse=budget({k:v[::2] for k,v in avg.items()},red["t"][::2],red["r"],dl0)
        valid=res["valid"][::2].copy();valid[[0,-1]]=False
        diff=coarse["storage_correction"]-res["storage_correction"][::2]
        spatial=budget({k:v[:,::2] for k,v in avg.items()},red["t"],red["r"][::2],dl0[::2])
        spatial_valid=res["valid"][:,::2].copy();spatial_valid[:,[0,-1]]=False
        spatial_diff=spatial["inferred"]-res["inferred"][:,::2]
        cadence.append(dict(setting=red["run"]["setting"],
                            correction_rms_difference=float(np.sqrt(np.mean(diff[valid]**2))),
                            measured_flux_rms=float(np.sqrt(np.mean(res["observed"][::2][valid]**2))),
                            radial_coarsening_rms_difference=float(np.sqrt(np.mean(spatial_diff[spatial_valid]**2)))))
    return dict(windows=scores,cadence_0p1_vs_0p2=cadence)


def quadrature_check(manifest, output):
    provenance=json.loads(manifest.read_text());records=[]
    for run in provenance["runs"]:
        with np.load(output/("radial_sink_"+run["setting"]+".npz")) as z:
            r=z["r"]
            saved={k[2:]:z[k] for k in z.files if k.startswith("p_")}
        with np.load(manifest.parent/("history_sink_"+run["setting"]+".npz")) as z:history=dict(z)
        for index in (10,30):
            t,_,profiles=snapshot(run["products"][str(index)],run,history,r,2048)
            mask=r>=max(4*run["units"]["dx_a"],1.5*run["units"]["rs1_a"])
            record=dict(setting=run["setting"],orbits=t)
            for key in ("sigma","Fm","Fex","torque"):
                fine=np.array([p[key] for p in profiles])[:,mask]
                coarse=saved[key][index][:,mask]
                record[key+"_relative_rms"]=float(np.linalg.norm(fine-coarse)/max(np.linalg.norm(fine),1e-30))
            records.append(record)
            print("Angular quadrature check",run["setting"],round(t,3),flush=True)
    (output/"quadrature_validation.json").write_text(json.dumps(records,indent=2)+"\n")
    return records


def global_history_check(manifest, output):
    provenance=json.loads(manifest.read_text());records=[]
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for run in provenance["runs"]:
        entry=run["checkpoint"];path=Path(entry["path"]);stamp=(entry["bytes"],entry["mtime_ns"])
        verify_stamp(path,stamp)
        with h5py.File(path) as f:
            ts=f["timeseries"]
            t=ts["time"][()]*run["units"]["reported_time_to_orbits"]
            J=ts["Ldisk"][()]
            # Stock post_process torque uses the force ON the binary, opposite to that on the gas.
            source=-(ts["Jdot_grav"][()]+ts["Jdot_accrete"][()])*run["units"]["period"]
        verify_stamp(path,stamp)
        valid=(t>=1-1e-4)&(t<=7+1e-4)
        t=t[valid];J=J[valid];source=source[valid]
        integral=np.r_[0,np.cumsum(.5*(source[1:]+source[:-1])*np.diff(t))]
        predicted=J[0]+integral;residual=(J-predicted)/J[0]
        label=f"rs/a={run['units']['rs1_a']:g}"
        axes[0].plot(t,J/J[0],color=run["color"],label=label)
        axes[0].plot(t,predicted/J[0],color=run["color"],ls="--",alpha=.7)
        axes[1].plot(t,residual,color=run["color"],label=label)
        early=np.argmin(abs(t-2))
        records.append(dict(setting=run["setting"],orbit2_residual_over_J1=float(residual[early]),
                            orbit7_residual_over_J1=float(residual[-1]),checkpoint=entry))
        np.savez_compressed(output/("global_J_sink_"+run["setting"]+".npz"),orbits=t,J=J,source_per_orbit=source,
                            source_only_prediction=predicted,residual_over_J1=residual)
    axes[0].set(title="Solid: measured; dashed: gravity + sink prediction",ylabel="Global gas angular momentum / value at orbit 1")
    axes[1].set(title="Measured minus source-only prediction",ylabel="Residual / angular momentum at orbit 1")
    for ax in axes:ax.set(xlabel="Binary orbits");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Saved global, barycentric angular-momentum histories\nBoundary AM flux is not supplied; residual also includes quadrature and numerical effects")
    fig.savefig(output/"global_angular_momentum.png",dpi=160);plt.close(fig)
    (output/"global_history_validation.json").write_text(json.dumps(records,indent=2)+"\n")
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--last-orbit",type=float,default=7)
    parser.add_argument("--nrad",type=int,default=120)
    parser.add_argument("--nphi",type=int,default=1024)
    parser.add_argument("--replot",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=args.replot)
    provenance=json.loads(args.manifest.read_text())
    r=(np.arange(args.nrad)+.5)*.3/args.nrad
    reductions=[];records=[]
    for run in provenance["runs"]:
        target=args.output/("radial_sink_"+run["setting"]+".npz")
        if args.replot:
            with np.load(target) as z:
                reductions.append(dict(run=run,t=z["orbits"],r=z["r"],profiles={k[2:]:z[k] for k in z.files if k.startswith("p_")}))
            continue
        with np.load(args.manifest.parent/("history_sink_"+run["setting"]+".npz")) as z:history=dict(z)
        samples=[];times=[];masses=[]
        entries=[run["products"][str(i)] for i in range(int(round(10*args.last_orbit))+1)]
        for index,entry in enumerate(entries):
            t,m,p=snapshot(entry,run,history,r,args.nphi)
            times.append(t);masses.append(m);samples.append(p)
            records.append(dict(**entry,validated_mass=m))
            if index%10==0:print(run["setting"],"orbit",round(t,3),flush=True)
        profiles={k:np.array([[body[k] for body in p] for p in samples]) for k in samples[0][0]}
        np.savez_compressed(target,orbits=times,r=r,grid_mass=masses,**{"p_"+k:v for k,v in profiles.items()})
        reductions.append(dict(run=run,t=np.array(times),r=r,profiles=profiles))
        # Save progress after every completed sink series.
        (args.output/"sources.json").write_text(json.dumps(records,indent=2)+"\n")
    results=[assemble(red) for red in reductions]
    maps(reductions,results,args.output)
    scores=validation(reductions,results,args.output)
    global_history_check(args.manifest,args.output)
    for red,res in zip(reductions,results):
        np.savez_compressed(args.output/("budget_sink_"+red["run"]["setting"]+".npz"),orbits=red["t"],r=red["r"],**res)
    scores["definitions"]=dict(equation="Mdot*l0'=dt(J-l0*mu)+dr(FJ-l0*Fm)-torque-(Sj-l0*Sm)",
                               l0="softened host circular-orbit specific angular momentum",
                               units="a, sqrt(GM/a), Sigma0; rates per binary orbit",
                               frame="translating and nonrotating; include -a_BH; orientation displayed relative to companion",
                               phase="-arg(C2 exp(2i phi_companion))/2; BH1 only; mask amplitude<0.01",
                               caveats=["Continuum primitive interpolation, not stored Riemann/numerical fluxes.",
                                        "Historical executable identity is unknown; sources reconstructed from inspected stock Sailfish BH model.",
                                        "Output cadence does not resolve all local orbital or burst timescales.",
                                        "Current derived numerical residuals include differentiation and interpolation error.",
                                        "Excess AM flux relative to l0 is not identical to Favre Reynolds stress or irreversible shock dissipation."])
    scores["input_manifest"]=str(args.manifest.resolve())
    scores["analysis_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output/"validation.json").write_text(json.dumps(scores,indent=2)+"\n")
    print(json.dumps(scores["windows"],indent=2),flush=True)


if __name__=="__main__":main()
