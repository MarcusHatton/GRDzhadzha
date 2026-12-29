#!/usr/bin/env python3
"""Inventory sink sweeps without loading full hydrodynamic grids.

Mass-depletion fits are descriptive, not measurements of spiral alpha.
Each plotted history comes from one checkpoint; mixed products are never spliced.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


KEYS = ("a", "mass_ratio", "eccentricity", "central_object", "setup", "mesh",
        "domain", "dx", "mach", "thermodynamics", "nu", "alpha", "beta",
        "bc", "rsoft", "sink_size", "sink_rate", "sink_shape", "rin", "rout",
        "minidisks_density", "minidisks_atmo", "check_type", "density_floor",
        "pressure_floor", "tunits", "mesh_omega", "mesh_contract", "mesh_wobble")


def canonical_config(result):
    result = dict(result)
    # Sailfish's Cartesian constructor uses only domain[1], as the half-width.
    if result.get("mesh") == "cartesian" and "domain" in result:
        extent = result["domain"][1]
        result["domain"] = [-extent, extent]
    return result


def config(group):
    result = {}
    for key in KEYS:
        if key in group:
            value = group[key][()]
            result[key] = value.decode() if isinstance(value, bytes) else value.tolist()
    return canonical_config(result)


def binary_units(c):
    a, q = c["a"], c["mass_ratio"]
    m1, m2 = 1/(1+q), q/(1+q)
    period = 2*np.pi*a**1.5
    reporting_unit = c["tunits"] if c["tunits"] > 0 else -c["tunits"]*period
    eps = -c["rsoft"]*m1 if c["rsoft"] < 0 else c["rsoft"]*c["dx"]
    return dict(rs1_a=c["sink_size"]*m1/a, rs2_a=c["sink_size"]*m2/a,
                epsilon1_a=eps/a, dx_a=c["dx"]/a,
                sink_cells=c["sink_size"]*m1/c["dx"],
                sink_rate_omega=c["sink_rate"]*a**1.5,
                period=period, reporting_unit=reporting_unit,
                reported_time_to_orbits=reporting_unit/period)


def decay_fit(t, mass, lo, hi):
    if t[0]>lo+1e-4 or t[-1]<hi-1e-4:
        return None
    valid = (t >= lo-1e-4) & (t <= hi+1e-4) & (mass > 0) & np.isfinite(mass)
    if np.count_nonzero(valid) < 4:
        return None
    x, y = t[valid], np.log(mass[valid])
    slope, intercept = np.polyfit(x, y, 1)
    return dict(window=[lo,hi],samples=len(x),actual_span=[float(x[0]),float(x[-1])],
                k_per_orbit=float(-slope),log_mass_rms=float(np.sqrt(np.mean((y-intercept-slope*x)**2))))


def metadata_status(groups):
    if not groups:return "checkpoint_only"
    if len(groups)==1:return "available"
    configs=[g["config"] for g in groups]
    for i,a in enumerate(configs):
        for b in configs[i+1:]:
            if any(a[key]!=b[key] for key in a.keys() & b.keys()):
                return "mixed"
    return "metadata_schema_difference"


def audit(directory):
    products = sorted(directory.glob("prods.*.h5"))
    checkpoints = sorted(directory.glob("chkpt.*.h5"))
    groups, errors = {}, []
    for path in products:
        try:
            with h5py.File(path) as f:
                c = config(f["__config__"])
                key = json.dumps(c,sort_keys=True)
                g = groups.setdefault(key,dict(config=c,units=binary_units(c),files=[]))
                g["files"].append(dict(name=path.name,time=float(f["__time__"][()]),
                                      shape=list(f["mass_density"].shape),fields=list(f.keys())))
        except (OSError, KeyError, ValueError) as e:
            errors.append(dict(file=str(path),error=str(e)))
    result = dict(name=directory.name,path=str(directory),products=len(products),
                  checkpoints=len(checkpoints),groups=list(groups.values()),errors=errors)
    if not products and not checkpoints:
        result["status"]="empty"
        return result, None
    result["status"]=metadata_status(result["groups"])
    candidates = []
    for path in checkpoints:
        try:
            with h5py.File(path) as f:
                if "timeseries/Mdisk" not in f:
                    continue
                c = config(f["config"])
                if len(groups)==1 and json.dumps(c,sort_keys=True) not in groups:
                    errors.append(dict(file=str(path),error="checkpoint configuration differs from products"))
                    continue
                candidates.append((f["timeseries/time"].size,path))
        except (OSError,KeyError,ValueError) as e:
            errors.append(dict(file=str(path),error=str(e)))
    if not candidates:
        return result, None
    _, path = max(candidates)
    with h5py.File(path) as f:
        c = config(f["config"])
        units = binary_units(c)
        ts = f["timeseries"]
        t = ts["time"][()]*units["reported_time_to_orbits"]
        mass = ts["Mdisk"][()]
        if len(t)<2 or not np.all(np.isfinite(t)) or np.any(np.diff(t)<=0) or not np.all(np.isfinite(mass)) or np.any(mass<=0):
            errors.append(dict(file=str(path),error="invalid mass time series"))
            return result, None
        series = dict(orbits=t,mass=mass)
        for name in ("Mdot1","Mdot2","Mdot_outer_boundary","M1_disk","M2_disk"):
            if name in ts:
                values=ts[name][()]
                if values.shape==t.shape and np.all(np.isfinite(values)):
                    series[name]=values
        result["history"]=dict(checkpoint=str(path),config=c,units=units,samples=len(t),
                              last_orbit=float(t[-1]),initial_mass=float(mass[0]),final_mass=float(mass[-1]),
                              fields=list(series),fits=[decay_fit(t,mass,*w) for w in ((.5,1),(1,5),(2,8),(2,10))])
        if "Mdot1" in series and "Mdot2" in series:
            series["sink_drain_per_orbit"]=(series["Mdot1"]+series["Mdot2"])*units["period"]/mass
    return result, series


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--refresh",action="store_true",help="refresh previously generated audit files")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=args.refresh)
    records, histories = [], {}
    for directory in sorted(args.root.iterdir()):
        if directory.is_dir() and (directory.name=="no_sink" or re.fullmatch(r"sink_[0-9.]+M(?:_Cart(?:_HR)?|_outflow)?",directory.name)):
            record, series = audit(directory)
            records.append(record)
            if series is not None:
                np.savez_compressed(args.output/(directory.name+".npz"),**series)
                histories[directory.name]=series
            print(directory.name,record["status"],record["products"],record.get("history",{}).get("last_orbit"),flush=True)
    (args.output/"inventory.json").write_text(json.dumps(records,indent=2)+"\n")
    table=[]
    for r in records:
        h=r.get("history",{})
        c=h.get("config", r["groups"][0]["config"] if r["groups"] else {})
        u=binary_units(c) if c else {}
        table.append(dict(run=r["name"],status=r["status"],products=r["products"],checkpoints=r["checkpoints"],
                          last_orbit=h.get("last_orbit"),rs_a=u.get("rs1_a"),dx_a=u.get("dx_a"),
                          sink_cells=u.get("sink_cells"),epsilon_a=u.get("epsilon1_a"),
                          sink_rate_omega=u.get("sink_rate_omega"),rout=c.get("rout"),bc=c.get("bc"),
                          domain=json.dumps(c.get("domain")),config_groups=len(r["groups"])))
    with (args.output/"inventory.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
    fig, axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for r in records:
        if r["name"] not in histories or r["errors"]:
            continue
        h=r["history"];c=h["config"];s=histories[r["name"]]
        if c["mass_ratio"]!=1 or c["mach"]!=10 or c["mesh"]!="cartesian":continue
        label=f'{r["name"]}: rs/a={h["units"]["rs1_a"]:g}'
        if r["status"]!="available":label+=" *"
        axes[0].semilogy(s["orbits"],s["mass"]/s["mass"][0],label=label)
        if "sink_drain_per_orbit" in s:
            mask=s["orbits"]>=.1
            axes[1].semilogy(s["orbits"][mask],s["sink_drain_per_orbit"][mask],label=label)
    axes[0].set(xlabel="Binary orbits",ylabel="Total grid mass / initial grid mass")
    axes[1].set(xlabel="Binary orbits",ylabel="P (Mdot1 + Mdot2) / total grid mass")
    for ax in axes:
        ax.grid(alpha=.2)
        if ax.lines:ax.legend(fontsize=7)
    fig.suptitle("Checkpoint histories: parameters and durations differ\n* Product metadata inconsistent/incomplete; these are not spiral-alpha measurements")
    fig.savefig(args.output/"available_histories.png",dpi=150)
    plt.close(fig)
    paths=[Path('/scratch/mjhatto/sailfish-v0.8/bin/sailfish_gpu'),Path('/home/mjhatto/sailfish-v0.8/bin/sailfish_gpu')]
    executables=[dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,
                      sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    (args.output/"executables.json").write_text(json.dumps(executables,indent=2)+"\n")


if __name__=="__main__":
    main()
