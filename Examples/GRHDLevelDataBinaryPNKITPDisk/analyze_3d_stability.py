#!/usr/bin/env python3
"""Compare saved KITP mass/vertical flux histories and shear diffusion bounds."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PREFIX = "leveldata_binary_pn_kitp_disk_"


def table(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def metadata(path):
    with path.open() as stream:
        return dict(line.strip().split(maxsplit=1) for line in stream if line.strip())


def history(directory, incomplete_mass_unit=None):
    summary = directory / (PREFIX + "summary.txt")
    config = metadata(summary) if summary.exists() else {}
    hydro = table(directory / (PREFIX + "diagnostics.csv"))
    diag = table(directory / (PREFIX + "benchmark_diagnostics.csv"))
    if not np.array_equal(hydro["time"], diag["time"]):
        raise ValueError(f"Diagnostic timestamps differ: {directory}")
    if config:
        unit = float(config["rho_peak"]) * float(config["separation"])**2
    elif incomplete_mass_unit is not None and incomplete_mass_unit > 0:
        unit = incomplete_mass_unit
    else:
        raise ValueError(f"No summary in {directory}; supply --incomplete-mass-unit Sigma0*a^2")
    t = diag["orbits"]
    # Fluxes are normalized by Sigma0*a^2*Omega, whereas t is in orbits.
    inward = -2*np.pi*(diag["top_net_out"] + diag["bottom_net_out"])
    integrated = np.r_[0.0, np.cumsum(0.5*(inward[1:]+inward[:-1])*np.diff(t))]
    mass_change = (hydro["mass"] - hydro["mass"][0])/unit
    result = {
        "directory": str(directory),
        "start_orbits": float(t[0]), "end_orbits": float(t[-1]),
        "mass_change_in_sigma0_a2": float(mass_change[-1]),
        "integrated_vertical_inflow_in_sigma0_a2": float(integrated[-1]),
        "final_mass_over_segment_initial": float(hydro["mass"][-1]/hydro["mass"][0]),
        "failed_recoveries_in_segment": int(hydro["failed_recoveries"][-1]-hydro["failed_recoveries"][0]),
        "vertical_flux_convention": config.get("vertical_flux_diagnostic", "cell_centered_estimate" if config else "unspecified_no_summary"),
    }
    return result, t, mass_change, integrated, diag


def diffusion_bounds(directory):
    config = metadata(directory / (PREFIX + "summary.txt"))
    dx, a = float(config["dx"]), float(config["separation"])
    nu = float(config["nu_in_binary_units"])*a*a*float(config["binary_angular_velocity"])
    columns = {}
    for path in sorted(directory.glob(PREFIX + "initial_xz_rank*.csv")):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                columns.setdefault(float(row["x"]), []).append((float(row["z"]), float(row["rho"])))
    results = []
    for x, entries in sorted(columns.items()):
        rho = np.array([density for _, density in sorted(entries)])
        if len(rho) != int(config["num_z_cells"]) or np.any(rho <= 0):
            raise ValueError("Incomplete or nonpositive initial column")
        low, high = np.minimum(rho[:-1], rho[1:]), np.maximum(rho[:-1], rho[1:])
        record = {"x_in_a": x/a, "max_adjacent_density_ratio": float(np.max(high/low))}
        for name, density in (("arithmetic", 0.5*(low+high)), ("harmonic", 2*low/(1+low/high))):
            mu = nu*density/(dx*dx)
            diagonal = np.zeros(len(rho))
            diagonal[:-1] += mu/rho[:-1]
            diagonal[1:] += mu/rho[1:]
            off = -mu/np.sqrt(rho[:-1]*rho[1:])
            symmetric_operator = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
            rate = np.linalg.eigvalsh(symmetric_operator)[-1]
            record[name + "_ssprk2_dt_limit"] = float(2/rate) if rate > 0 else None
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--initial-run", type=Path, help="Saved initial x-z slice for a 1D shear stability estimate")
    parser.add_argument("--incomplete-mass-unit", type=float, help="Explicit Sigma0*a^2 for runs without a final summary")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    report = {"runs": [], "notes": [
        "Vertical flux alone is not a closed mass budget: radial transport and sinks also act.",
        "Old boundary fluxes are cell-centered estimates, not numerical face fluxes.",
        "Diffusion bounds apply only to frozen-density 1D Newtonian shear with zero end flux; not the full GRHD system.",
    ]}
    for directory in args.runs:
        result, t, mass, inflow, diag = history(directory, args.incomplete_mass_unit)
        report["runs"].append(result)
        label = directory.name.removeprefix("kitp_3d_")
        line, = axes[0].plot(t, mass, label=label)
        axes[0].plot(t, inflow, "--", color=line.get_color())
        axes[1].plot(t, diag["height_rms_in_a"], color=line.get_color())
        axes[2].plot(t, diag["vz_rms_in_aOmega"], color=line.get_color())
    axes[0].set_title("Solid: mass change since segment start; dashed: integrated vertical influx")
    axes[0].set_ylabel(r"Mass / $\Sigma_0 a^2$")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel(r"RMS height / $a$")
    axes[2].set_ylabel(r"RMS $v_z$ / $a\Omega$")
    axes[2].set_xlabel("Binary orbits")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "mass_and_vertical_motion.png", dpi=160)
    plt.close(fig)
    if args.initial_run:
        report["initial_diffusion_bounds"] = diffusion_bounds(args.initial_run)
        report["initial_diffusion_run"] = str(args.initial_run)
    path = args.output_dir / "stability_analysis.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)
    for result in report["runs"]:
        print(json.dumps(result))
    if args.initial_run:
        print("Most restrictive old shear column:", min(report["initial_diffusion_bounds"], key=lambda r: r["arithmetic_ssprk2_dt_limit"]))


if __name__ == "__main__":
    main()
