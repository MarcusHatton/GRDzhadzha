#!/usr/bin/env python3
"""Check GRHDSpirals: python3 validate.py TEST DIRECTORY... [options]

  newtonian RUN REFERENCE   the frames of a run at a very large separation_rg
                            against those of the Newtonian code (spirals.cart,
                            am_conserving = 2) at the same times
  budget RUN                mass and angular momentum: the zones' changes
                            against the fluxes through the two edges (q = 0,
                            frames every step or the integral is the limit)
  infall RUN...             steady cold infall (--initial infall) against the
                            exact solution, and its order of convergence
  epicycle RUN              the radial oscillation (--initial kick, q = 0)
                            against the epicyclic frequency of Kerr
"""
import argparse
import os
import sys

import h5py
import numpy as np


def load(run):
    with h5py.File(os.path.join(run, "r_faces.h5"), "r") as h:
        mesh = {k: h[k][()] for k in h}
    folder = os.path.join(run, "frames")
    frames = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".h5"):
            with h5py.File(os.path.join(folder, name), "r") as h:
                frames.append({k: h[k][()] for k in h})
    return mesh, frames


def newtonian(runs, tol):
    (mesh, ours), (ref_mesh, ref) = map(load, runs)
    assert np.allclose(mesh["r_faces"], ref_mesh["r_faces"], rtol=1e-12), "different meshes"
    print(f"separation {mesh['separation_rg']:.3g} r_g, v/c at the inner edge "
          f"{np.sqrt(mesh['rg'] / mesh['r_faces'][0]):.2g}")
    print("frame      t     t difference   sigma (L1)   v_r/c_s (L1)   v_phi (L1)")
    worst = 0.0
    r = 0.5 * (mesh["r_faces"][1:] + mesh["r_faces"][:-1])[:, None]
    for k, (x, y) in enumerate(zip(ours, ref)):
        s, s0 = x["surface_density"], y["surface_density"]
        e = [np.abs(s - s0).sum() / s0.sum(),
             np.mean(np.abs(x["radial_velocity"] - y["radial_velocity"]) * np.sqrt(r) * mesh["mach"]),
             np.mean(np.abs(x["azimuthal_velocity"] / y["azimuthal_velocity"] - 1.0))]
        worst = max(worst, e[0])
        if k % max(1, len(ref) // 12) == 0 or k == len(ref) - 1:
            print(f"{k:5d} {x['t']:9.4f} {x['t'] - y['t']:12.2e} {e[0]:12.2e} {e[1]:13.2e} {e[2]:13.2e}")
    print(f"worst sigma difference {worst:.2e} over {min(len(ours), len(ref))} frames (limit {tol:g})")
    return worst < tol


def budget(runs, tol):
    mesh, fr = load(runs[0])
    rf = mesh["r_faces"]
    dphi = 2.0 * np.pi / fr[0]["surface_density"].shape[1]
    t = np.array([f["t"] for f in fr])
    good = True
    for name, total, flux in (("mass", "mass", "face_mass_flux"), ("angular momentum", "lz", "face_am_flux")):
        edge = np.array([(f[flux][0].sum() * rf[0] - f[flux][-1].sum() * rf[-1]) * dphi for f in fr])
        change = fr[-1][total] - fr[0][total]
        gained = np.sum(0.5 * (edge[1:] + edge[:-1]) * np.diff(t))
        error = abs(change - gained) / abs(fr[0][total])
        good &= error < tol
        print(f"{name}: change {change:.6e}, through the edges {gained:.6e}, unaccounted {error:.2e} of the total")
    return good


def infall(runs, tol):
    print("   n    rho (L1)    dr/dt (L1)   order")
    last = None
    for run in runs:
        mesh, fr = load(run)
        a, b = fr[0], fr[-1]   # the first frame is the exact solution
        rho = np.abs(b["surface_density"] / a["surface_density"] - 1.0).mean()
        vr = np.abs(b["radial_velocity"] / a["radial_velocity"] - 1.0).mean()
        n = a["surface_density"].shape[1]
        order = np.log(last[1] / rho) / np.log(n / last[0]) if last else np.nan
        print(f"{n:4d} {rho:12.3e} {vr:12.3e} {order:7.2f}")
        last = (n, rho)
    return rho < tol and order > 1.7


def epicycle(runs, tol):
    mesh, fr = load(runs[0])
    M, a = mesh["rg"], mesh["spin"] * mesh["rg"]
    r = 0.5 * (mesh["r_faces"][1:] + mesh["r_faces"][:-1])
    t = np.array([f["t"] for f in fr])
    vr = np.array([f["radial_velocity"].mean(axis=1) for f in fr])
    light = 1.0 / np.sqrt(M)
    omega = np.sqrt(M) / (r ** 1.5 + a * np.sqrt(M)) * light
    kappa2 = omega ** 2 * (1.0 - 6.0 * M / r + 8.0 * a * np.sqrt(M) / r ** 1.5 - 3.0 * a ** 2 / r ** 2)
    print("   r/r_g   kappa/Omega   exact    (Newtonian: 1)")
    errors = []
    for x in (7.0, 8.0, 10.0, 12.0, 16.0, 24.0):
        i = int(np.argmin(np.abs(r / M - x)))
        if not r[2] < r[i] < r[-3] or kappa2[i] <= 0.0:
            continue
        # the time between the first two zero crossings is half a period
        y = vr[:, i]
        k = np.nonzero(y[1:] * y[:-1] < 0.0)[0][:2]
        if len(k) < 2:
            continue
        cross = t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])
        measured = np.pi / (cross[1] - cross[0]) / omega[i]
        exact = np.sqrt(kappa2[i]) / omega[i]
        errors.append(abs(measured / exact - 1.0))
        print(f"{r[i] / M:8.2f} {measured:11.4f} {exact:10.4f}")
    return len(errors) >= 3 and max(errors) < tol


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tests = dict(newtonian=(newtonian, 1e-2), budget=(budget, 1e-3), infall=(infall, 1e-2), epicycle=(epicycle, 2e-2))
    parser.add_argument("test", choices=tests)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--tolerance", type=float)
    args = parser.parse_args()
    function, tol = tests[args.test]
    good = function(args.runs, args.tolerance or tol)
    print(args.test, "passed" if good else "FAILED")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
