# Spirals in a relativistic Keplerian disk

A thin, locally isothermal disk around one black hole, stirred by a companion
on a circular orbit outside it. It is the relativistic counterpart of the
Newtonian `spirals.cart`: the same problem, mesh, reconstruction, Riemann
solver, time stepping and boundaries, with the fluid equations replaced by
GRHD in the equatorial plane of Kerr. As the speed of light goes to infinity
it gives the Newtonian code's `am_conserving = 2` answer.

## Units

Lengths and times have G M = 1, M being the disk's hole, as in the Newtonian
problem: the disk spans `r0 = 0.1` to `r1 = 4` and the companion is at
`a = 10`. One more number, `--separation-rg` (a in units of r_g = G M / c^2),
says how relativistic that is. In these units r_g = a / separation_rg and
c = r_g^(-1/2).

| `--separation-rg` | inner edge, r0 = 0.1 | ISCO (no spin) |
| --- | --- | --- |
| 1e12 | 1e10 r_g | Newtonian |
| 600 | 6 r_g | at r0 |
| 100 | 1 r_g, inside the horizon | r = 0.6 |

## Equations

**Spacetime** (`Source/Background/EquatorialKerrSchild.hpp`). Kerr in
Kerr-Schild coordinates (r, phi, z) near the plane, regular through the
horizon, so the mesh may start inside it: nothing there can affect the disk,
and `--inner outflow` is then exact. The companion adds its Newtonian tidal
potential to the lapse, alpha^2 -> alpha^2 + 2 Phi, with its direct and
indirect terms. That is its leading effect while a >> r_g; the companion's
own relativistic corrections, and those to its orbit, are left out.

**Gas** (`Source/Matter/GRHD/IsothermalEOS.hpp`). Rest mass D and momentum
S_i are evolved; p / rho = G M / (r mach^2) is prescribed, so there is no
energy equation. Then h is known and W = sqrt(1 + S^2 / (D h)^2): the
primitives need no iteration.

**Scheme.** Finite volumes on rings with dr = r dphi. The flux, HLLE and
metric-source kernels are the shared ones in `Source/Matter/GRHD`, here with
fluxes weighted by sqrt(gamma), so mass is conserved to rounding. S_phi is
the angular momentum, and nothing but the companion is a source of it, so it
is conserved too. PLM (minmod) acts on rho, dr/dt and r dphi/dt, and RK2 is
Heun's.

**Start.** Uniform density on circular geodesics; inside the ISCO, the
geodesic that plunges from it.

## Build and run

    export GRCHOMBO_SOURCE=/path/to/GRChombo/Source
    make -C Examples/GRHDSpirals all -j8
    srun -n 48 Main_GRHDSpirals3d.*.ex --n 256 --inner outflow \
      --separation-rg 100 --orbits 223.6 --frames 200 --out output/a100

About 0.3-0.8 million zone updates per second and core. `--orbits` counts
orbits at r = 1 (a binary orbit is 22.36 of them for q = 1, a = 10).

| Option | Default | |
| --- | --- | --- |
| `--n` | 256 | zones in azimuth; the rings follow |
| `--r0 --r1 --a --q --mach --sigma0` | 0.1 4 10 1 10 1 | the problem |
| `--separation-rg --spin` | 1000 0 | the spacetime; spin is J c / (G M^2) |
| `--inner --outer` | fixed | `fixed` or `outflow` |
| `--cfl --theta` | 0.4 1.5 | time step, minmod |
| `--orbits --frames --out` | 1 100 output/spirals | what is written |
| `--minutes`, `--restart` | | stop early; go on from `checkpoint.h5` |
| `--initial` | disk | `infall` and `kick` are for the tests |

Each `frames/NNNN.h5` has the Newtonian code's report names and units
(`surface_density`, `radial_velocity`, `face_mass_flux`, `face_am_flux`, ...)
and two more: `mass_density`, the conserved rest mass per flat area r dr dphi
(`surface_density` is the proper one), and `companion_torque`. Velocities are
the coordinate ones, dr/dt and r dphi/dt.

## Tests

`Tests/GRHDEquatorialKerrTest` checks the geometry. `validate.py` checks runs:

| Test | Result (2027-01-01) |
| --- | --- |
| Newtonian limit, q = 1, n = 64, t = 56 (50,000 steps), a = 1e12 r_g | sigma within 2e-7 (L1) of the Newtonian code |
| the same, a = 1e6 r_g | within 3e-4; the difference falls as v / c |
| mass and angular momentum budget, spin 0.7, a = 60 r_g, through the horizon | closes to 3e-8 and 2e-8 |
| 1 rank and 4 | identical bits |
| cold infall from rest, spin 0.6, r = 1.5 to 20 r_g, n = 64 and 128 | density error 5e-4 and 1.2e-4, order 2.0 |
| epicyclic frequency, r = 7 to 24 r_g, spin 0 and 0.9 | within 3e-4 of Kerr's |

## Limits

The disk is a plane: no vertical structure, tilt or warp. The companion is
weak-field and its orbit Newtonian, so a should stay well above 10 r_g. No
viscosity, self-gravity or inspiral.
