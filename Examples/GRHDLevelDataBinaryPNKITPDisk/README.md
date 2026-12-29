# KITP circumbinary disk driver

This fixed-background GRHD driver initializes the KITP circumbinary disk,
including alpha viscosity and binary sink terms. The current defaults use a
binary separation of 8, `alpha = 0.03`, sink size 1, and sink rate `1e4`.

The first positional argument is the absolute final simulation time:

```sh
srun -n 16 ./Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex 500
```

Checkpoints are written every 50 time units and at the final timestep under
`output/checkpoints`. A restart restores the complete state, physical ghost
zones, simulation time, timestep and frame counters, diagnostics baseline,
and primitive-recovery counters. The MPI rank count may differ from the run
that wrote the checkpoint.

```sh
srun -n 16 ./Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex 750 \
  --restart output/checkpoints/checkpoint_step_00025000.bin
```

Useful options are `--checkpoint-interval`, `--output-dir`, `--num-cells`,
`--num-z-cells`, `--domain-length`, and `--no-frames`. Grid and physical
parameters that affect evolution are validated against checkpoint metadata;
the requested final time and MPI rank count are intentionally allowed to
change.

## Weak field KITP comparison

The opt-in `--benchmark paper` and `--benchmark sailfish` presets use a
prescribed equal-mass circular binary, not a live NR evolution. They implement
the density and velocity profiles in equations 2-10 of
[Duffell et al.](https://arxiv.org/html/2402.13039v3#S3), constant kinematic
viscosity, and a locally isothermal energy projection throughout evolution.
The positional-time interface above remains the legacy, adiabatic setup.

| Quantity | Benchmark default |
| --- | --- |
| Binary separation | `a=1000`, total mass `M=1`, so `M/a=0.001` |
| Grid | `512 x 512 x 1`, square width `12a` |
| Cell width | `0.0234375a`; sink radius spans only 2.13 cells |
| Initial cavity | `Rcav=2.5a`, `delta=1e-5` |
| Mach parameter | `10` |
| Viscosity | `nu=0.001 a^2 Omega`, no alpha viscosity |
| Gravitational softening | `0.05a` |
| Standard sink | radius `0.05a`, rate `10 Omega`, kernel `exp[-(r/rs)^4]` |
| Surface density normalization and floor | `Sigma0=1`, floor `1e-10` |
| End time | 1 binary orbit |
| Output and checkpoint cadence | 0.01 and 0.25 binary orbits |

The two pressure conventions are deliberately separate:

- `paper`: `p/rho = -Phi/Mach^2`, the isothermal interpretation of equation 4.
- `sailfish`: `p/rho = -Phi/(gamma Mach^2)` with `gamma=5/3`, matching
  `/home/mjhatto/sailfish-v0.8/src/sailfish.cpp`, including its local-isothermal
  reset. This local source is not assumed identical to the published run.

Here `rho` is interpreted as surface density for the single-plane calculation.
Mass diagnostics integrate with `dx^2`, not `dx^3`. Multiple z cells enable
full 3D evolution; see the vertical-structure details below.

The conservative thermal projection preserves Valencia `D` and `S_i`, changing
only energy. The benchmark sink scales `D`, `S_i`, and `tau` by the same
exponential factor, limited at the density floor; it cannot add a stationary
atmosphere reservoir. Its integration differs from Sailfish's explicit source
update even when the continuum prescription matches. The local Sailfish source
uses `sink_rate` directly as an inverse code time, despite its configuration
comment referring to a viscous rate.

```sh
# From the repository root, inside a compute allocation with the build environment loaded:
export GRCHOMBO_SOURCE=/home/mjhatto/GRChombo/Source
make -C Examples/GRHDLevelDataBinaryPNKITPDisk all -j1
exe=Examples/GRHDLevelDataBinaryPNKITPDisk/Main_GRHDLevelDataBinaryPNKITPDisk3d.Linux.64.mpicxx.gfortran.OPTHIGH.MPI.ex
"$exe" --benchmark sailfish --num-cells 96 --orbits 0.01 \
  --output-orbits 0.002 --checkpoint-orbits 0.005 --no-frames \
  --output-dir output/kitp_smoke
python3 Examples/GRHDLevelDataBinaryPNKITPDisk/validate_benchmark.py output/kitp_smoke
```

`--orbits` is the absolute end time in orbital periods, including on restart.
`--separation`, `--domain-in-a`, `--nu`, `--sink-radius-in-a`, and
`--sink-rate-in-omega` expose the physical scaling. `--nu 0` and
`--sink-rate-in-omega 0` disable those terms for isolation tests. Use
`--output-orbits` and `--checkpoint-orbits`, not the legacy dimensional options.
Restart with the same evolution and output options plus `--restart FILE` and
a later `--orbits`; rank count and output directory can change. Checkpoints
from before this thermal/stage update are intentionally rejected rather than
silently changing their evolution.

## Validation and diagnostics

`KITPBenchmarkTest` tests the orbit, density and velocity profiles, both pressure
conventions, vertical normalization, conservative thermal projection (including
an active pressure floor), viscous shear, and non-injecting sink decay.
`validate_benchmark.slurm` adds independently evaluated initial-profile checks,
short evolutions, and restart equivalence using 1, 2, and 4 MPI ranks.

The `_benchmark_diagnostics.csv` file reports orbit count, cavity mass at
`r<2a`, density-floor fraction, thermal-closure error, and separate inward and
outward mass fluxes around each moving body. Fluxes are approximated over an
annulus centered on `r=0.2a` of width `dx`, using coordinate transport velocity
relative to the body. They are normalized by `Sigma0 a^2 Omega`; positive
`net_out` is outward. These are finite-radius shell estimates, not exact
control-volume budgets, sink accretion rates, or horizon fluxes. They require
spatial convergence. Recovery, floor, and conserved-reset counters include all
explicit stage-recovery calls.

Initial and final CSV slices include both Eulerian and coordinate transport
velocities. A Sailfish comparison must use `transport_vx` and `transport_vy`,
normalized by `a Omega`, and pressure normalized by `Sigma0 (a Omega)^2`.

`sailfish_reference.cfg` configures the local Newtonian source on a `96^2`
grid with matching dimensional parameters. Compile that source into scratch,
leaving the home-directory checkout unchanged:

```sh
source /home/mjhatto/Chombo/env_grchombo.sh
repo=$PWD
reference=output/kitp_reference
mkdir -p "$reference"
mpicxx -std=c++17 -O3 -DVAPOR_CPU \
  -I/home/mjhatto/sailfish-v0.8/vapor/include \
  -I/home/mjhatto/opt/hdf5-parallel/include \
  /home/mjhatto/sailfish-v0.8/src/sailfish.cpp \
  -L/home/mjhatto/opt/hdf5-parallel/lib -lhdf5 -lz -ldl -lm \
  -o "$reference/sailfish.ex"
(
  cd "$reference"
  ./sailfish.ex --new-session \
    "$repo/Examples/GRHDLevelDataBinaryPNKITPDisk/sailfish_reference.cfg" \
    outdir=newtonian
)
```

Read `__time__` from the last Sailfish `prods.*.h5`, which is in orbital periods,
and use that value for the GRHD `--orbits` argument. Sailfish may step past its
requested end time. The comparison script rejects mismatched times, grids,
nonfinite fields, and inconsistent initial data; evolved error norms are
reported without asserting physical convergence. It needs NumPy and h5py.

```sh
python3 Examples/GRHDLevelDataBinaryPNKITPDisk/compare_sailfish.py \
  "$reference/grhd" "$reference/newtonian" --report "$reference/comparison.json"
```

The `96^2` matched-time test at 0.01025 orbit gave relative density L1 differences
of `4.22e-5` globally and `2.30e-4` inside `r<2a`, with no GRHD failed recoveries,
floor events, or conserved resets. This is a short-time consistency check, not
a demonstration of evolved cavity agreement. The independent MPI restart test
reproduced the uninterrupted state exactly at 0.002 orbit.

`run_benchmark.slurm` prepares a one-orbit, `512^2` pilot using 16 MPI ranks,
32 GB, and a 24-hour cap, with checkpoints every 0.05 orbit. Review its parameters
and allocation account before submission. Its final validation deliberately
flags any floor or reset events for inspection; a flag does not discard outputs.

## Sailfish Minidisk Initial Data

`--benchmark sailfish --initial-data minidisks --num-z-cells 1` selects the
equal-mass, fixed-separation planar setup from the local
`/home/mjhatto/sailfish-v0.8/src/sailfish.cpp` (`Setup::minidisks`). It does not
use the older effective-potential torus example. The KITP default and its
checkpoint signatures remain unchanged.

The two disks have sharp edges, constant surface density, and velocities equal
to the body's orbital velocity plus `sqrt(m_i/r_i)` in the local prograde
azimuthal direction. Initial disk pressure is
`Sigma*m_i/(sqrt(r_i^2+softening^2)*Mach^2*gamma)`. The uniform atmosphere
is stationary inside `r <= a/2+rout` and rotates at `sqrt(M/r)` outside.
Its pressure uses the combined binary potential. Coordinate velocities are
converted to Eulerian GRHD velocities using the lapse and shift. Speeds above
the configured GRHD limit are rejected, not silently clipped.

Options: `--minidisk-rin 0`, `--minidisk-rout 0.3` (both in units of `a`),
`--minidisk-density 1`, and `--minidisk-atmosphere 1e-6`. The atmosphere is
distinct from the numerical density floor. The planar version uses one z cell
and supports equal masses and numeric non-overlapping disk radii. A separately
defined 3D extension is described below. Newtonian Keplerian initial data
are not an exact relativistic or pressure-supported binary equilibrium.
The minidisk preset uses density-scaled primitive-recovery tolerance to retain
pressure accuracy in the tenuous atmosphere, without changing planar KITP.

```sh
"$exe" --benchmark sailfish --initial-data minidisks \
  --num-cells 128 --num-z-cells 1 --domain-in-a 2 --initial-only \
  --nu 0 --sink-rate-in-omega 10 --output-dir output/minidisks_initial
python3 Examples/GRHDLevelDataBinaryPNKITPDisk/validate_minidisks.py output/minidisks_initial
```

For evolution, replace `--initial-only` with `--orbits 0.002`, for example.
Keep `--nu 0`: this test is inviscid, with the existing artificial sinks
enabled at rate `10*Omega_bin` and radius `0.05a`.
The usual binary-potential isothermal projection starts with the first
evolution step; the exported fresh initial state retains Sailfish's host-only
disk pressure. Minidisk checkpoints have distinct signatures, including the
four initial-data parameters. Use `validate_minidisks.py`, not the KITP radial
profile validator. Output filenames retain the existing driver prefix.

The isolated minidisk preset now enforces no inward numerical mass flux at
the physical x/y faces, retaining outward flux and pressure traction. This
does not change KITP boundaries or initial density/velocity/pressure profiles.
The `sailfish_minidisks_v2_diode` checkpoint signature rejects old minidisk
checkpoints: do not restart a boundary-contaminated state as a corrected run.

**Spacetime and sinks:** this driver evolves Valencia GRHD on the prescribed,
softened `CircularBinaryPN` metric, not a horizon-resolving binary solution of
Einstein's equations. Spatial metric/lapse/shift derivatives, the extrinsic
curvature energy source, and the time-dependent metric-volume source are
enabled. Viscosity is Newtonian; the thermal reset and sinks are additional
phenomenological prescriptions. A nonzero `--sink-rate-in-omega` removes
conserved mass, momentum, and energy exponentially: it is an artificial sink,
not horizon accretion. Setting it to zero disables that removal but does not
create horizons. The command above disables viscosity but retains sinks.

Validation: the `128^2` exported initial state matches the independent Sailfish
formulas to relative pressure error below `9e-8`; density and coordinate
velocity errors are smaller. A `64^2` inviscid run through `0.002` orbit with
sinks enabled has zero failed recoveries, floors, or conserved resets.
A sink-free run over the same interval also passes, with exactly identical
full checkpoint states after restart. These are short implementation tests,
not evidence of long-time disk stability. Enabling the inherited planar
viscosity (`nu=0.001`) failed the recovery checks for these sharp-edged disks;
viscous minidisk evolution is not validated or repaired by this addition.

### Minidisk Boundary Investigation

Job 17784960 was cancelled at the user's request after 1.5 saved orbits.
Its zero-gradient x/y boundary was not an outflow-only boundary: gas at an
inward-moving edge was extrapolated into ghost cells, effectively supplying
an unlimited external reservoir. In a box only `2a` wide, this overwhelmed
the sinks. The saved mass increased from 573112 to 11860117.

`MinidiskBoundaryAudit` reads a compatible checkpoint and evaluates the exact
reconstructed face fluxes and the semidiscrete proper-mass derivative,
including the changing metric volume. It does not advance or write the state.
It reports both the original boundary and a no-inflow counterfactual for the
same snapshot. Rates are in the driver's code mass/time units.

| Saved orbit | Net boundary inflow | Hydro mass derivative | Sink mass derivative |
| --- | --- | --- | --- |
| 0.25 | 0.8101 | 0.8123 | -0.2618 |
| 0.5 | 2.2818 | 2.2850 | -0.2407 |
| 1.0 | 44.6544 | 44.3083 | -51.9350 |
| 1.5 | 279.2961 | 279.1212 | -19.7027 |

At 1.5 orbits, the no-inflow treatment gives zero inward face flux and a
hydro mass derivative of -100.6132 instead. The remaining discrepancy between
the hydro derivative and net face flux is small geometric discretization
error, not the dominant source of the mass growth. These are instantaneous
rates, not an integrated budget or a corrected evolution of the old state.
The original checkpoints remain in that run's `attempt_0_t83XUm/checkpoints`.
Audit output and the pre-fix audit executable are in
`output/minidisks_2d_128x128_inviscid_10orbits_20261020T230800Z/investigation`.
The frozen executable there can read the old signature; the rebuilt audit
uses the corrected signature. Invoke either with the original run parameters
and `--restart CHECKPOINT`.

A matched single-rank `32^2` control through 0.5 orbit changed only the x/y
boundary treatment. The original boundary gave mass 623812.92375 from initial
600611.01465 (+3.863%); the diode gave 279446.69392 (-53.473%). Both controls
had zero recovery failures, floors, or conserved resets. This reproduces mass
creation without MPI decomposition or recovery failures and removes it by
changing only the boundary. The substantial corrected-run mass loss is not
evidence of stable disks; this coarse experiment isolates the boundary bug.
The comparison plot is `investigation/boundary_control_half_orbit.png` under
the run directory. All-axis diode unit tests pass, and a restart from an old
minidisk checkpoint is rejected as intended. No replacement long run was
submitted during this investigation.

### Longer Minidisk Movie Run

`run_minidisks_2orbits_movie.slurm` runs fresh corrected minidisks for two
orbits on a `64^2 x 1` grid in a `2a` box. It retains `nu=0`, sink radius
`0.05a`, sink rate `10*Omega_bin`, and the no-inflow x/y boundaries. Its
request is four MPI ranks, 4 GB, and four hours, with the last fifteen minutes
reserved for postprocessing. Frames are written every 0.01 orbit and full
checkpoints every 0.1 orbit. Use a prepared frozen bundle with a compatible
zero-time seed, as for the earlier script; requeues select the newest complete
checkpoint. This starts a new run, not the contaminated old checkpoint.

The script also accepts optional second and third arguments for the number
of x/y cells and box width in `a`. The wider, finer rerun uses `160 2.5`:
the box is 25% wider than the `64^2`, `2a` case, while `dx/a` falls from
0.03125 to 0.015625. It uses the same frozen simulation executable and
physics as the completed two-orbit movie, starts fresh rather than resampling
an old checkpoint, and requests 16 MPI ranks and 8 GB via `sbatch` overrides.
The four-hour cap, output cadence, checkpoint cadence, and movie settings are
unchanged. Prepare a matching seed before submitting a different grid.

The `160^2`, `2.5a` initial state passes the profile validator, but its
0.002-orbit smoke evolution recorded 40 failed recoveries/conserved resets
and failed validation. Treat the wider, finer run as a diagnostic comparison,
not a validated higher-resolution result. The validator remains unchanged.

Minidisk frames now include atomic `frame_NNNN_density.csv` files containing
`time,x,y,sigma` at full precision, in addition to the existing PPM previews.
`make_2d_minidisk_movie.py` renders these with magma and fixed log10 limits
`[-3, 0.5]`, moving binary/sink markers, mass fraction, and recovery counts.
It validates grid shape/order, positive finite density, contiguous frame
indices, and strictly increasing physical times. It merges repeated frame
indices across restart attempts by latest completed write and records source
files/times in a JSON manifest beside the MP4. It never follows live writes.
The job renders the movie before checking simulation validation, preserving
both the movie and a separate numerical-validation status. On an evolution
error or soft timeout, it attempts a partial movie of completed frames.

The KITP-only final minimum-mass check no longer applies to isolated
minidisks, which may physically drain without resupply. This does not relax
primitive-recovery validation; mass loss is still recorded and shown in the
movie. The smoke test covers three real simulation frames, a passing
`validate_minidisks.py` check, and successful H.264 encoding/decoding.

The early primitive-recovery failures remain a separate validation concern.
In particular, the copied unsoftened Keplerian rotation is not equilibrium
inside this metric's `0.05a` softened core. The boundary fix does not claim
to correct that initial transient or establish long-time convergence.

The separate CCZ4 coupling in `GRHDCCZ4LevelOperator.hpp` uses the static
metric-source finite-volume path. At this audit, neither that wrapper nor
`GRHDMatter::add_matter_rhs` adds the `-q*d_t log(sqrt(gamma))` correction
used by the analytic time-dependent operator for non-densitized variables.
That NR path therefore needs a dedicated correction/test before claiming
complete time-dependent GRHD coupling. It is not used by this driver and
has not been changed as part of the minidisk initial-data addition.

### Continuations to Ten Total Orbits

The 2026-11-18 continuations resume the existing `160x160x1`, `2.5a` planar
run at two orbits and the `96x96x25`, `2a` stratified run at one orbit. They
target ten **total** orbits, retaining the frozen executables, inviscid
physics, sinks, output cadences (0.01/0.02 orbit), and 0.1-orbit checkpoints.
The original runs reached their targets but failed numerical validation;
these continuations are explicitly diagnostic, not validated production runs.

`continue_minidisks.slurm` launches `continue_minidisks.py` with a prepared
bundle containing `continuation.json`, a copied `restart_seed.bin`, the frozen
executable/source/helpers, and original initial-data references. Checksums
and checkpoint completeness are checked before evolution. Requeues select
the newest compatible checkpoint in that bundle. A nonblocking lock prevents
two jobs from evolving the same bundle simultaneously. Use `--check-only`
on the Python launcher for a preflight without running the simulation.

Each attempt records the exact command, restart origin, known parent issues,
and separate simulation/validation/plot statuses in `completion.json`.
`evolution_complete.txt` means the target time was reached, not that numerical
validation passed. Final figures and time-resolved density data are retained;
the validators and inherited recovery counters are not relaxed or reset.

Submitted jobs 21091097 (2D) and 21091099 (3D) use 16 MPI ranks and 8 GB each,
with 6-hour/48-hour caps. Their bundles are under `output/`:
`minidisks_2d_160x160_resume_to_10orbits_20261119T021541Z` and
`minidisks_3d_96x96x25_resume_to_10orbits_20261119T021541Z`.
The measured parent evolution times, 43m20s for two planar orbits and
3h26m08s for 0.99 stratified orbits, predict about 2.9h/31.2h remaining.
These estimates exclude queue delay and assume comparable hardware/timesteps.

### Stratified 3D Minidisks

For `--initial-data minidisks --num-z-cells N` with `N > 1`, the disk and
atmosphere parameters remain surface densities. Outside the disk columns,
`rho_atmo=Sigma_atmo/Lz`. Inside each disk column,
`rho=rho_atmo+(Sigma_disk-Sigma_atmo)*G(z;H)`, where `G` is a cell-averaged
Gaussian normalized over the finite z domain. Thus each initial column
integrates to exactly the matching 2D density, including the atmosphere.

The local thickness is `H^2=c_iso,mid^2/Omega_z^2`, with
`c_iso,mid^2=(-Phi_mid)/(Mach^2*gamma)` and
`Omega_z^2=sum_i m_i/(R_i^2+softening^2)^(3/2)`. This is a thin-layer
Newtonian hydrostatic estimate for the weak-field softened binary, not an
exact GR or discrete vertical equilibrium. Initial 3D pressure uses the full
binary potential at `(x,y,z)`, matching the later isothermal projection.
It deliberately differs from the planar Sailfish host-only initial pressure.
Disk velocities retain the Sailfish local Keplerian plus orbital boost, but
are weighted by the disk fraction of volume density to blend into stationary
background gas at high z. Initial coordinate vertical velocity is zero.

All three physical boundary directions forbid inflow. The dedicated
`sailfish_minidisks_3d_v1` signature distinguishes these states; existing 2D
minidisk and KITP signatures and evolution are unchanged. The shared Gaussian
helper preserves the existing KITP cell-average formula. Use
`validate_minidisks_3d.py`, not the KITP column-profile validator, for this
initial data. It checks the column integrals, independent vertical profile
and pressure formulas, reflection symmetry, thermal closure, recovery and
floor budgets, and the vertical boundary fluxes.

`run_minidisks_3d_1orbit.slurm` requests 16 MPI ranks, 8 GB and eight hours
for a fresh `96^2 x 25` run in a `2a x 2a x 0.520833a` box, with no
viscosity and the same `0.05a`, `10*Omega_bin` sinks as the planar run.
After the first 0.01 orbit it requires validation to pass before continuing
to one orbit. Outputs are every 0.02 orbit and checkpoints every 0.1 orbit,
plus segment endpoints. It is restart-aware and saves final column-density
and vertical-slice plots. This is exploratory: the innermost scale heights
remain smaller than a cell, so it is not a convergence or accuracy claim.

## Three-dimensional benchmark

Adding `--num-z-cells NZ` with `NZ>1` enables vertical hydrodynamic fluxes,
gravity, and the full three-dimensional Newtonian viscous tensor, including
vertical momentum and work. The 2D operator and its checkpoint signature are
unchanged. The `kitp_3d_v2` signature rejects checkpoints from earlier 3D
implementations, including the original small-box runs: those must not be
continued with the corrected viscosity and boundary treatment. Start a fresh
3D run; the saved original executables can still read their own checkpoints.
Checkpoint I/O streams one global z-plane at a
time instead of replicating the full volume on every rank, retaining the
existing file format and 2D restart compatibility.

The initial vertical profile uses `H/r = aspect_ratio/sqrt(pressure_divisor)`:
`0.0774597` for the default Sailfish pressure convention (`gamma=5/3`), or
`0.1` for the `paper` pressure convention. This matches the far-field
isothermal pressure scale height; it is not an exact equilibrium in the
binary potential or the relativistic metric. Each cell contains the integral
of the Gaussian over that cell, normalized over the finite vertical domain.
Thus `sum(rho*dz) = Sigma + rho_floor*Lz`, even for a thin or truncated column.
This finite-box normalization differs from the infinite-domain Gaussian at
large radii where the vertical box clips the disk. It requires a box-height
convergence test. Some vertical readjustment is still expected.

In 3D, viscous face coefficients use the harmonic mean of adjacent densities.
The previous arithmetic mean coupled dense disk gas to tenuous atmosphere
with an effective diffusivity far larger than the prescribed kinematic `nu`.
The explicit 3D viscous timestep is now limited to `0.04 dx^2/nu`; the 2D
arithmetic mean and `0.15 dx^2/nu` limit are unchanged. The top and bottom
boundaries block inward numerical mass flux, retaining pressure traction
and allowing outflow. Radial boundaries are unchanged. These are numerical
stability and boundary fixes, not a replacement for resolution or box-height
convergence studies.

The density floor is `1e-10 Sigma0/a`, rather than the 2D surface-density floor.
The 3D pressure-recovery residual tolerance is `1e-12 max(D,abs(tau))`, to
resolve tenuous cells without changing the existing 2D recovery. Atmosphere
floor events are counted, not hidden. `_floor_audit.txt` reports the gross
added/removed `D*dx^3` and the largest density of any mass-modified cell.
It includes all explicit RK-stage recoveries **since this process started**;
it is not checkpoint-cumulative or an exact physical source budget. The audit
is intended to distinguish negligible atmosphere replenishment from changes
to resolved disk gas.

New outputs include `_initial_columns_rankNNNN.csv` and
`_final_columns_rankNNNN.csv` with `Sigma=int(rho dz)`, and matching `_xz_`
files with volume-density slices. These projections are also written beside
each density frame. The meridional slice is at the central y-cell coordinate,
not exactly `y=0` on an even grid. Compare column density, not midplane volume
density, with 2D. The 3D diagnostic CSV adds mass-weighted height, vertical
velocity, and signed top/bottom fluxes from the same reconstructed numerical
faces used by the solver, with the face metric volume factor. Earlier outputs
used cell-centered estimates; the summary now identifies this convention as
`vertical_flux_diagnostic reconstructed_face`. Body-centered flux shells
are spherical in 3D and remain approximate cell-centered diagnostics. These
outputs are not a complete finite-volume mass budget.

```sh
"$exe" --benchmark sailfish --num-cells 64 --num-z-cells 33 \
  --orbits 0.005 --output-orbits 0.001 --checkpoint-orbits 0.0025 \
  --no-frames --output-dir output/kitp_3d_smoke
python3 Examples/GRHDLevelDataBinaryPNKITPDisk/validate_3d.py output/kitp_3d_smoke
python3 Examples/GRHDLevelDataBinaryPNKITPDisk/plot_3d_density.py output/kitp_3d_smoke \
  --output output/kitp_3d_smoke/plots/final_density.png
```

The plotting command requires NumPy and Matplotlib. The standalone C++ tests
cover discrete column normalization and every 3D viscous stress direction,
cold primitive round trips over ten decades in density, stable conservative
shear and normal viscous decay across a ten-billion-to-one density jump,
coupled periodic 3D decay with layered and checkerboard density contrasts,
and no-inflow boundary fluxes with nonzero shift and periodic boundaries.
`validate_3d_stability.slurm` compares a corrected half-orbit 3D run with
the saved original executable, checks cross-rank restarts, and checks that
old and corrected 2D checkpoint states agree. It requests eight ranks,
16 GB, and one hour; review before submission.
`validate_3d.slurm` prepares a four-rank, 8 GB, 30-minute validation job with
cross-rank restart and old 2D checkpoint checks. It requires user review before
submission. The Python validator checks symmetry, normalization, thermal
closure, zero recovery failures, and negligible floor mass changes confined
to atmosphere. The coarse smoke grids test the implementation, not minidisk
resolution or physical convergence.

`analyze_3d_stability.py RUN... --output-dir DIRECTORY` plots mass change,
integrated vertical flux, height, and vertical speed from saved diagnostics.
With `--initial-run RUN`, it also calculates frozen-density 1D shear diffusion
stability bounds for arithmetic and harmonic face means using the initial
x-z slice. These are suboperator estimates, not full-system GRHD bounds.
For interrupted runs without a summary, supply their known `Sigma0*a^2` using
`--incomplete-mass-unit`; the script does not assume the normalization.

Corrected verification on 2026-10-19 reached 0.5 orbit on `64^2 x 17` with
zero failed recoveries, exact exported vertical reflection symmetry, and zero
inward vertical numerical flux. Gross floor-added mass was `4.43e-10` of the
initial mass, with no floor-removed mass; the largest modified cell had
`D/rho_floor=1.00581`. The total mass nevertheless increased by 11.2%:
radial boundaries are unchanged and a complete mass budget remains necessary.
This coarse test establishes short-time numerical behavior, not physical
convergence or long-time stability. A separate small 2D old/new comparison
gave exactly equal full checkpoint states, and an old 3D checkpoint was
rejected explicitly. The shared fixed-background regression tests also pass.

The following timings and production results predate the `kitp_3d_v2` fixes.
Original serial verification reached 0.005 orbit on `64^2 x 33` in 140.58 seconds,
with a peak resident size of 447416 KiB. No primitive recovery failed; gross
floor-added mass was `2.03e-14` of initial mass and every mass-modified cell
had `D < 1.001 rho_floor`. Vertical reflection symmetry was exact in the
exported slice and the initial column error was below `1.9e-14`.
The `32^2 x 17` serial restart and an existing `64^2 x 1` checkpoint restart
both reproduced the full uninterrupted state exactly. MPI validation job
17215972 subsequently passed in 54 seconds, including exact cross-rank 3D
restart agreement and old 2D checkpoint compatibility.

`run_3d_benchmark.slurm` configures the completed 0.1-orbit pilot:
`512^2 x 129`, unchanged horizontal resolution, vertical bounds approximately
`+/-1.51a`, 32 MPI ranks on one node, 128 GB, and a 24-hour cap. Its checkpoints
are every 0.025 orbit and density projections every 0.005 orbit. Each full
checkpoint is about 10.2 GB; allow roughly 50 GB for the run outputs.
Job 17217228 completed in 9h51m22s, with 1198 steps, no recovery failures,
a relative mass change of `+0.00044937`, and gross floor-added mass of
`2.19e-12` of the initial mass. The floor changes remained confined to the
atmosphere; the floor event count itself is large because it counts every RK
stage. These checks do not establish spatial or long-time convergence.
The cavity-edge scale height spans 10.7 cells, but the individual sink radii
still span only 2.13 cells. The vertical domain, sink region and minidisks are
not established as converged by this choice.

### Faster one-orbit run

`run_3d_one_orbit.slurm` prepares a fresh `384^2 x 97` run to one orbit,
using 64 MPI ranks on one node, 96 GB, and a 24-hour cap. Review before
submission. The physical parameters and horizontal box are unchanged;
`dx/a=0.03125` and `Lz/a=3.03125`, only 0.26% taller than the previous box.
The cavity-edge scale height spans eight cells, but each sink radius spans
only 1.6 cells. Minidisk details remain under-resolved. This is a qualitative
global-evolution test, not a convergence study.

The new grid contains 42.3% as many cells as the pilot. Assuming the same
flow speeds and near-linear MPI scaling, the larger cell width and doubled
core count predict a one-orbit time of about 15.6 hours. Allow roughly
12-20 hours, excluding queueing; this is an extrapolation, not a timing
guarantee. Later increases in flow speed can reduce the timestep. Increasing
`OMP_NUM_THREADS` alone does not parallelize these hydro loops.

Because checkpoint grids must match, this run starts at `t=0`; it does not
resample or overwrite the `512^2 x 129` checkpoint. Density frames and
projections are written every 0.01 orbit and checkpoints every 0.1 orbit.
Allow about 60 GB of output storage. The script snapshots the executable,
renders a final density image, and runs the numerical validator.

### Fast qualitative preview

`run_3d_fast_test.slurm` prepares a `112^2 x 29` one-orbit preview on 32 MPI
ranks, with 16 GB and a one-hour safety cap. The target runtime is about
30 minutes, excluding queueing, not a guaranteed finish time. It retains
the same binary, thermal, viscosity and sink parameters and starts at `t=0`.
The horizontal box remains `12a`; the vertical box is about `3.10714a` to retain a
cell centered on the midplane. Outputs are every 0.01 orbit and checkpoints
every 0.1 orbit. The final density image is generated automatically.

With `dx/a=0.107143`, the cavity-edge scale height spans only 2.33 cells and
the sink radius only 0.47 cells. This run is for a quick look at global cavity
evolution and long-time numerical behavior, not minidisk structure or reliable
accretion rates. Its checkpoints cannot restart the finer grids. The fixed
maximum timestep still requires at least about 3142 steps per orbit; cost
therefore does not decrease purely as the fourth power of grid resolution.
Review the job before submission; previous simulation outputs are preserved.

A serial `128^2 x 33` timing test reached 0.001 orbit in four steps and
110.19 seconds on node0364, using 1.32 GiB peak resident memory. It passed
normalization, symmetry and thermal checks, with no recovery failures and
gross floor-added mass of `3.16e-16` of initial mass. Scaling the cell count
to `112^2 x 29`, allowing at least 3142 steps, and assuming ideal 32-rank
scaling gives about 30 minutes. This is not a measured full-orbit MPI time;
hardware, communication, I/O, and later flow speeds can change the result.

Fast job 17280585 completed the hydro evolution to one orbit in 24m37s,
with 3208 steps, zero recovery failures, a relative mass change of `+0.0370`,
and gross floor-added mass of `4.87e-11` of initial mass. Its batch exit was
nonzero because the post-processing validator looked up reflected coordinates
using exact floating-point equality. Validation now maps coordinates to grid
indices and allows an absolute roundoff tolerance of `1e-12` of the peak for
odd vertical fields near their zero crossings, while retaining the `1e-6`
relative threshold elsewhere. `test_validate_3d.py` covers both corrections
and verifies that genuine asymmetries are still rejected. The original output
and Slurm status are preserved; no hydro state is modified by these fixes.

### Half-box ten-orbit run

`run_3d_smallbox_10orbits.slurm` prepares the revised, runtime-limited request:
`128^2 x 33`, horizontal width `6a`, 64 MPI ranks on one node, 32 GB, and a
12-hour cap. It starts from the KITP initial conditions and targets 10 orbits,
with the same binary, sinks, viscosity, and thermal model. Its estimated
runtime is 5-10 hours, based on the earlier pilot and fast test, not a measured
full-length result. The cap can terminate an unfinished evolution; checkpoints
every 0.25 orbit preserve progress. Review before submission.

The width is exactly half the fast run's; `Lz/a=1.546875` is within 0.5% of
half its vertical extent. Cell width is `dx/a=0.046875`, about 2.29 times finer
than the fast run, with 5.33 cells per cavity-edge scale height and 1.07 cells
per sink radius. This supersedes the initially considered `224^2 x 58` grid
to avoid a multi-day run. Sink/minidisk measurements remain under-resolved.

The outer x/y boundaries are at `+/-3a`, only `0.5a` beyond the initial cavity
radius. The vertical boundaries are at `+/-0.7734a`, and the Gaussian is
renormalized to this shorter box. This changes the gas reservoir and can
increase boundary influence over ten orbits: the result is not a domain-
converged replacement for the original `12a` calculation. Frames and column/
vertical projections are saved every 0.05 orbit; allow about 10 GB of output.
The final density image and numerical validation run automatically.

## Comparison limits

This is a weak-field GRHD comparison, not an exact Newtonian mode. The PN metric
has no black-hole horizons; outward flow near a softened point mass is not
causally forbidden. The viscous stress is a Newtonian approximation,
not a covariant relativistic viscosity model. The thermal treatment projects
an ideal-gas GRHD state, retaining its adiabatic Riemann-solver wave speeds.
Numerical fluxes, source splitting, and floors also differ from Sailfish.

The default grid is a pilot, not a converged torque measurement. The paper
reports roughly `dx/a=0.01` near the bodies and at least 200 orbits for its
relaxed-state comparison. A one-orbit run tests initial cavity clearing only.
The width-`12a` box and zero-gradient outer boundaries also need a domain-size
test before long-time conclusions. The normalized density is arbitrary for
this non-self-gravitating prescribed metric and must not be copied unchanged
into an Einstein-equation evolution.

## Matched planar minidisk comparison (2026-11-19)

The completed GRHD `160^2`, `2.5a`-wide, ten-orbit run can be reused as the
reference for a cheap Newtonian run. `sailfish_minidisks_matched.cfg` matches
its equal-mass circular orbit, initial disk/atmosphere, thermal prescription,
domain, cell centers, softening, and sink kernel in binary units:

| Parameter | GRHD reference / matched Sailfish | Existing `sink_1.0M_Cart` |
| --- | --- | --- |
| Cells | 160 x 160 | 800 x 800, except the inconsistent one-orbit product |
| Full box width | 2.5a | 2a |
| dx/a | 0.015625 | 0.0025 |
| Initial disk radius | 0.3a | 0.3a |
| Mach parameter | 10 | 10 |
| Viscosity | zero | zero |
| Gravity softening | 0.05a | 0.0025a |
| Sink radius | 0.05a | 0.05a |
| Sink rate / Omega_bin | 10 | 3162.27766 |
| Sink exponent | 4 | 6 |
| Outer boundary | no-inflow diode | analytic-model ghost states (`bc=inflow`) |

Sailfish uses `sink_rate` as an inverse code time, despite its configuration
comment, and `sink_size` multiplies each body mass. Positive `rsoft` multiplies
dx; negative `rsoft` multiplies each body mass with the opposite sign. With
`G=M=a=1`, matched settings are `sink_size=0.1`, `sink_rate=10`, `rsoft=-0.1`.
The GRHD metric remains at `M/a=0.001`, so this is a weak-field comparison.

The old Sailfish folder contains a mismatched `prods.0010.h5`: its `dx=0.01`,
`rout=0.2`, `sink_rate=50`, and `bc=outflow` differ from the other 100 products.
Do not interpret all 101 files as a single trajectory. The saved preliminary
figure uses only the consistent 0, 2, 5, and 10-orbit products. Its smaller
Sailfish disks do not isolate relativistic effects because of the table above.

`sailfish_minidisks_diode.patch` adds an opt-in `bc=diode` to an isolated copy
of `/home/mjhatto/sailfish-v0.8/src/sailfish.cpp`, SHA256
`ef7c73cb63d14eac42fd4981a43ab45899e3bfc4fe9a87276863b61913c15fc0`.
It copies boundary primitives and suppresses inward numerical mass flux while
retaining pressure traction, in both the update and diagnostic flux routine.
This option is for this fixed, inviscid Cartesian benchmark; it is not a
general moving-mesh boundary implementation. The home Sailfish source is
unchanged. `SailfishDiodeTest.cpp` checks all four faces, outward flow, and
agreement of the actual update with the integrated boundary mass flux.

The prepared bundle is `output/minidisks_sailfish_comparison_20261119`.
It contains the frozen source and executable, configuration, GRHD initial
metadata and frame manifest, scripts, checksums, and smoke-test outputs.
`build_sailfish_minidisks.sh BUNDLE` builds the isolated source and runs the
boundary tests. To reconstruct the source copy, copy the exact original to
`BUNDLE/source/sailfish.cpp` and apply the patch with `patch -p1` there.
Do not apply this patch to the main Sailfish checkout automatically.

The 0.1-orbit smoke run took 14.57 seconds on one CPU and reached 0.1001646
orbits. Initial primitive agreement with the actual GRHD initial slices:
density relative error `1.2e-14`, pressure relative error `8.9e-8`, and maximum
absolute transport-velocity error `2.2e-12` in `a*Omega` units. The raw initial
checkpoint is used for pressure: Sailfish's product exporter already applies
the binary-potential thermal reset even at t=0. The full ten-orbit runtime is
provisionally tens of minutes, not a new multi-hour GRHD evolution; this is
an early-time extrapolation, not a guarantee.

`run_sailfish_minidisks.slurm BUNDLE` requests one CPU, 8 GB and a six-hour
cap. Submission requires review. The runner refuses changed input checksums
and existing run directories, checks the final physical time independently
of Sailfish's exit code, validates every saved density/pressure/velocity
field, and creates the matched comparison plots. It writes products every
0.1 orbit and checkpoints every orbit. Following user approval, this bundle
was submitted as job `21242368`; its `submission.json` records the request.

`compare_minidisks.py` checks units, Cartesian grid ordering, actual binary
phase, selected-product configuration consistency, and snapshot-time offsets.
It does not interpolate either native grid or silently rescale each image.
All density panels use magma and log10 limits [-3, 0.5]. Diagnostics are
primitive-density integrals over the common coordinate box, the radius
enclosing 90% of that integral measured from the nearest BH, and profiles
around the nearest BH. They are not conserved GR rest-mass or accretion budgets.

Remaining method differences are intentional: Newtonian versus PN-GR gravity,
GR primitive recovery/floor resets, and explicit RK2 Sailfish sinks versus
exponential split GRHD sinks. Both use the same continuous removal kernel.
Sailfish `check_type=none` retains its native recovery behavior; configured
floors are inactive, whereas GRHD applies its existing floors. These are not
bitwise-identical algorithms, and attractive images do not establish converged
accretion rates. `test_compare_minidisks.py` tests orientation, integral
normalization, invalid units, and invalid density rejection.

## Spiral transport investigation (2026-11-20)

For future Newtonian production work, use the rebuilt
`/scratch/mjhatto/sailfish-v0.8/bin/sailfish_gpu`, not the isolated serial
comparison executable. Its SHA256 is
`f0339614880bf19929216d2a99520716a8ada3b12aaefcf5f2e907dcf498f783`;
the home `bin/sailfish_gpu` has identical bytes. The recent log
`/scratch/mjhatto/sailfish-v0.8/slurms/slurm-21287672.out` reports about 1300
Mzps. This is observed timestep throughput for that workload, not a runtime
prediction for small grids, frequent I/O, or different sink parameters.
The latest inspected stock source has no `bc=diode`; the frozen matched
configuration is not a drop-in input for that executable. Reproducing that
boundary on GPU requires a separately tested build using the current optimized
Sailfish/Vapor tree and the isolated boundary patch. Do not silently substitute
`outflow` for `diode`, or overwrite the original executable/reference bundle.

`audit_minidisk_sinks.py` reads small HDF5 metadata/time-series datasets, without
loading full grids, and records actual sink radii, softening, resolution,
configuration groups, and missing runs. Initial, pre-restoration audit:
`output/minidisks_spiral_audit_20261120/validated_inventory/inventory.csv`.
The directory names are not physical sink radii: the implemented radius is
`sink_size*m_i`. With `M=1`, `q=1`, `a=10`, the settings 0.1, 0.5, 1, and 2
correspond to `rs/a = 0.005, 0.025, 0.05, 0.1`.

There is a controlled set of four `prods.0010.h5` snapshots at one orbit in
`sink_0.1M_Cart`, `sink_0.5M_Cart`, `sink_1.0M_Cart`, `sink_2.0M_Cart`.
All saved scalar/array configuration datasets match except `sink_size` and
`outdir`: 2000^2, dx/a=0.001, rout/a=0.2, Mach=10, no viscosity, sink_shape=6,
sink_rate/Omega=1581.14, epsilon/a=0.001, and the stock `outflow` boundary.
At that initial audit, the 1.0 snapshot was a foreign snapshot in the otherwise
different ten-orbit directory; it is valid in this matched snapshot sequence,
not in the earlier time history.

`minidisk_spiral_profiles.py` computes each disk in its translating BH frame,
with density-weighted annular mean velocities subtracted. Definitions:

```
W_rphi = <Sigma vr vphi> - <Sigma vr><Sigma vphi>/<Sigma>
alpha_R = W_rphi / <p>
Mdot_in = -2*pi*r*<Sigma vr>
A2 = |<Sigma exp(-2i phi)>| / <Sigma>
```

Plots average the two disks and show stresses/fluxes only outside
`max(4 dx, 1.5 rs)`. CSVs retain individual disk profiles. These are cell-centred
annular estimates, not exact numerical face fluxes; `alpha_R` is an instantaneous
stress proxy, not automatically irreversible shock dissipation or a calibrated
viscosity. Density-weighted means remove mean-flow advection, not all eccentric
or other non-spiral motions. For the Keplerian convention `nu=alpha_nu*c_iso^2/Omega`,
a local viscous stress would give `alpha_nu=(2/3)*alpha_R`; keep conventions explicit.
Do not infer a pitch angle or a shock jump from A2 alone.

The resulting `profiles/spiral_profiles_1orbit.png` shows an inner density
excess in the smallest-sink disk and similar stress profiles at common radii
outside the sinks. This is consistent with, but does not establish, the proposed
inner transport bottleneck. Some radii have outward instantaneous mass flux;
a steady-state accretion formula is not justified by this snapshot.

Pre-restoration inventory (superseded for the four restored settings below):

- Full histories for the matched 0.1, 0.5, 1.0, and 2.0 settings above; only
  one-orbit snapshots remain for 0.1, 0.5, and 2.0. Restore the matching 1.0
  run into a new directory, not over the existing different run.
- `sink_0.01M_Cart`, `sink_0.05M_Cart`, `sink_1.5M_Cart`, `sink_2.5M_Cart`,
  `sink_3.0M_Cart`, and `no_sink` are empty locally. Confirm their actual
  parameters after restoration, rather than assigning settings from names.
- The 0.3 HR history reaches eight orbits; its reduced NPZ only reaches 3.3.
  Its initial product omits recovery/floor metadata present in later files.
  This is a schema difference, not evidence that floor values actually changed.
- A latest checkpoint with the full time series plus selected late products
  containing density, pressure, velocities, coordinates, and binary positions
  is enough for an initial analysis; all raw outputs need not be transferred.

The local `scripts/mass_loss.py` fits total grid mass to an exponential and
then fits the decay coefficient against caller-supplied sink labels. It is
not itself a stress-alpha measurement. It uses different time windows for
some larger labels and labels time as M although these products use periods.
Its integrated Mdot calculation also needs the physical reporting-time factor
and each checkpoint's own time axis. These issues motivate an independent fit,
not a conclusion that the user's previously obtained relation is wrong.
In the inspected stock source, Cartesian `Mdot_outer_boundary` is hard-coded
zero: it cannot close the mass budget or establish negligible outflow.

Next measurements should separate sink removal, flux between BH-centred rings,
outer-boundary loss, tidal torque, advective angular momentum, Reynolds stress,
and time-dependent angular-momentum storage. Measure shock strength and pitch
angle in the same annuli, and use actual thermal-reset/energy-budget diagnostics
for dissipation: a locally isothermal model discards shock heating. Check
resolution and sink-rate saturation at fixed physical softening. A kernel sink
is not a hard inner edge; measure the depleted edge rather than equating it to rs.
Fit exponential and power-law radius dependences over common late-time windows,
with time-correlated uncertainty estimates, without assuming either law first.

The current GRHD match at M/a=0.001 and epsilon=0.05a is a weak-field control.
Varying M/a at fixed dimensionless hydro/sink parameters can probe weak-field
corrections, within the validity of the prescribed softened PN metric. It does
not establish horizon/ISCO/plunging-region physics. Strong-field wave studies
require a near-BH-valid metric and adequate radial resolution, not merely
decreasing separation in `CircularBinaryPN`.

Relevant primary references: [Ryan & MacFadyen (2017)](https://arxiv.org/abs/1611.00341)
for relativistic minidisk shocks and stresses, and
[Arzamasskiy & Rafikov (2018)](https://arxiv.org/abs/1710.01304) for wave angular
momentum deposition, resolution requirements, and time-dependent budgets.
These support the diagnostic strategy, not the proposed exponential sink-radius
law. No new simulation was submitted during this audit.

### Restored sink sweep diagnostics (2026-11-20)

`compare_minidisk_sinks.py` produces the updated comparisons in
`output/minidisks_spiral_audit_20261120/restored_comparison_validated/`:

- `density_comparison.png`: four sink sizes at 1, 3, and 7 orbits;
  magma, log10(Sigma/Sigma0) from -3 to 0.5 throughout.
- `minidisk_zoom.png`: one-BH views at one orbit, resolving the spiral arms.
- `mass_and_accretion.png`: grid mass, fractional sink rate, integrated sink
  removal estimate, and mass-budget residual, with histories extending to
  9, 7.5, 7.3, and 10 orbits for settings 0.1, 0.5, 1.0, and 2.0 respectively.
- `sink_size_dependence.png`: common-window depletion and sink rates for
  orbits 1-2 and 2-5, without assuming an exponential sink-radius law.
- `spiral_profiles_averaged_early.png` and `spiral_profiles_averaged.png`:
  density, Reynolds stress/pressure, inward advective flux, and m=2 density
  amplitude over orbits 1-2 and 2-5. Six early snapshots and seven later ones
  are averaged over both BHs with trapezoidal time weights. Shading is the
  snapshot 16-84 percentile range, not statistical confidence intervals.
- `rates.csv`, `history_sink_*.npz`, `mean_profiles_sink_*.csv`, and
  `provenance.json`: reduced data, exact source paths, size/mtime stamps,
  matched configurations, rejected files, and mass consistency checks.

Configuration matching alone was insufficient during the restore. The newest
0.1 and 1.0 checkpoints shared the canonical physical configuration but their
time-series trajectories differed from the restored products. Their raw domain
metadata was [1,10], versus [-10,10] for the matching products; this alone is
not a physical domain difference, because the Cartesian constructor uses only
the upper bound as the half-width. Integrating snapshot densities demonstrated
the actual discrepancy. Checkpoints 0090 and 0073 respectively agree with the
products' sample times and masses and are used instead. The 1.0 products
0074-0100 still have explicitly different setup parameters and are excluded.
The preliminary `restored_comparison_v2` plots are superseded: do not use their
history associations. Original simulation files were not changed.

Over orbits 1-2, mean fractional sink rates are approximately 0.0250, 0.0727,
0.0842, and 0.2667 per orbit; corresponding grid-mass depletion log-slopes
are 0.0233, 0.0711, 0.0826, and 0.2623. Larger sinks therefore give faster
early fractional accretion in this sample. Later evolution is intermittent,
and integrated instantaneous sink diagnostics can exceed net grid-mass loss
substantially. This is not a closed mass budget: source sampling, boundary
exchange, and numerical mass changes remain to be separated. Neither these
depletion fits nor the Reynolds stress ratio alone establishes spiral alpha
or an exponential sink-radius law.

Files modified within the preceding minute are deferred. Source sizes and
mtimes are checked before and after data reads. Candidate histories must
match integrated early, intermediate, and latest product masses; density
panels are checked too. These checks detect the observed mixed restore, but
do not identify historical executables or guarantee files will remain
unchanged after subsequent syncing. Nine focused diagnostic tests pass.

### Time-radius and angular-momentum budgets (2026-12-01)

`minidisk_time_radius.py` reads the validated restoration manifest, not the
newest files by filename. The analysis in `output/minidisks_time_radius_20261201/`
uses 284 snapshots: four sinks, 0-7 binary orbits, 0.1-orbit spacing. Each
snapshot's total mass and actual sample time are checked against its consistent
checkpoint history. Original simulation data are not modified.

The primitive fields are bilinearly interpolated onto 120 circles with 1024
angular samples. Each BH is treated separately in a translating, nonrotating
frame; the fictitious acceleration is minus the prescribed BH acceleration.
The phase display alone is referenced to the companion direction. Products:

- `density_flux.png`: radius-time maps of density and inward mass flux.
- `spiral_structure.png`: Favre stress/pressure, mean per-disk m=2 amplitude,
  and BH1 arm orientation modulo pi. Phase is masked below amplitude 0.01.
- `accretion_budget.png`, `budget_terms.png`: measured/inferred accretion and
  separate transport-gradient, storage, tidal-torque, and sink contributions.
- `budget_profiles.png`, `budget_radial_bins.png`: early and later interval
  comparisons, including an integral budget over 0.02a-wide radial bins.
- `global_angular_momentum.png`: independent barycentric budget using saved
  Ldisk, Jdot_grav, and Jdot_accrete; boundary AM flux remains unavailable.
- `radial_sink_*.npz`: both BHs' reduced moments, complex m=2 coefficients,
  sources, and fluxes. `budget_sink_*.npz` retains inferred rates, masks, and
  mass/angular-momentum residuals. JSON files record provenance and checks.

For azimuthal averages and rates per binary orbit, define mass and angular
momentum per unit radius, mu=2*pi*r*<Sigma> and J=2*pi*r*<Sigma*l>, and outward
fluxes Fm,FJ. The fixed reference l0(r) is the softened host circular-orbit
specific angular momentum. Subtracting l0 times continuity gives

```
Mdot_in*l0' = dt(J-l0*mu) + dr(FJ-l0*Fm) - torque - (Sj-l0*Sm)
```

This includes gravitational/frame torque and the original proportional
mass/momentum sink. Excess flux relative to l0 is not the same as the plotted
Favre Reynolds stress. Pressure has zero integrated azimuthal torque on a
complete circle. Interval averages use endpoint storage, rather than averaging
noisy finite-difference derivatives. Radial-bin budgets use flux differences
and integrated sources, and compare l0'-weighted mean accretion.

The synthetic checks pass, but the physical budget does NOT close sufficiently
to calibrate spiral alpha. Even the 1-2-orbit radial-bin relative RMS residual
is about 0.65-1.06; it is worse at 3-4 orbits. Including storage improves the
early window means modestly, not enough to explain the discrepancy. Changing
radial sampling and time cadence has appreciable effects. Doubling angular
quadrature to 2048 points at orbits 1 and 3 changes measured flux by less than
0.3% in all four runs. Reconstructed barycentric gravitational torque agrees
with the stored field to about 4e-16 relative RMS on strided one-orbit samples.
Neither check establishes continuum-to-numerical-flux agreement.

The saved 0.1-orbit cadence is longer than local orbital periods in much of
the inner disk. Numerical Riemann fluxes, accumulated sink/source increments,
and outer boundary fluxes are not supplied by these products. Thus residuals
cannot currently be assigned uniquely to physical variability, undersampling,
primitive reconstruction, boundary exchange, or numerical evolution. The maps
do show early coherent winding giving way to less steady patterns around
2-3 orbits, but do not establish the cause. A reliable alpha inference needs
timestep-accumulated flux/source diagnostics and a resolution/cadence check.

Run the script with `--manifest`, `--output`, and optional `--replot` to reuse
its reduced arrays. `quadrature_check(manifest, output)` repeats the angular
sampling test. Fifteen focused tests pass across `test_minidisk_time_radius.py`
and `test_minidisk_spiral_profiles.py`. The continuum decomposition generalizes
the time-dependent treatment in
[Arzamasskiy & Rafikov (2018)](https://arxiv.org/html/1710.01304v2) by retaining
the companion/frame torque and sink sources.

### Timestep-accumulated Sailfish variant (2026-12-01)

`SailfishBudget/sailfish.cpp` is an isolated copy of the user's current stock
source, SHA256 `ef7c73cb63d14eac42fd4981a43ab45899e3bfc4fe9a87276863b61913c15fc0`.
The original Sailfish repositories and executables are not modified. This is
instrumentation, not a change to hydro, sinks, or boundaries. In particular, it
does NOT apply the separate diode boundary patch used by the older matched
GRHD reference. `Visit70.hpp` locally extends the installed configuration
reflection limit by one field; no shared dependency is edited.
The unused `State` argument to `post_process` is removed locally so ordinary
GPU output kernels do not capture the new host-only checkpoint accumulators.

Set `budget_radii=0.05 0.10 0.15 0.20 0.25 0.30` to enable diagnostics, with
radii in units of separation. The default empty list leaves the diagnostic
kernels disabled. The first version supports stationary Cartesian grids,
fixed circular equal-mass binaries, inviscid local-isothermal hydro, and
`check_type=none`. Unsupported combinations and changing aperture radii on a
native restart are rejected. At most 32 radii are allowed, increasing and
strictly inside the box throughout the orbit.

Every actual Euler/RK stage uses the existing cached numerical face fluxes
from `next_impl`, including boundary faces and pressure traction. Source terms
use the same stage primitive state and BH sink/gravity functions as evolution.
RK weights are 1; (1/2,1/2); and (1/6,1/6,2/3). The diagnostic frame/aperture is
held fixed during one full RK step, then corrected exactly for the new aperture
membership and moving frame using the final conserved state. This avoids
mistaking a BH crossing cells for accretion. The diagnostic apertures are
cell-centre-selected, stair-stepped regions, not interpolated smooth circles.

The small histogram is sharded to reduce GPU atomic contention. There is one
additional device pass per stage and one measurement pass per completed step;
only the reduced histogram is read on the host. No full primitive grid is
copied to the CPU for this diagnostic. GPU performance overhead must still be
measured on an approved GPU allocation; the previous executable's throughput
is not a benchmark for this instrumented variant.

Checkpoint `state/budget` stores both disks' radial-shell accumulators, the
global barycentric budget, the baseline, and current aperture contents. Saved
timeseries prefix sums give cumulative apertures, with names such as
`budget_b1_r0_mass`, `budget_b1_r0_flux_mass`, and `budget_global_J_residual`.
All contributions are time-INTEGRATED changes in physical code units, positive
for addition to the region, not instantaneous rates. Dividing differences
between outputs by elapsed physical time gives interval-average rates.

```
M - M_initial = flux_mass + sink_mass + motion_mass + mass_residual
J - J_initial = flux_J + grid_J + gravity_J + sink_J
              + motion_J + frame_J + J_residual
```

`grid_J` is computed from the difference between cell-centred and face-centred
lever arms applied to the actual fluxes. It exposes the Cartesian angular-
momentum transport term; it is NOT chosen to cancel a measured residual.
`motion_*` accounts for changing aperture membership; `frame_J` accounts for
changing the origin/velocity used to measure intrinsic BH-centred J. Both are
zero for the global box. These terms close a discrete numerical budget; they
do not by themselves identify shock dissipation or prove physical convergence.

Build in a separate directory:

```bash
bash Examples/GRHDLevelDataBinaryPNKITPDisk/SailfishBudget/build.sh output/sailfish_budget_build_20261201 cpu
bash Examples/GRHDLevelDataBinaryPNKITPDisk/SailfishBudget/build.sh output/sailfish_budget_build_20261201 gpu
```

CPU mode builds and runs kernel-level and executable-level tests. GPU mode
builds H100-targeted executables without launching them; runtime verification
requires an approved GPU allocation. Native variant checkpoints preserve
cumulative budgets on restart. To start diagnostics from an older checkpoint:

```bash
sailfish_budget_cpu --prepare-budget-restart legacy.h5 new_budget.h5 'budget_radii=0.05 0.10 0.15 0.20 0.25 0.30'
```

The conversion refuses to overwrite a destination or reset an existing budget
checkpoint. It copies the conserved state unchanged, establishes a new budget
baseline at the restart time, resets output task/history counters, and selects
a new output folder beside the converted file. Do not change time-reporting
units partway through a native timeseries history. No production simulation is
submitted by the build or conversion commands.

`python SailfishBudget/plot_budget.py checkpoint.h5 --radius 0.20 --body 1 --output plot.png`
makes one two-panel comparison of measured versus accounted mass and angular
momentum changes, with normalized residuals printed on the figure. It defaults
to radius 0.22a used by the tests; choose a radius actually recorded in the run.

CPU validation on 2026-12-01 passed RK1/2/3 with both stock boundary choices,
including moving apertures, global/aperture closure, and native checkpoint
round trips. The largest residual scaled by `1 + |M_initial| + |J_initial|`
was `7.79038e-16`. Diagnostics-on/off hydro states matched bit-for-bit.
Executable-level tests also passed uninterrupted versus restarted evolution,
legacy checkpoint conversion, overwrite protection, and unchanged standard
time series. These are small code-validation tests, not long scientific runs.
The two-panel example is
`output/sailfish_budget_build_20261201/conservation_smoke.png`;
the CPU test log is `output/sailfish_budget_build_20261201/cpu_validation.log`.

The H100-targeted application also compiled successfully with CUDA 12.3;
`cuobjdump --list-elf` confirms native `sm_90` code. Build output is in
`output/sailfish_budget_build_20261201/gpu_build.log`, with source/executable
checksums beside it. GPU runtime correctness and diagnostic overhead have
NOT been measured: this allocation has no requested GPU, and no new Slurm
job or production rerun was submitted. A short GPU validation/throughput
test is needed before the scientific rerun.
