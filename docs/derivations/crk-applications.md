# Compression and shock loading with reflected CRKSPH walls

[Axial compression](../../results/crk-applications-20261226/compression/compression.png) ·
[Shock impact](../../results/crk-applications-20261226/shock-report/sod-cylinder-impact.png) ·
[Disc approaching a wall](../../results/crk-applications-20261226/squeeze/output.mp4) ·
[Paired measurements](../../results/crk-applications-20261226/comparison.md)

These exercises use the same ideal-gas CRKSPH scheme, B7 kernel, Owen
support update, symmetric kernel mean and explicit midpoint integration.
Only the boundary representation changes within each pair. Sampled walls
are controls with their own errors. The experiments add no wall-specific
gas law. [Maple 127](../../maple/127_crk_applications.mpl) checks the
Euler balances and evaluates the incident shock independently.

## Additional SPH consumers

[Compression by scheme](../../results/compressible-walls-20261226/compression-fine/compression.png) ·
[Disc and outer wall crossings](../../results/compressible-walls-20261226/shock-comparison/reflected-sod-cylinder.png) ·
[Moving disc](../../results/compressible-walls-20261226/squeeze-pesph-compsph/squeeze.png) ·
[Measurements and timings](../../results/compressible-walls-20261226/comparison.md)

The same cases support CompSPH, Monaghan, pressure-energy PESPH and
standard Godunov SPH on the paired experimental branch. The common input
is the gas lattice and the prescribed motion. The support, startup
thermodynamics, gas rates and timestep can differ. In particular, PESPH
matches the initial pressure using its number-density volume. Its measured
initial energy is the baseline for work, and its archived pressure is the
quantity to compare with the Euler solution. Reconstructing pressure from
mass density and thermal energy would test a different volume definition.
The solver's `docs/crk-analytic-wall-model.md` and `docs/pesph.md` derive
the stage sums and work identities.

For these comparisons use the [reproduction flags](#reproduction) with
`--scheme CompSPH`, `Monaghan`, `PESPH` or `GSPH` and reflected walls.
Use the solver's `scripts/probe_crkWallControl.py` for all three cases.
For `sodCylinder` use the registered resolution and `--exportInterval 0.003`.
Its `accepted.csv` contains a row at startup and at each accepted step.
Compare like resolutions, precisions and physical inputs.

```sh
python scripts/report_crk_compression.py --schemes RUN1 RUN2 RUN3 RUN4 --output RESULTS
python scripts/report_reflected_sod_cylinder.py RUN1 RUN2 RUN3 RUN4 --output RESULTS
python scripts/report_crk_squeeze.py RUN1 RUN2 --output RESULTS
```

### Why meshless finite mass and volume need another interface

For a gas query with support \(h_i\), an image at offset \(d\) with
area Jacobian \(J\) contributes \(JW(d,h_i)\) to the number sum
\(\omega_i\) and \(JW(d,h_i)dd^T\) to the raw moment matrix.
The positive-weight count must include the same images. Both methods
use \(1/\omega_i\) for volume. Core currently computes the gas-only
sums and immediately forms the inverse and conditioning flags inside
`MeshlessWarp.build`. The solver has no point to add image moments
before this step. A pressure force applied afterwards leaves an
incorrect volume even in uniform gas.

Run `python scripts/report_meshless_closed_box_geometry.py --precision float64`
on the paired import path for the [initial-state check](../../results/meshless-closed-box-geometry/README.md).
It passes the registered gas column to Core once and compares volumes
with the known cell spacing. This is a geometry check only.

The minimal next step would separate summation and finalization in Core,
preserving its own inverse and rank policy. For an impermeable moving face
the conserved wall source is \((0,F, U_b\cdot F)\) for mass, momentum and
total energy. Ordinary MFV gas faces can still transport mass. Both
schemes need stage-time geometry, a wall-relative signal limit and the same
completed moments at acceptance. Higher-order reconstruction also needs
boundary data. Neither meshless method is admitted by this implementation.

## A piston in a constant-area cylinder

The 1D case resolves distance along a cylinder of unit cross section.
The piston starts at \(b-L_0\) and advances at constant speed \(U\)
toward the fixed end at \(b\). Take a parcel at \(x_0\) to
\(x=b+(x_0-b)a\), where \(a=1-Ut/L_0>0\). Its velocity is constant,
the Jacobian is \(a\), and both wall velocities match the gas from the
start. Mass conservation and adiabatic compression give

\[
 v=U\frac{b-x}{aL_0},\qquad \rho=\frac{\rho_0}{a},\qquad
 p=\frac{p_0}{a^\gamma},\qquad e=\frac{p}{(\gamma-1)\rho}.
\]

Uniform pressure makes the parcel acceleration zero, as required by
momentum balance. The total gas momentum per unit area is
\(\rho_0 L_0 U/2\) and the kinetic energy is \(\rho_0 L_0 U^2/6\).
The individual wall forces are nonzero and cancel. Only the piston
supplies work per unit area,

\[
 W(t)=\int_0^t p(s)U\,ds=
 \frac{p_0L_0}{\gamma-1}\left(a^{1-\gamma}-1\right).
\]

At the nominal end of the default stroke, \(U=3/8, L_0=3/2,t=2\),
\(\rho_0=p_0=1, \gamma=7/5\), the compression ratio is 2 and the pressure
is 2.63901582. Use each accepted time because the adaptive step can pass
the requested end. Compare the energy change from the initial particle
kinetic energy and nominal thermal energy both to this work and to
\(-\sum_n U F_{\mathrm{piston},n+1/2}\Delta t_n\) using the recorded
reaction on the piston. These comparisons measure continuum error and
discrete work closure separately. Evaluate gas pressure from the saved
density and internal energy. The last RHS pressure can be out of date.

The ideal first-centre gap is \(a\Delta x_0/2\). Report the actual
signed clearance to the moving face in units of \(a\Delta x_0\). Predict
midpoint clearances from the preceding accepted positions and velocities,
using the recorded time increment. These predictions inherit rounding of
the clock. A negative signed gap means a centre inside the solid. A small
positive gap after compression can be the expected motion.

## Shock diffraction around a stationary cylinder

The channel is \([0,2]\times[-0.5,0.5]\), with a disc of radius 0.15
at \((1.25,0)\). A diaphragm at 0.6 separates two stationary states
\((\rho,p)=(1,1)\) and \((1/8,1/10)\). For the incident planar wave,
match the velocity in the left simple wave to the right shock jump,

\[
 \frac{2c_L}{\gamma-1}
 \left[1-(p_*/p_L)^{(\gamma-1)/(2\gamma)}\right]
 = (p_*-p_R)\sqrt{\frac{2}{\rho_R[(\gamma+1)p_*+(\gamma-1)p_R]}}
 = u_* .
\]

The shock momentum jump gives \(D=(p_*-p_R)/(\rho_R u_*)\).
For \(\gamma=1.4\), \(p_*=0.30313018\), \(D=1.75215573\) and
the expected nose arrival is \(0.5/D=0.285363\). Check the first
half-pressure threshold at two upstream stations. A finite probe has a
spatial uncertainty as well as the bracket between saved times. Once
the shock meets the cylinder the planar reference ceases to apply.
Compare nose pressure, gas energy and signed clearance at the side walls
and cylinder separately. The two pressure probe radii are four initial
spacings and 0.04 in the default physical domain. The latter stays fixed
during refinement. Both wall sets are stationary and should do zero work.

## Squeeze flow with lateral escape

The registered bowShock geometry admits a rigid disc moving toward an
end wall. In this subsonic application the disc moves at \(U=0.6\)
through gas initially at rest, with \(p_0=1,\rho_0=1.4,\gamma=1.4\).
The nominal end clearance is \(1.2-(0.32+0.6t)-0.16\).
The cylinder radius stays fixed. The total gas volume stays fixed too.
Gas can pass above and below the cylinder. Neither a sealed piston law
nor the case's supersonic pitot and stand-off diagnostics apply.

For an ahead-of-nose strip of half-width \(R\), measure the mass-weighted
mean of \(v_y\,\mathrm{sign}(y-y_c)\). Also follow the gas initially
in that strip and report the fraction outside its transverse extent at
the end. Probe median pressure in gas within \(2.5\Delta x_0\) of the
front and rear extremities, repeating the rear measurement at twice the
radius. Check gas energy against the signed disc work per unit depth.
The fixed box transfers impulse without doing work. Separate the
accepted-step disc history from box clearances at saved frames. These
2D data do not directly observe trial-stage crossings.

## Reproduction

Use the paired warpSPH branch. The new example entry points are
`examples/compressibleWalls/08-cylinderCompression.py` and
`examples/compressibleWalls/sodCylinder.py`. Both default to sampled
walls. Pass `--wallRepresentation reflected` for reflection.
For the pressure and load reports use the following cases and flags,
once per representation, with a fresh export root. Use the existing
viewer registration and logging procedures in warpSPH. The standard
flags here are shared by all the runs.

```text
--device cuda:0 --precision float32 --scheme CRKSPH --supportMode KernelMeanSymmetric
--execution eager --plot --video --plotBackend vispy --no-asyncPlot --no-show
--progress --velocityAlarmPlotInterval 1 --stallProgress 0.001 --stallDtSteps 200
--store --storeMode trajectory --exportRoot RUN --saveResolvedConfig RUN/resolved.json
```

| Entry in warpSPH | Case arguments |
|---|---|
| scripts/probe_crkWallControl.py | cylinderCompression --exportInterval 1e-8 --plotInterval 10 |
| scripts/probe_crkWallControl.py | cylinderCompression --nx 64 --wallLayers 8 --exportInterval 1e-8 --plotInterval 5 |
| warpsph-run | sodCylinder --exportInterval 0.002 --plotInterval 6 |
| warpsph-run | sodCylinder --nx 400 --exportInterval 0.001 --plotInterval 12 |
| scripts/probe_crkWallControl.py | bowShock --nx 120 --L 1.2 --height 0.6 --startX 0.32 --radius 0.16 --mach 0.6 --tLimit 1.08 --exportInterval 0.005 --plotInterval 8 |

Keep each streamed progress log as `RUN/run.log`. The archived launcher
also saved the case diagnostics for every accepted step. Use
`--exportInterval 1e-8` for per-step trajectory checks if those logs
are unavailable. For each pair from this checkout use the relevant command.

```sh
bash maple/verify_scripts.sh 127_crk_applications
python scripts/report_crk_compression.py SAMPLED REFLECTED --output results/compression
python scripts/report_crk_sod_cylinder.py SAMPLED REFLECTED --output results/impact
python scripts/report_crk_squeeze.py SAMPLED REFLECTED --output results/squeeze
python scripts/render_crk_contact.py squeeze results/squeeze-video REFLECTED
```

### Diagnosing a failed control

A shock trajectory that stops early or develops a nonpositive internal
energy cannot qualify a comparison. The shock report writes its failure
status and prefix measurements, omits the paired plots and exits with
an error. For the fine sampled velocity failure, run

```sh
python scripts/report_crk_sod_failure.py SAMPLED REFLECTED --output results/failure
```

The two witnesses are selected from the sampled gas by minimum support
at the last saved frame and first observed nonpositive specific internal
energy. Match their counterparts by initial position, density, mass,
support and velocity. Row IDs differ because the sampled archive includes
wall particles. The step controller uses the global minimum support divided
by the global maximum sound speed, times the case CFL factor divided by
the kernel length factor. A single collapsing support can reduce the
step for all the gas. A failed update is absent from the trajectory, so
these histories cannot identify the first non-finite operation.

[Tracked particles](../../results/crk-applications-20261226/failure/sod-cylinder-failure.png) ·
[Failed and completed records](../../results/crk-applications-20261226/shock-fine/sod-cylinder.json)
