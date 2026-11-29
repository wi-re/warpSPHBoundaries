# Incompressible boundary integration

Fixed directed polygons supply density, gradients, contacts, hydrostatic moments
and viscosity to the Warp IISPH and DFSPH solvers. The fixed tank comparisons
below use C2 with `n_h=4`. Moving compact C2 triangles, polygons and discs use
the same body state in IISPH,
DFSPH, DFSPH-Predictor and DFSPH-Shift. Their pressure projections couple the
fluid density rate to body translation and rotation, and apply the resulting
pressure and viscous impulses.
[Moving-body contract and verification](../parked/plan-fluxbridge-2d-closeout.md#moving-wall-model-in-warpsph)

The [ACSPH integration](fluxbridge-acsph.md) currently qualifies its pressure-rate
operator only; it does not yet enable a full artificial-compressibility simulation.

## Implemented viscosity operations

| Operation | Canonical integrals | Consumer |
|---|---|---|
| Projected Monaghan/Gingold | `profile='viscosity_alpha'`, twelve moments through degree four | Physical/artificial reflection and quadratic geometric no-slip balance |
| Regularized Morris | `profile='viscosity_morris'`, six moments through degree two; `eta²=0.0025*h²` | Free/no-slip reflection, quadratic geometric and guarded discrete-complement balances |

Raw moments support all four kernels in FP32/FP64 on CPU/CUDA. Physical solver
assembly here qualifies C2 only. A generic Hessian/Laplacian does not stand in
for either law. The diffusion law selects the radial weight; `'mirror'` and
`'alphaMirror'` use local reflected continuation, while `'noslipMoment'`
requires physical viscosity and a no-slip wall.

Projection batches request seven pressure/density integrals, plus one/three
reflection components or six/twelve quadratic moments. Unused cone, Hessian,
W^5 and sector outputs are omitted. Requested pair/query outputs remain live;
analytic workspace is zero bytes, including mixed bundles. Shared finite edge
primitives contract immediately, with no retained group-moment/translation pack.
Pressure, density, viscosity and contacts have Torch ownership and exact-type
Warp views. Changed inputs refresh current values; warmed wall actions allocate
nothing and perform no readback, cast, host numerical work or synchronization.

Density and viscosity pass raw P0 controls separately. Warp forms their physical
products in the selected type. The fluid viscosity wrapper also passes raw
reference density separately. Its used viscosity/pressure/density row sums no
longer widen FP32 to FP64. The full solver still has convergence/coverage
readbacks and ordinary solver temporaries; whole-solver F6/allocation-free
pressure iteration is not claimed.

## No-slip model and numerical guards

The [Morris derivation](derivations/fluxbridge-morris-viscosity.md) specifies the
finite endpoint formulas, units and shared 2x2 balance. Both laws retain the
existing continuation-distance floor `max(distance,dx/4)`. It changes neither
particle positions nor the polygon integration domain. Morris's automatic
realized-viscosity calibration uses the existing discrete square lattice,
now in selected-type Warp; explicit positive calibration remains available.

With `complementMoments=True`, Morris recomputes three moments and coverage
from the solver's existing fluid CSR. These are actual SPH fluid sums, not
numerical integration of the solid. The wall integrals remain analytic. Existing
coverage blending toward geometric moments is retained. A discrete correction
also requires positive missing-wall damping and a positive balance; otherwise
the explicit geometric model is retained. The recorded dam-break neighborhood
at step 243 had coverage 0.99826 but negative balance, giving acceleration
20,257. The validity rule reduces it to 3.42, without fitting, changed precision,
new storage or altered error budgets. That measured state is regression input.

The shared projection initializer applies its selected-kernel discrete lattice
normalization on the device.
The published 33:1 thin alpha case now meets relative `1e-5 / 1e-10` budgets,
including mixed consumers; the formerly 21.4% FP32 mixed-moment error is about
`6.54e-6` relative. This does not assert a universal relative bound for all tiny
moments. Current finite raw scaled errors are in the operator baseline.

## Straight-wall lattice calibration

Projected dam-break and periodic-channel startup use the same straight-wall
correction. It matches the analytic kernel integral at the first fluid row
to the finite sum of the missing square-lattice sites. The authored bounds
still set particle sampling and the simulation domain. The effective bounds
set the analytic wall domain and are recorded separately. Periodic cuts keep
their authored coordinates. The setup assumes a rectangular wall and a
regular lattice with uniform support. It retains the prior rule of applying
the correction only where the first sampled row is within 1.5 particle
spacings of the corresponding authored plane. This selects which planes to
calibrate. The cap value follows from the exact geometry below. There is no
channel particle pre-relaxation.

The cap is an ordinary P0 kernel request on a closed rectangle. The support
disk reaches only one straight edge over the entire bisection bracket, so the
polygon integral equals the half-plane integral. The query, Core grid and
FluxBridge batch buffers are reused for the fixed 24 FP32 or 53 FP64 bisection
steps. The setup uses typed device arithmetic and leaves the root on device.
The result is a physical first-row clearance. A scalar signed distance to a
curved surface would give only its local planar model.

For C2 at h/dx=4, the calibrated clearance is 0.129960 h (0.519840 dx).
It differs from the authored channel clearance of 0.5 dx by 0.019840 dx.
At Nx16 and dt=0.0001, the first channel row starts at rest density within
FP32 rounding. The peak remains 1.004870 at the second row. IISPH reaches
12.53 m/s transverse speed on the first step and DFSPH and DFSPH-Predictor
reach 12.84 m/s. All three fail the unchanged startup gates. DFSPH-Shift
applies the correction to position and shows negligible transverse speed.
At Nx24 and dt=0.001, the calibrated dam-break starts with 0.883% peak
compression. The first-step peak transverse speed is 0.82–0.83 m/s in
IISPH and 1.29 m/s in DFSPH and DFSPH-Predictor.
[Public calibration results and exact source](../../warpSPHDevelopment/curvatureBoundaries/results/public-wall-calibration-20261127/README.md)

## Startup at authored walls

The uncalibrated, regular-lattice control keeps the analytic walls at the
authored bounds. At Nx16 and dt=0.0001, the channel's first four density
ratios from each plate inward are 1.006550, 1.007694, 1.002414 and 1.000022.
The first-step peak transverse speed is 47.05–47.72 m/s in the velocity
projection schemes. DFSPH-Shift shows negligible transverse speed.
[Uncalibrated channel results](../../warpSPHDevelopment/curvatureBoundaries/results/regular-channel-startup-20261127/README.md)
The uncalibrated dam-break starts with 1.405% peak compression and
3.626–3.637 m/s first-step peak speed in the three velocity projections.
[Uncalibrated dam-break results](../../warpSPHDevelopment/curvatureBoundaries/results/authored-wall-startup-20261127/README.md)

## Historical IISPH results

The longer projected dam-break comparisons below used the former relocated
wall startup. The current public calibration has only been replayed through
the initial five steps.

All listed no-slip models complete 1,000 steps of 0.001 s on CPU/CUDA in both
types, with 512 particles, C2, viscosity 0.01 and no external shifting. Pressure
uses the existing prepared-fluid-matrix free-surface preset: contact-Shepard,
hydrostatic extrapolation and relaxation 0.25. Small-case timings are latency,
not GPU throughput. The models have different continuations/corrections, so
their different trajectories are not same-law operator error.

| CUDA IISPH at 1 s | Type | Maximum speed | Kinetic energy | Maximum density | Particles past 0.5 dx | Peak crossing / dx | Median step ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Projected geometric | float32 | 4.31045 | 1.68251 | 1.004798 | 0 | 0.047961 | 8.165 |
| Projected geometric | float64 | 4.25900 | 1.65134 | 1.003196 | 0 | 0.121292 | 9.315 |
| Morris geometric | float32 | 5.43108 | 1.74853 | 1.000782 | 1 | 0.661041 | 8.062 |
| Morris geometric | float64 | 4.09470 | 1.66573 | 1.004271 | 1 | 0.612954 | 9.233 |
| Morris guarded complement | float32 | 6.14742 | 1.76438 | 1.001606 | 2 | 0.695530 | 8.202 |
| Morris guarded complement | float64 | 3.97716 | 1.66465 | 1.001346 | 1 | 0.669154 | 9.515 |

**Strict containment remains unaccepted.** The case's particle counter uses a
half-spacing threshold; zero counted particles does not mean zero crossing.
No particle-position clamp or relaxed gate was introduced. Free-slip Morris
reflection also completes, with four/five counted particles and roughly 1.18
spacings peak crossing. The previous frozen mirror comparison likewise failed
containment; its final speed/energy differences were 0.105% / 1.40%. Those earlier
results remain in the preceding archive, not silently relabelled as this law.

The unguarded discrete-complement candidate had velocity outliers up to 245.6;
those trajectories are rejected. The guarded CPU/CUDA runs finish with maximum
speeds 3.98–6.15. Low isolated-particle density at a free surface is retained in
the receipts, rather than interpreting maximum density alone as acceptance.

## Historical DFSPH comparison

The same fixed-tank input now runs all three existing registered variants:

| Scheme | Physical step |
|---|---|
| `dfsph` | Divergence projection, nonpressure forces, density velocity projection, drift |
| `dfsphPredictor` | Nonpressure forces, divergence projection, density velocity projection, drift |
| `dfsphShift` | Nonpressure forces, divergence projection, drift, rebuild geometry, density position correction, velocity resampling |

The alternate variants now pass configuration to the shared canonical contact
helper, including the shift variant's post-drift rebuild. The case's explicit
scheme guard accepts these names. No new numerical wall evaluator, retained
moment pack, wider arithmetic or native route is introduced. External delta+
shifting is disabled; `dfsphShift` retains its intrinsic density position
correction. The driver records scalars already returned by pressure solves,
without additional device readback.

All 36 runs finish: three schemes, three no-slip viscosity models, CPU/CUDA and
FP32/FP64. Each has 512 particles and 1,000 steps of .001 s, C2, `n_h=4`,
nu=.01, the same contact-Shepard/hydrostatic pressure and relaxation .25 used
above. The GPU was shared. These are complete-step latency measurements at a
small particle count, not large-batch GPU throughput or isolated speed ratios.

| CUDA scheme | Wall model | Type | Final speed | Final energy | Count past .5 dx | Peak crossing / dx | Mean density / divergence iterations | Median step ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Classic | Projected geometric | float32 | 3.98939 | 1.63922 | 0 | 0.000000 | 2.058 / 1.000 | 11.555 |
| Classic | Projected geometric | float64 | 3.98321 | 1.63257 | 0 | 0.000000 | 2.057 / 1.000 | 12.916 |
| Classic | Morris geometric | float32 | 4.08663 | 1.73238 | 0 | 0.246972 | 2.057 / 1.000 | 11.735 |
| Classic | Morris geometric | float64 | 4.09895 | 1.69638 | 0 | 0.406775 | 2.058 / 1.000 | 12.975 |
| Classic | Morris complement | float32 | 3.97570 | 1.64704 | 0 | 0.484394 | 2.059 / 1.000 | 12.138 |
| Classic | Morris complement | float64 | 3.90207 | 1.65989 | 1 | 0.550148 | 2.058 / 1.000 | 13.064 |
| Predictor-first | Projected geometric | float32 | 4.13025 | 1.66961 | 0 | 0.000000 | 2.048 / 1.000 | 12.101 |
| Predictor-first | Projected geometric | float64 | 4.02728 | 1.69144 | 0 | 0.017248 | 2.048 / 1.000 | 13.186 |
| Predictor-first | Morris geometric | float32 | 3.95733 | 1.72257 | 0 | 0.301317 | 2.048 / 1.000 | 12.163 |
| Predictor-first | Morris geometric | float64 | 4.08583 | 1.73869 | 0 | 0.306114 | 2.049 / 1.000 | 13.336 |
| Predictor-first | Morris complement | float32 | 4.14051 | 1.73130 | 1 | 0.731063 | 2.049 / 1.000 | 11.664 |
| Predictor-first | Morris complement | float64 | 4.19230 | 1.68978 | 1 | 0.628461 | 2.049 / 1.000 | 13.259 |
| Position-shift | Projected geometric | float32 | 4.16831 | 1.70721 | 0 | 0.000000 | 9.131 / 1.000 | 21.940 |
| Position-shift | Projected geometric | float64 | 4.02569 | 1.71398 | 0 | 0.000000 | 9.132 / 1.000 | 25.672 |
| Position-shift | Morris geometric | float32 | 4.39985 | 1.74230 | 0 | 0.448826 | 9.319 / 1.000 | 21.135 |
| Position-shift | Morris geometric | float64 | 4.42010 | 1.73805 | 2 | 0.644703 | 9.319 / 1.000 | 26.201 |
| Position-shift | Morris complement | float32 | 3.95545 | 1.68599 | 1 | 0.524086 | 9.370 / 1.000 | 20.887 |
| Position-shift | Morris complement | float64 | 4.10160 | 1.69340 | 1 | 0.571936 | 9.362 / 1.000 | 26.205 |

Every one of the 72,000 density/divergence calls meets its existing stopping
rule. Density uses mean compression error .01% of rest density; divergence
uses .1% equivalent density change per step. These are all-fluid average
compression criteria with the existing sampling masks, not maximum pointwise
error bounds. Raw free-surface density deficiencies remain in the receipts.
The largest recorded mean density error is 0.00999999%; the largest divergence
error is 0.0281504% equivalent density change per step.
Density iterations span 2.048–9.370 on average; the largest individual solve
uses 22 iterations. Every divergence solve uses one iteration.

CPU repeats complete in both precisions. Their individual speed, energy,
density, crossing and latency rows are in the linked archive's directly readable
table; they are correctness repeats, not a Warp CPU optimization milestone.
Twelve actual-step regressions pass on CPU/CUDA in both types, checking that
all variants use canonical contacts and retain zero analytic workspace.

**Containment remains model-specific and is not universally accepted.** Compare
peak crossing, not just the half-spacing counter; no particle clamp or gate
change is used. This is a matched solver comparison, not evidence of exact
particlewise agreement in a chaotic impact trajectory.

A separate periodic-fluid uniform-transport regression has one FP32 failure:
predictor-first changes velocity by `2.3305416e-5` against its `2e-5` limit.
The immutable source before this contact connection fails identically. Its
position-shift counterpart passes. This recorded solver diagnostic is outside
the current nonperiodic polygon consumer, and is not counted as accepted
periodic-solver support. Its tolerance and production implementation are unchanged.

[All 36 result rows, 72,000 convergence records, exact sources and checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-dfsph-comparison-20261120/README.md)
remain outside the checkout. Whole-solver F6, periodic/moving polygon simulation,
disc geometry and remaining triangle terms retain their explicit scopes.

## Streamwise periodic channel

The registered `periodicChannel` connects DFSPH, DFSPH-Predictor, DFSPH-Shift
and IISPH to C2 plates with `n_h=4`, self pressure and the Morris
no-slip moment closure. Select `dfsph`, `dfsphPredictor`, `dfsphShift` or
`iisph` with `--integrationScheme semiImplicitEuler --no-shifting
--wallViscosityClosure noslipMoment`. DFSPH-Shift still
applies its own density-position correction. The disabled shifting option
controls the additional particle shift.

The Morris mirror closure also accepts Wendland C4, C6 and cubic spline
with `n_h=4`. Both fluid and wall use the supplied viscosity divided by
the selected kernel's exact dimensionless square-lattice factor. The
no-slip moment and discrete complement checks below use C2.

The following longer runs used the former relocated plate startup. At 500 steps
and t=.5, mean velocity was .017534 against .017788 from the
transient Poiseuille solution at the sampled heights. Relative profile L2
error was 1.35%, minimum clearance .01488 and crossings zero. The pressure
actions retain zero pair/work bytes. In the original Nx16, dt=.0001 rest
lattice, the 0.487% density excess created a first-step transverse velocity
of 12.8434 in both velocity-projection DFSPH variants. An equivalent long
planar domain reproduced the kick to within 5.1e−13 in FP64.
[DFSPH-Shift and same-state planar control](../../warpSPHDevelopment/curvatureBoundaries/results/periodic-channel-dfsph-shift-20261126/README.md)

The historical velocity-projection presets ran 32 zero-jitter position
relaxations before the clock started. The current channel setup omits those
passes. The historical IISPH case selected a 0.3 Jacobi factor through the standard solver override
`schemeOverrides={"iisph": {"relaxationFactor": 0.3}}`. The case preserves the
IISPH solver's configured factor. At 0.5, the first Nx32 solve exhausted
100 iterations and its computed acceleration caused the timestep check to
fail. The relocated, pre-relaxed Nx16 startup stayed below 0.001 peak speed
in the first five steps. At Nx32, t=.5, the three velocity-projection variants had
1.3520–1.3523% relative profile L2 error across CPU/CUDA and FP32/FP64,
with no sampled crossings and zero analytic pair/work storage. At Nx48,
t=1, CPU FP32 profile errors are 0.400–0.402%.
[Startup controls and matched profiles](../../warpSPHDevelopment/curvatureBoundaries/results/periodic-channel-projection-startup-20261127/README.md)

### Plate reactions

The channel reports `platePressureLoad`, `plateViscousLoad` and their sum in
the streamwise direction on both plates. The projection uses a device
reduction of the wall extrapolation and the pressure stages that changed
fluid velocity, plus the viscosity from the actual RHS. IISPH contributes
one pressure stage. DFSPH and DFSPH-Predictor contribute the density and
divergence velocity projections. DFSPH-Shift contributes its divergence
velocity projection. Its density-position multiplier and velocity remapping
are numerical transport and excluded from the reported pressure force.
The 30-step momentum checks account separately for that remapping. The
reduction uses the existing gradient and pressure arrays with two launches
and bounded partials. Use `--no-measurePlateLoad` to disable diagnostics.
[Momentum checks and implementation receipt](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-plate-and-rotating-loads-20261127/README.md)

## Reproduction

```bash
NUMBA_CACHE_DIR=/tmp/fluxbridge-numba-cache MPLCONFIGDIR=/tmp/fluxbridge-matplotlib \
python scripts/bench/fluxbridge_delta_simulation.py --scheme iisph \
  --viscous-law morris --wall-viscosity noslipMoment --wall-bc noSlip \
  --complement-moments --nu .01 --device cuda:0 --precision float32 \
  --nx 48 --dt .001 --steps 1000 --output /tmp/iisph.json
```

Omit `--complement-moments` for geometric Morris. Select `--viscous-law alpha`
for projected viscosity. Select `--scheme dfsph`, `dfsphPredictor` or
`dfsphShift` for the three existing DFSPH variants; all other matched settings
are unchanged.
Full-step diagnostics are explicit and do not feed saved host data into stepping.

The [operator baseline](fluxbridge-cost-stability.md#projected-viscosity-and-incompressible-consumer)
contains readable accuracy, throughput, total-storage and resource tables.
[Exact sources, raw trajectories, rejected attempts and reproduction receipts](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-viscosity-completion-20261120/README.md)
remain outside the checkout. This does not complete the remaining triangle
W^5/wedge/torque/contact packages, disc geometry, native or AD work.
