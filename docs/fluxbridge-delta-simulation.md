# First FluxBridge delta+ simulation

The existing downstream `dambreak` case now accepts
`wallRepresentation='fluxbridge'`. It runs the existing fluid solver and delta+
shifting with canonical polygon wall integrals. The first qualified case is a
fixed, nonperiodic rectangular tank, C2 kernel, `n_h=4`, free-slip mirror
viscosity and hydrostatic wall pressure. The comparison explicitly uses RK4,
`dt=0.0005`, `nx=48` (512 fluid particles) and active default delta+ shifting.
It preserves the solver's existing shift/transport law; this is not a change to
the literal Sun-2017 variant or a new fluid integrator.

## Execution and ownership

The downstream consumer is
`warpSPH/modules/analyticBoundary/fluxbridgeDevice.py`. It constructs typed edges
on device, calls canonical `Geometry.polygon(..., solid='outside')`, borrows the
typed Core compact hash and reuses one evaluator/batch. Query/support changes
refresh the hash and sparse adjacency; velocity/pressure changes reuse geometry.
The case's known lattice extent bounds geometry-cell tasks independently of
particle count. Four edges give an explicit `4N` pair-capacity bound.

The shared 14-component analytic bundle supplies occupancy, gradient, first
moments of the gradient, cone gradient, Laplacian, fifth-power gradient and
support area. The consumer assembles continuity, wall pressure, free-slip
viscosity, tensile shifting, contact impulse and wall-aware surface detection in
selected-type Warp kernels. The detector reuses existing fluid cover/count,
covariance, dilation and gradient operators; it does not introduce another
neighbor algorithm. Fifth-power gradients are divided by five to obtain
`integral W^4 grad W`. The same wall continuity is used by time-centred drift.

Physical outputs have Torch ownership and exact-type zero-copy Warp views.
No CPU NumPy adapter or DLPack deleter is needed in runtime. The consumer holds
fixed controls without retaining the scheme that owns it. Warm actions and
changed-input updates reuse the requested outputs and existing bounded analytic
workspace; no coefficient pack or new analytic scratch is introduced.
Construction, updates and closures are checked with numerical host libraries,
readbacks, casts and synchronization blocked; warm updates/closures also block
Warp allocation. Independent closure and covariance oracles remain outside
those scopes. The unchanged integral/closure budgets are `1e-5 / 1e-10`.

The benchmark uses the existing case initialiser to generate the fluid fixture;
that initialiser and its plotting-contour helpers are not an F6 qualification of
the entire SPH solver. All saved trajectories, frame copies, status checks and
plots are explicit diagnostics, outside wall execution. Neither the previous
wall implementation nor its saved outputs participate in canonical stepping.

## Reproduction

With the downstream `warpSPH`, Core and integrator packages installed from the
recorded sources:

```bash
NUMBA_CACHE_DIR=/tmp/fluxbridge-numba-cache \
MPLCONFIGDIR=/tmp/fluxbridge-matplotlib \
WARP_CACHE_PATH=/tmp/fluxbridge-delta-simulation-cache \
python scripts/bench/fluxbridge_delta_simulation.py \
  --device cuda:0 --precision float32 --nx 48 --steps 2000 \
  --frame-every 100 --output /tmp/fluxbridge-delta.json
```

Use `--device cpu` or `--precision float64` for separate qualification. The driver
selects Warp operators, one Torch CPU thread and eager execution. Whole-step
CUDA graph capture rejects in this first case. The previous analytic-wall
control uses `--representation analytic` in a separate process with `PYTHONPATH`
pointing at the complete boundary package frozen at `8e03502`; it is an oracle,
not a restored bridge in the current package. Source hashes, full trajectories,
commands, clean process exits and plots are in the
[external measurement archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-delta-first-simulation-20261119/README.md).

## Measured comparison

CUDA runs cover 2,000 steps (one second), including downstream-wall impact.
Both types start with exactly the same positions and masses as their separately
executed previous-wall controls, and all runs exit cleanly. Both pass the
existing downstream dam-break aggregate gates (5% maximum speed, 8% energy,
0.01 density-bound difference and no penetration). These simulation gates do
not replace the tighter per-operator accuracy tests.

The periodic-contact and polygon-field closeout replayed the fixed C2 case.
The 600-step CPU runs meet the gates against the previous canonical runs in
both precisions. The 2,000-step CUDA runs meet them against both the archived
analytic wall and canonical controls. Three FP32 particles finish more than one
spacing from their analytic-wall counterparts. The FP64 run has none.
[Closeout trajectories and comparison receipts](../../warpSPHDevelopment/curvatureBoundaries/results/contact-polygon-primal-20261123/README.md#fixed-c2-delta-trajectory-replay)

| At one second | Canonical FP32 | Previous FP32 | Absolute difference |
|---|---:|---:|---:|
| Maximum speed | 7.4512186 | 7.4520497 | 0.0008311 |
| Kinetic energy, solver units | 3.8781600 | 3.8779712 | 0.0001888 |
| Minimum density | 0.9451669 | 0.9453231 | 0.0001561 |
| Maximum density | 1.0070734 | 1.0070541 | 0.0000193 |
| Run-out front | 1.9701272 | 1.9700693 | 0.0000579 |
| Wall penetration | 0 | 0 | 0 |

Over the entire FP32 run, density ranges from 0.94517 to 1.08560; the previous
wall run ranges from 0.94532 to 1.08544. This is reproduction of the existing
scheme's impact excursion, not validation against an experiment. FP64 final
speed/energy differences are `7.93e-8 / 3.57e-8`; front difference is `4.63e-10`.

**Particlewise differences remain visible:** at one second, FP32 position
RMS/max differences are `0.009624 / 0.089638` (`dx=0.041667`); 7/512 particles
exceed one spacing. Maximum velocity-vector difference is 0.19836. At 0.3 s,
position RMS/max differences are only `7.46e-6 / 4.31e-5`. FP64 one-second
position RMS/max differences are `2.78e-6 / 4.12e-5`. Per user direction,
dam-break and sloshing flows are chaotic and even floating-point rounding can
produce measurable later trajectory differences. Retain these measurements as
diagnostics; particlewise identity is not an acceptance gate or continuation
blocker. The aggregate gates and independent operator tolerances remain unchanged.

| Device | Type | Simulated time | Canonical median step | Previous median step |
|---|---|---:|---:|---:|
| CUDA | FP32 | 1.0 s | 22.20 ms | 38.35 ms |
| CUDA | FP64 | 1.0 s | 26.62 ms | 36.87 ms |
| CPU | FP32 | 0.3 s | 76.21 ms | Not measured |
| CPU | FP64 | 0.3 s | 65.62 ms | Not measured |

CUDA is RTX PRO 6000 Blackwell; access was shared, and the six final workers ran
serially. Timings exclude the first five steps, include complete fluid steps,
and use one Torch CPU thread for both implementations. The FP32 observed
speedup is 1.73x and FP64 is 1.39x. This 512-particle workload measures latency,
not saturated interactions/s. Large-batch wall throughput remains in the
[operator baseline](fluxbridge-cost-stability.md#polygon-delta-wall-comparison).
The full step is not a compute-bound FP64 kernel, so its ratio does not measure
the device's 1/64 FP64/FP32 peak. Warp CPU optimization remains deferred.

Retained CUDA boundary buffers total 0.583 MiB FP32 / 1.044 MiB FP64, including
0.219 / 0.438 MiB bounded analytic workspace and 0.058 / 0.113 MiB requested
physical outputs. These counts exclude fluid-solver storage, allocator reserve,
JIT and driver memory. They are not whole-process peak measurements.
Ten CPU/CUDA consumer regressions pass, covering both types, independent
closures/covariance, guarded construction, changed-input reuse and complete
solver steps. The offline `fluxbridge_delta_compare.py` records all checkpoint
and particlewise differences and enforces the existing aggregate gates.

## Fixed streamwise-periodic channel

The warpSPH `periodicChannel` case represents the top and bottom plates as
the exterior of a polygon tile. Pairing the two vertical cut edges makes the
channel periodic in x. A particle crossing the cut continues to see the same
horizontal wall, normal and viscosity moments. The supported case uses fixed
plates, 2D Wendland C2 delta-SPH and support that reaches at most one plate.
The streamwise force drives the fluid. With `bodyForceAtWall=True` it also
enters the hydrostatic wall-pressure continuation through the first gradient
moments. The on/off and linear-response checks hold the particle state fixed.

Run `python -m warpSPHRun periodicChannel --nx 32 --nSteps 2500 --no-plot --no-store`
from the configured warpSPH environment. The registered case selects the
canonical wall, eager RK2, Michel shifting and plate-load recording. The
Michel wall contribution takes the maximum over the part of the support
circle inside a plate, updating the existing fluid characteristic-speed
output in place. `platePressureLoad` and `plateViscousLoad` are physical
horizontal reactions per unit depth, reported at the last RHS evaluation.
`plateLoad` is their sum over both plates. Use `--fluidViscosity morris`
for physical viscosity or `--shiftScheme deltaSPH` for delta shifting.
[Michel closure](../../warpSPHDevelopment/curvatureBoundaries/results/periodic-channel-michel-20261126/RECEIPT.md)
· [Reaction definition and stage checks](../../warpSPHDevelopment/curvatureBoundaries/results/periodic-channel-plate-load-20261126/README.md)

The default 512-particle run completed 2,500 steps on CPU and CUDA in FP32.
On CUDA the plate reaction per unit mass was 0.02329822 and the rate of
change of mean velocity was 0.02669515 over the latter half of the run.
Their sum agreed with the applied 0.05 acceleration to 0.0133% on both
devices, within the original 5% budget. No particle crossed either plate.
[Registered default, source and trajectories](../../warpSPHDevelopment/curvatureBoundaries/results/periodic-channel-default-20261126/README.md)

In a channel of width 0.5 with 512 particles, forcing 0.05 and nominal
kinematic viscosity 0.0276903, the no-slip Morris run with delta shifting
reached time 0.5 in 2,500 steps. The FP64 mean streamwise velocity was
0.015714, compared with 0.016189 for the transient Poiseuille solution at
the particle heights. The relative profile L2 error was 3.42% with the wall
pressure continuation enabled and 2.54% with it disabled. All 2,501 sampled
states kept every particle centre outside the plates. These values measure
the developing flow. [Reference solution and measured profiles](../../warpSPHDevelopment/curvatureBoundaries/results/periodic-channel-fluxbridge-20261126/README.md)

## Fixed circular obstacle with a free surface

The registered warpSPH `impact` case accepts `fixedDiscRadius` for a stationary
circle at the origin. Set `inviscid=False` and a positive `nu` for Morris or keep
the case's artificial viscosity for the mirror comparison. A ready-to-run
configuration uses nonperiodic 2D Wendland C2, eager steps and four spacings
per support. [Run configuration and replay](../../warpSPHDevelopment/curvatureBoundaries/results/disc-registered-impact-20261126/README.md)

The downstream delta-SPH wall also accepts a fixed typed disc or directed polygon as
`fluxbridgeDomain`, with an explicit `fluxbridgePairCapacity`. The comparison driver
uses the registered impact setup, delta shifting, RK2 and free-slip
mirror viscosity. One translating drop strikes a stationary disc in an open
nonperiodic fluid domain. The initial state, timestep and wall laws are identical
for the implicit disc and both inscribed polygons. This case uses one obstacle,
with no enclosing tank, rotation, or rigid-body feedback.

At 193 particles, radius 0.25, spacing 1/64 and support 1/16, all three CPU
FP32 runs completed 1,000 steps (0.5 s) without a particle centre entering
the nominal circle. The minimum clearance was 0.222 particle spacings for the
disc, 0.197 for 32 sides and 0.224 for 128 sides. Final horizontal momentum
differed from the disc by 6.24% with 32 sides and 0.38% with 128 sides. The
disc density ranged from 0.858 to 1.169 times rest density during the impact.
The 1,000-step CUDA FP32 disc and 128-side trajectories also had zero crossings.
Final polygon momentum was 0.46% higher and kinetic energy 0.61% lower than the disc.
The 250-step disc, 32-side and 128-side comparisons also passed in FP32 and
FP64 on CPU and CUDA. In all four panels the final 128-side momentum and energy
differed from the disc by 0.096% and 0.050%. The warmed disc consumer also
passed changed-position checks with host work and allocations blocked on
both devices and in both precisions.
The recorded circle clearances use the nominal radius for all three runs.
The driver also reports signed clearance and crossings against each run's
own wall (`wall_clearance_dx`, `inside_wall`). A particle in the gap between a
polygon edge and the circular arc lies outside the polygon. Use aggregate
momentum, energy and density to compare the evolving flows across resolutions.
Particlewise displacement is diagnostic. Large-batch
operator benchmarks provide throughput. Run
`scripts/bench/fluxbridge_disc_delta_impact.py --sides 0 --steps 1000 --output /tmp/disc.json`;
repeat with 32 and 128 sides.
[Matched trajectories, precision checks and source snapshots](../../warpSPHDevelopment/curvatureBoundaries/results/disc-delta-impact-20261125/README.md)

### Physical Morris viscosity on the fixed obstacle

Pass `--morris-nu 0.001` to the same impact driver to select the physical
Morris law in both fluid and wall. The wall uses the existing C2 scalar with
regularization `h²/400`. For free slip the solver projects velocity onto the
normal at the nearest surface point. For no slip it uses the full relative
velocity. Both slip conditions passed FP32 and FP64 force checks on CPU and CUDA against an independent circular
integral at an oblique overlap, on the surface, and outside support. The impact
trajectory uses free slip.

At 250 CPU FP32 steps the final horizontal momentum difference from the implicit
disc fell from 1.294% with 32 sides to 0.089% with 128 sides. At 1,000 steps
the 128-side momentum and energy differed by −1.288% and +0.776%. Both runs
kept every particle centre outside the nominal circle throughout. At 250 steps
the 128-side control matched the disc within 0.090% in final momentum and
0.016% in energy across FP32/FP64 on both CPU and CUDA.
[Exact solver, force checks and matched trajectories](../../warpSPHDevelopment/curvatureBoundaries/results/disc-morris-delta-impact-20261125/README.md)

## Fixed triangle mesh in delta-SPH

The fixed Wendland C2 mirror wall accepts a nonperiodic triangle area mesh with
explicit exterior sides. Label only the physical outline so contact and sector
queries ignore interior edges. The two-triangle solid square and four-edge
polygon use the same 14 wall terms with Laplacian mirror viscosity. Selecting
physical Morris viscosity adds one scalar, the integral of the regularized
Morris profile over the solid. The free-slip and
no-slip checks cover both precisions on CPU and CUDA, including pressure,
viscosity, contact impulse and a sector area with an independent analytic value.
The triangle batch evaluates the Morris scalar and ordinary wall columns in
its existing per-query contraction. It reduces the two fifth-power shifting
gradients directly into the same output. Both viscosity choices retain zero
per-pair numerical results. The fixed delta-SPH binding still excludes periodic
triangle tiles, moving frames and the quadratic no-slip balance.

The matched CPU impact ran 193 particles for 250 steps with identical initial
states for the two representations in each precision. Neither representation
recorded a penetration. The largest final position differences were 0.098
particle spacings in FP32 and 0.073 in FP64. Replaying the same FP64 states
around the late shift divergence gave identical contact distances and normals
and scaled raw/force differences at most 2.26e−15. CUDA coverage here is for
the wall actions. [Laplacian mirror sources and trajectories](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-typed-delta-20261125/README.md)

For Morris viscosity (kinematic viscosity 0.001), the same 193 particles
completed 250 steps for triangles and polygons on CPU and CUDA in both precisions.
Every sampled state kept all particle centres outside the square, with minimum
clearance 0.285 spacings. Across both devices and precisions the largest absolute
differences between the two representations were 1.31e−8 for aggregate horizontal
momentum and 3.56e−5 for kinetic energy. The solver force and its
normalized raw input have separate identical-state checks. [Morris controls and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-fixed-delta-morris-20261126/README.md)

## Fixed periodic obstacles

`cylinderWake` and `stokesArray` build a fixed occupied disc or square in
the canonical frame and periodic search. WarpSPH applies the mirror law and
reports separate physical pressure and viscous reactions from the last RHS.
The wake uses warpSPH's standard Dirichlet interface to prescribe $u_x=U$
within one kernel support on each side of the streamwise periodic seam.
The transverse component and the flow outside the buffer evolve normally.
The Stokes array remains driven by a uniform body acceleration `f`.
The wake starts at far-field speed $U$. Near the obstacle it
takes the curl of a streamfunction that ramps from zero with a quintic of
the exterior distance. The ramp extends one diameter, shortened if needed
to meet the uniform field before the nearest-image seam or freestream buffer.
This gives zero wall velocity and a divergence-free continuum initial field.
Drag, lift and the nominal Reynolds number use $U$ as their reference speed.
The bulk speed evolves in response to the buffer and the wake. The artificial
viscosity option uses the continuum coefficient at nominal Reynolds number.
[Matched full-speed startup check](../../warpSPHDevelopment/curvatureBoundaries/results/uniformly-forced-square-wake-20261126/full-speed-initialization/README.md)

The Dirichlet wake completed 125,000 CUDA FP32 steps for each obstacle at
nominal Re=100. In the final 25 time units, the full-width upstream speed
averaged $0.998U$ for both shapes. The disc had no crossings. The square
had one six-step episode at $tU/D=68.994$, with penetration up to $0.000473D$.
[Buffer probes, crossing history and checkpoints](../../warpSPHDevelopment/curvatureBoundaries/results/dirichlet-buffer-wake-20261127/README.md)

At 5% blockage in a `34D × 20D` cell, the same buffer kept the mean upstream
speed at $0.999U$ for both shapes through the late part of the continuation
to $tU/D=160$. Mean drag over 140–160 was 1.829 for the square and 1.278 for
the disc. No crossings were observed at the 100-step diagnostic interval.
[Continued wakes, adaptive-speed videos and drag reference lines](../../warpSPHDevelopment/curvatureBoundaries/results/wake-5pct-through-t160-20261127/README.md)

With the earlier uniform body drive, the smooth-start square and disc
completed 125,000 CUDA FP32 steps at nominal Re=100 with zero crossings at
accepted steps. The archived
uniform-start square showed two penetrations by the same endpoint.
The smooth-start square came within `0.000142D` of the wall. Both cases
slowed under the imposed drive, ending at bulk Reynolds numbers 77.6 and
91.5 for the square and disc. This qualifies the observed containment
window, while steady operation at the target speed remains unverified.
[Longer wake histories and checkpoints](../../warpSPHDevelopment/curvatureBoundaries/results/uniformly-forced-square-wake-20261126/through-t125/README.md)

Stokes reports drag relative to dynamic viscosity times superficial velocity
and starts with
the lattice cut at the physical wall. Set `wallCut=0.5` to reproduce the
extra half-spacing clearance used in the archived disc comparison.

The wake measurements below use frozen source snapshots with earlier
velocity-driven setups. They quantify those setups.

For Michel shifting the ghost velocity uses the integrated wall-gradient
direction. Near a square corner this direction depends on both faces. The
directional speed uses the occupied shape within the particle support. A
single fixed disc uses its tangent cone or clipped circular lens. The square
uses the maximum over two triangles that exactly partition the square.
This calculation consumes existing moments and writes directly into the
fluid characteristic speed. It adds zero numerical pair or query workspace.
A support may touch one periodic image of the compact obstacle.

The archived Re=100 wake at 32 spacings per diameter used C2, Michel shifting,
alpha mirror viscosity, RK2 and a pinned stream. The CUDA FP32 comparison
replays each shape against its own earlier force history over 12,000 steps.

| Shape | Fluid particles | Mean drag, last 6,000 steps, prior → current | RMS lift, same interval, prior → current | Minimum clearance / D | Current crossings |
|---|---:|---:|---:|---:|---:|
| Disc | 72,916 | 1.35653 → 1.35361 | .01357 → .01053 | .001634 | 0 |
| Square | 72,704 | 2.13281 → 2.13845 | .04252 → .04640 | .001441 | 0 |

The pinned velocity held exactly on every accepted step in both runs. The
coarser disc with three spacings across its diameter initially has a fluid
site exactly on the surface. At its first step one site crossed .000212D
and returned outside at step two. Strict containment depends on resolution
and initial clearance. [Wake inputs, histories and cost](../../warpSPHDevelopment/curvatureBoundaries/results/cylinder-wake-fluxbridge-20261126/README.md)

In the archived runs with streamwise driving alone and 32 spacings per square width, doubling the
clearance from 6.75D to 13.5D lowered mean drag from 1.675 to 1.313 over
convective times 6–12. The difference reversed over 30–36, with means of
2.066 and 2.129 respectively. In that later interval the streamwise velocity
immediately before the driving strip averaged 0.910U and 0.972U over a
one-width transverse band centred on the midline. Five widths behind the rear
face, lateral wake displacement was still growing in both boxes. Both runs
remained finite with zero square crossings over 36,000 accepted steps.
[Registered inputs, histories and video](../../warpSPHDevelopment/curvatureBoundaries/results/cylinder-wake-fluxbridge-20261126/square-wake-t36-streamwise-only/README.md)

The Re=100 square at 5% blockage uses a 34D by 20D periodic box with
streamwise-only driving, 24 particle spacings per width and calibrated Morris
viscosity. CUDA FP32 completed 80,000 steps with 391,104 particles and zero
square crossings. Mean drag increased from 1.213 at convective times 60–70
to 1.346 at 70–80. The two measured lift cycles gave Strouhal numbers 0.1453
and 0.1465, close to the 5% blockage open-outlet reference value of 0.146.
The last drag window remains 7.8% below the reference mean of 1.460.
[Low-blockage inputs, force histories and VisPy replay](../../warpSPHDevelopment/curvatureBoundaries/results/cylinder-wake-fluxbridge-20261126/square-wake-5pct/README.md)

An extension to 160 convective times reproduced all 80,001 original diagnostic
records exactly. Mean drag over 120–160 was 1.644, 12.6% above the reference,
and the four ten-time-unit means varied from 1.642 to 1.646. Lift amplitude
continued to decline. WarpSPH's standard exporter saved checkpoints and VisPy
video. A nine-step CUDA restart reproduced drag exactly and differed in lift
by 8.4e-7. The run ended with zero square crossings.
[Extended run and restart files](../../warpSPHDevelopment/curvatureBoundaries/results/cylinder-wake-fluxbridge-20261126/square-wake-t160/README.md)

The registered 30D × 15D Morris wake at ten spacings per diameter is a sparse
workload. The disc has 176 live query-disc pairs among 44,920 fluid particles.
The square has 368 live query-edge pairs among 44,900 particles. Timings cover
particle and wall search, contact, moments, pressure, viscosity, shifting and
load reduction. The dense column isolates Michel's speed calculation on
replicated contributing rows, using 65,536 rows on CPU and 4,194,304 on CUDA.

| Shape | CPU complete FP32 / FP64, M pairs/s | CUDA complete FP32 / FP64, M pairs/s | CUDA complete FP32 / FP64, ms | CUDA dense Michel FP32 / FP64, M active rows/s |
|---|---:|---:|---:|---:|
| Disc | .010 / .009 | .132 / .099 | 1.34 / 1.78 | 23,566 / 3,982 |
| Square | .017 / .015 | .267 / .109 | 1.38 / 3.38 | 21,936 / 881 |

The complete rates below 1 M/s warrant attention. Updating geometry, search,
contact and moments takes 1.11 ms of the disc's FP32 total. The moment launch
alone takes .092 ms. In FP64 it takes 1.45 ms. The local CUDA characteristic
uses zero compiler-local bytes per thread for both shapes and precisions.

The default Stokes pressure law leaves a 20.2% fluid momentum residual in
the disc transient at t=.5. The fluid-only pressure acceleration accounts
for −.0060574 of the −.0060606 m/s² discrepancy. The wall reactions and the
steady drag benchmark have separate checks. [Stokes-array momentum accounting](../../warpSPHDevelopment/curvatureBoundaries/results/stokes-array-fluxbridge-20261126/README.md)

The matched n=48 pressure-consistent Morris disc reached t=40. Averaged
over t=35–40, mirror gives K=26.9705 and a 0.198% momentum residual. The
experimental guarded fixed-frame complement gives K=26.4278 and a 0.196%
residual. The steady reference is 26.4897. The historical delta-SPH
complement used the fixed query frame without blending in turning-normal
moments. The experimental implementation has an FP32 damping-sign
mismatch on one near-cutoff query in the t=10 snapshot.
[Steady histories and same-state wall-law checks](../../warpSPHDevelopment/curvatureBoundaries/results/matched-stokes-disc-20261126/README.md)

Both fixed-obstacle cases also accept the historical `--pressureConsistent`
option. It removes the uniform-pressure residual from interior fluid rows and
measures obstacle pressure relative to the fluid mean. At t=.5 the matched
FP32 CPU Morris mirror disc gives K=23.25 with ordinary pressure and 38.13
with pressure consistency. The respective force/acceleration residuals are
17.73% and 6.28%. CUDA gives K=38.13 and 6.28% for the latter case.
The earlier steady reference is K=26.49. Its no-slip moment law uses how the
wall normal turns across the occupied part of the kernel support. In the
registered disc, 84 of 184 near-wall particles require this contribution under
the historical coverage rule. Implementing that analytic term is the next
physical requirement for a matched steady drag run. [Pressure correction, load definition and coverage](../../warpSPHDevelopment/curvatureBoundaries/results/stokes-obstacle-pressure-consistency-20261126/README.md)

## Rolling tank and pressure probe

`sloshingTank --wallRepresentation fluxbridge --kernel Wendland2 --execution eager --no-cudaGraph`
uses the two-component rolling gravity direction for both fluid forcing and
hydrostatic wall pressure. The Gaussian fluid probe reports Tait pressure at
Sensor 1 in Pa. The registered particle-wall default uses Wendland C4. With
3,980 particles, the continuous C2 CUDA FP32 run reached 1.15 s after 11,500
steps. The horizontal component of gravity reversed at .9893 s. Minimum wall
clearance was 2.329 mm, with zero crossings. The computed peak was 423.10 Pa
at .9360 s. The experimental record peaked at 381.73 Pa over that interval.
The instantaneous pressure oracle and sensor checks pass on CPU and CUDA in
both precisions. The live direction adds no scratch. The original nonperiodic
rectangle still retains numerical pair storage. [Pressure history, memory and costs](../../warpSPHDevelopment/curvatureBoundaries/results/registered-sloshing-c2-rolling-20261126/RECEIPT.md)

## Limits of the original fixed-tank comparison

This comparison covers the fixed C2 tank and its delta+ law. It does not qualify
incompressible schemes, moving bodies, independent obstacles, periodic polygon
images, no-slip/Morris closures, body loads, other shift laws, normal/MLS pressure
policies or whole-step graph capture. Unsupported case selections reject;
geometry terms, native porting and AD remain separate work. The canonical polygon
engine's wider loop/hole/complement contract is unchanged.


## Sun-2017 preset

`sun2017DeltaSPH` now uses the same canonical fixed-tank wall path. Its actual
preset is preserved: diffusion freezes across the four RK4 stages, and the
stronger Eq. (7) shift uses `R=0.2`. The complete fluid-plus-wall diffusion
refreshes on the next real step; pressure, surface detection and wall geometry
remain live across stages. Eight CPU/CUDA FP32/FP64 regressions compare this
schedule with ordinary deltaSPH and check reuse of the existing bounded buffer.
No new retained analytic storage is introduced.

At nx=48, C2, n_h=4, dt=.0005, free-slip mirror and active preset shifting:

| Device | Type | End time | Final speed | Final energy | Final density range | Peak crossing / dx | Median step ms |
|---|---|---:|---:|---:|---|---:|---:|
| cpu | float32 | 0.3 | 4.319860 | 2.003956 | 0.999996–1.003302 | 0.000000 | 69.504 |
| cpu | float64 | 0.3 | 4.319879 | 2.003952 | 0.999996–1.003303 | 0.000000 | 62.167 |
| cuda:0 | float32 | 1.0 | 6.808701 | 3.855654 | 0.996598–1.119827 | 0.000000 | 23.315 |
| cuda:0 | float64 | 1.0 | 6.836906 | 3.856309 | 0.996596–1.119553 | 0.000000 | 27.298 |

All four finish with no counted or measured crossing. This is the named
Sun-2017 preset, not a trajectory-equivalence claim against generic delta+.
CUDA final maximum density is about 1.12: no incompressibility or experimental
validation is claimed from completion. GPU access was shared; these 512-particle
complete-step times are latency measurements. CPU performance tuning is deferred.
The unchanged mirror bundle retains its previous bounded analytic workspace
(112 KiB CPU FP32 / 224 KiB CUDA FP32; twice those bytes in FP64), plus requested
results and Core search ownership. Sun adds no scratch and does not assert that
the older mirror bundle has zero workspace.

Use the same reproduction command with `--scheme sun2017DeltaSPH`.
[Exact source snapshots, settings and trajectories](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-sun2017-ac-start-20261120/README.md)
are archived externally. The preset does not expand the fixed C2 polygon domain
or complete moving/periodic walls.
