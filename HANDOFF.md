# FluxBridge handoff

Use `warpSPHBoundaries.fluxbridge` for Warp primals. This repo supplies analytic
terms, geometry and physical material actions. warpSPH owns scheme assembly and
rigid-body integration. F1–F6 are closed in their published 2D triangle domains.
Fixed C2 delta-SPH now runs mirror and physical Morris viscosity on an authored triangle mesh. Periodic polygon and disc constant point materials cover Wendland C2, C4, C6 and cubic spline. Native is semi-legacy. The remaining geometry, native, VJP and JVP order is in the plan.
[Frontend](docs/fluxbridge-frontend.md) · [Foundation](FLUXBRIDGE_FOUNDATION_PLAN.md) · [2D closeout queue and restart points](docs/plan-fluxbridge-2d-closeout.md) · [Current CPU/CUDA operator replay](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-2d-closeout-replay-20261127/README.md)

## Current triangle operations

- Ordinary fields and materials cover P0–P3 controls and products through degree
  nine. Low-order Wendland requests, live constant fields and constant point
  materials use local analytic evaluation. Original material controls are the
  default. Retaining weights for repeated loads requires `transpose=True`. Bounded
  raw/value evaluation, grouped differential reductions and resident/streamed
  device execution have separate storage contracts.
  The ordinary P0 triangle Hessian trace is checked for all four kernels.
  Cubic Hessian-only requests reduce directly without retained pair values.
  [Laplacian checks and costs](../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md) · [Fields](docs/fluxbridge-fields.md) · [Material actions](docs/fluxbridge-direct-material.md) · [Allocator and precision checks](docs/fluxbridge-execution.md)
- All four kernels cover W⁵ P0 values, gradients, Hessians and linear scalar
  weights. Sun/Michel shifting uses the unweighted gradient for C2/C4/C6.
  All four kernels cover raw W⁵ weights through degree nine in FP32 and FP64.
  Bound field/load ceilings are nine for C2/cubic, eight/seven for C4
  (FP32/FP64) and six for C6. Fixed C2 delta-SPH Laplacian and Morris mirror walls accept
  triangle meshes with authored exterior sides and reduce shifting and viscosity
  without per-pair numerical storage. [Matched square](docs/fluxbridge-delta-simulation.md#fixed-triangle-mesh-in-delta-sph)
  [Powered-term baseline](docs/fluxbridge-cost-stability.md#fifth-power-term-extension) · [First moments](docs/derivations/fluxbridge-power5-first-moments.md)
- With constant skeleton velocity, point materials integrate distributed world
  torque for P0–P3 resistance and all four kernels on resident and streamed
  triangles, including moving frames and spanning periodic source tiles.
  Supplied-affine work requires a position-reproducing P1–P3 test basis.
  [Body-load API and cost](docs/fluxbridge-direct-material.md)
- Rigid coupling uses physical pressure and viscosity loads. A connected square
  under off-centre loading is the accuracy fixture for this coupling. The
  disconnected array of 16,384 patches remains a throughput and cancellation
  diagnostic. Its 12 recorded pressure torque exceedances do not block compact
  obstacle coupling. The combined-acceleration discrepancy remains visible.
  [Square and distributed results](docs/fluxbridge-consumer-baseline.md#compact-square-rigid-coupling)

## Polygon, contact and solver coverage

- Directed polygons support concave domains, holes, complements, sectors and
  contact. Compact and single-axis spanning periodic bodies use authored cuts
  for spanning walls. Nonperiodic fields support ordinary derivatives through
  P3 and value products through degree nine. Physical derivative loads through
  P3 pass on all four kernels. Periodic first-weight W⁵ derivatives and mixtures,
  the pure W⁵ XY scalar and constant fields pass on all four kernels. Compact
  affine fields cover all four kernels, quadratic and cubic fields C2. C2 viscosity and
  shifting bundles reduce without retained edge results. All four kernels support
  periodic constant point work and source-tile torque. The shared C6 FP32 viscosity repair
  passes the independent polygon and triangle clipped-square checks.
  [Polygon contracts and timings](docs/derivations/fluxbridge-polygon-domain.md) · [Clipped-square repair](docs/derivations/fluxbridge-alpha-viscosity.md)
- Resolved discs support ordinary P0–P3 fields and loads on all four kernels,
  including compact periodic images. Nonperiodic constant PSD resistance supports
  cubic skeletons and point or affine fluid reconstruction. All four kernels support
  Cartesian Morris and projected viscosity moments for 0.125 ≤ R/h ≤ 16.
  The dense small-disc FP32 C2 load passes its original regression. Compact
  periodic constant point materials now pass force, power, compact A/b and source-tile
  torque on all four kernels. [Periodic material checks](../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-constant-material-parity-20261126/README.md)
  [Disc fields](../warpSPHDevelopment/curvatureBoundaries/results/disc-compact-periodic-cubic-fields-20261125/README.md) · [Viscosity](../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-viscosity-parity-20261125/README.md) · [Registered fixed-circle impact](../warpSPHDevelopment/curvatureBoundaries/results/disc-registered-impact-20261126/README.md)
- The registered C2 delta-SPH `periodicChannel` runs with canonical plates,
  Michel shifting and separate pressure/viscous plate loads by default. Its
  2,500-step momentum balance closes to 0.0133% on CPU and CUDA. All three
  DFSPH variants and IISPH reach about 1.35% transient profile L2 error with
  calibrated plates and report separate physical pressure and viscous reactions.
  [Delta channel](docs/fluxbridge-delta-simulation.md#fixed-streamwise-periodic-channel) · [Projection and startup controls](docs/fluxbridge-incompressible.md#streamwise-periodic-channel)
- **Shared rigid-body solver coupling is open.** The moving-body implementation
  is specific to C2 delta-SPH with authored triangle meshes, the Morris
  no-slip complement, eager explicit Runge–Kutta stepping and shifting off.
  CPU and CUDA checks cover two freely moving bodies and motion across a
  periodic seam beside a fixed body. DFSPH and IISPH still report fixed-wall
  loads through a separate path.
  [Coverage and closeout criteria](docs/plan-fluxbridge-2d-closeout.md#moving-wall-model-in-warpsph)
- The registered fixed-disc and square wakes use a standard streamwise
  Dirichlet buffer and ordinary transverse periodicity. At 5% blockage both
  CUDA FP32 runs reached $tU/D=160$ with upstream speed near $0.999U$
  and no sampled crossings. The fixed-wake cases are accepted for this
  closeout. The open-outlet drag comparison remains documented.
  [Wake setup and historical comparisons](docs/fluxbridge-delta-simulation.md#fixed-periodic-obstacles)
  The rolling C2 tank
  passes the first gravity reversal with zero crossings and a 423 Pa probe peak.
  The registered Morris mirror Stokes disc gives steady K=26.970 against
  26.490, with a 0.20% momentum residual. The optional fixed-frame wall-law
  experiment is archived outside the FluxBridge closeout.
  [Matched Stokes study](../warpSPHDevelopment/curvatureBoundaries/results/matched-stokes-disc-20261126/README.md)
  [Cases, physical limits and evidence](docs/plan-fluxbridge-2d-closeout.md#active-closeout--27-november-2026)
- Fixed C2 polygon walls run delta+, Sun-2017, IISPH and three DFSPH variants
  on the published cases. Morris and projected viscosity, both no-slip laws
  and the guarded Morris complement have separate coverage. Compare dam-break
  aggregates; particlewise drift is diagnostic. Remaining wall crossings,
  periodic predictor transport and whole-solver execution limits are in the
  solver contracts. [Delta+/Sun](docs/fluxbridge-delta-simulation.md) · [IISPH/DFSPH](docs/fluxbridge-incompressible.md)
- ACSPH packages 1 (contact) and 2 (Michel shifting) are closed. Package 3
  remains open for conservative and wall-only pressure policies, contact
  active sets and matched cost. On CUDA FP32 the 16,471-particle contact preset
  finished one second at 0.0625 ms with zero caps and peak CFL 0.162.
  Local equation defects and a 0.187-spacing maximum crossing remain measured.
  [Trajectory and local checks](../warpSPHDevelopment/curvatureBoundaries/results/ac-contact-timestep-20261127/README.md)
  [ACSPH plan](docs/plan-fluxbridge-acsph.md) · [Pressure and impact results](docs/fluxbridge-acsph-pressure.md)

Use spaced workloads with the Core particle hash for search comparisons. CPU
Warp costs are reported separately; multicore tuning is deferred to native.
Hardware counters for executed spills and occupancy remain unavailable. The
removed provider/Scene backend stays outside installed discovery. Exact source
snapshots, test receipts and experiment history belong in the external archive.
[Search costs](docs/fluxbridge-search-cost.md) · [Retirement](docs/fluxbridge-frontend.md#removed-consumer-routes) · [Evidence policy](docs/validation.md)
