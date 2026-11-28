# FluxBridge handoff

Use `warpSPHBoundaries.fluxbridge` for Warp primals. This repo supplies analytic
terms, geometry and physical material actions. warpSPH owns scheme assembly and
rigid-body integration. F1–F6 are closed in their published 2D triangle domains.
Fixed delta-SPH walls use the selected Wendland C2, C4, C6 or cubic spline
kernel. Projected dam-break and periodic-channel startup obtains its effective
straight-wall distance through the public FluxBridge occupancy request.
All four channel solvers start from the same sampled positions. The second
row remains compressed and the velocity projection startup gate is deferred.
[Solver scope and startup checks](../docs/fluxbridge-incompressible.md#straight-wall-lattice-calibration)
Fixed delta-SPH uses one Michel action for all three 2D geometries and
reports reactions from the wall accelerations applied at each stage.
Native remains semi-legacy. The remaining geometry, native, VJP and JVP
order is in the plan.
[Frontend](../docs/fluxbridge-frontend.md) · [Foundation](FLUXBRIDGE_FOUNDATION_PLAN.md) · [2D closeout queue and restart points](plan-fluxbridge-2d-closeout.md) · [Current CPU/CUDA operator replay](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-2d-closeout-replay-20261127/README.md)

## Current triangle operations

- Ordinary fields and materials cover P0–P3 controls and products through degree
  nine. Low-order Wendland requests, live constant fields and constant point
  materials use local analytic evaluation. Original material controls are the
  default. Retaining weights for repeated loads requires `transpose=True`. Bounded
  raw/value evaluation, grouped differential reductions and resident/streamed
  device execution have separate storage contracts.
  The ordinary P0 triangle Hessian trace is checked for all four kernels.
  Cubic Hessian-only requests reduce directly without retained pair values.
  [Laplacian checks and costs](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md) · [Fields](../docs/fluxbridge-fields.md) · [Material actions](../docs/fluxbridge-direct-material.md) · [Allocator and precision checks](../docs/fluxbridge-execution.md)
- All four kernels cover W⁵ P0 values, gradients, Hessians and linear scalar
  weights. Sun/Michel shifting uses the unweighted gradient for C2/C4/C6.
  All four kernels cover raw W⁵ weights through degree nine in FP32 and FP64.
  Bound field/load ceilings are nine for C2/cubic, eight/seven for C4
  (FP32/FP64) and six for C6. Fixed C2 delta-SPH Laplacian and Morris mirror walls accept
  triangle meshes with authored exterior sides and reduce shifting and viscosity
  without per-pair numerical storage. [Matched square](../docs/fluxbridge-delta-simulation.md#fixed-triangle-mesh-in-delta-sph)
  [Powered-term baseline](../docs/fluxbridge-cost-stability.md#fifth-power-term-extension) · [First moments](../docs/derivations/fluxbridge-power5-first-moments.md)
- With constant skeleton velocity, point materials integrate distributed world
  torque for P0–P3 resistance and all four kernels on resident and streamed
  triangles, including moving frames and spanning periodic source tiles.
  Supplied-affine work requires a position-reproducing P1–P3 test basis.
  [Body-load API and cost](../docs/fluxbridge-direct-material.md)
- Rigid coupling uses physical pressure and viscosity loads. A connected square
  under off-centre loading is the accuracy fixture for this coupling. The
  disconnected array of 16,384 patches remains a throughput and cancellation
  diagnostic. Its 12 recorded pressure torque exceedances do not block compact
  obstacle coupling. The combined-acceleration discrepancy remains visible.
  [Square and distributed results](../docs/fluxbridge-consumer-baseline.md#compact-square-rigid-coupling)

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
  [Polygon contracts and timings](../docs/derivations/fluxbridge-polygon-domain.md) · [Clipped-square repair](../docs/derivations/fluxbridge-alpha-viscosity.md)
- Resolved discs support ordinary P0–P3 fields and loads on all four kernels,
  including compact periodic images. Nonperiodic constant PSD resistance supports
  cubic skeletons and point or affine fluid reconstruction. All four kernels support
  Cartesian Morris and projected viscosity moments for 0.125 ≤ R/h ≤ 16.
  The dense small-disc FP32 C2 load passes its original regression. Compact
  periodic constant point materials now pass force, power, compact A/b and source-tile
  torque on all four kernels. [Periodic material checks](../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-constant-material-parity-20261126/README.md)
  [Disc fields](../../warpSPHDevelopment/curvatureBoundaries/results/disc-compact-periodic-cubic-fields-20261125/README.md) · [Viscosity](../../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-viscosity-parity-20261125/README.md) · [Registered fixed-circle impact](../../warpSPHDevelopment/curvatureBoundaries/results/disc-registered-impact-20261126/README.md)
- The registered C2 delta-SPH `periodicChannel` runs with canonical plates,
  Michel shifting and separate pressure/viscous plate loads by default. Its
  2,500-step momentum balance closes to 0.0133% on CPU and CUDA. The published
  projected profiles used the former plate calibration. The current public wall
  calibration still leaves the velocity projection startup gates open.
  [Delta channel](../docs/fluxbridge-delta-simulation.md#fixed-streamwise-periodic-channel) · [Projection and startup controls](../docs/fluxbridge-incompressible.md#streamwise-periodic-channel)
- **Compact moving C2 triangle, polygon and disc bodies share the same
  FluxBridge preparation in delta-SPH, IISPH and all three DFSPH variants.**
  The projection reuses sparse body/query gradient and torque coefficients.
  Accepted steps publish separate pressure and viscous reactions. The moving
  path uses each body's authored geometry and a shared adjacency. For one
  nonperiodic circular cavity the same interface supports occupied exterior
  terms and contained compact bodies. Short circular starts are steady for
  delta-SPH and DFSPH-Shift. IISPH and the other two DFSPH variants show a
  large density-correction transient. Fixed projected reaction remains open.
  [Scope and checks](plan-fluxbridge-2d-closeout.md#moving-wall-model-in-warpsph)
- The registered fixed-disc and square wakes use a standard streamwise
  Dirichlet buffer and ordinary transverse periodicity. At 5% blockage both
  CUDA FP32 runs reached $tU/D=160$ with upstream speed near $0.999U$
  and no sampled crossings. The fixed-wake cases are accepted for this
  closeout. The open-outlet drag comparison remains documented.
  [Wake setup and historical comparisons](../docs/fluxbridge-delta-simulation.md#fixed-periodic-obstacles)
  The rolling C2 tank
  passes the first gravity reversal with zero crossings and a 423 Pa probe peak.
  The archived Morris Stokes disc result of K=26.970 used the retired
  pressure-consistency option and a separate load calculation.
  [Matched Stokes study](../../warpSPHDevelopment/curvatureBoundaries/results/matched-stokes-disc-20261126/README.md)
  [Cases, physical limits and evidence](plan-fluxbridge-2d-closeout.md#active-closeout--27-november-2026)
- Fixed C2 polygon walls run delta+ and Sun-2017. The historical IISPH and
  DFSPH dam-break results used relocated tank walls. Morris and projected
  viscosity, both no-slip laws and the guarded Morris complement have separate
  coverage. Compare dam-break
  aggregates; particlewise drift is diagnostic. Remaining wall crossings,
  periodic predictor transport and whole-solver execution limits are in the
  solver contracts. [Delta+/Sun](../docs/fluxbridge-delta-simulation.md) · [IISPH/DFSPH](../docs/fluxbridge-incompressible.md)
- ACSPH packages 1 (contact) and 2 (Michel shifting) are closed. Package 3
  remains open for conservative and wall-only pressure policies, contact
  active sets and matched cost. On CUDA FP32 the 16,471-particle contact preset
  finished one second at 0.0625 ms with zero caps and peak CFL 0.162.
  Local equation defects and a 0.187-spacing maximum crossing remain measured.
  [Trajectory and local checks](../../warpSPHDevelopment/curvatureBoundaries/results/ac-contact-timestep-20261127/README.md)
  [ACSPH plan](plan-fluxbridge-acsph.md) · [Pressure and impact results](../docs/fluxbridge-acsph-pressure.md)

Use spaced workloads with the Core particle hash for search comparisons. CPU
Warp costs are reported separately; multicore tuning is deferred to native.
Hardware counters for executed spills and occupancy remain unavailable. The
removed provider/Scene backend stays outside installed discovery. Exact source
snapshots, test receipts and experiment history belong in the external archive.
[Search costs](../docs/fluxbridge-search-cost.md) · [Retirement](../docs/fluxbridge-frontend.md#removed-consumer-routes) · [Evidence policy](../docs/validation.md)
