# Closeout of the 2D Warp primal sweep

Close a geometry row when it delivers the same public operation as the reference
geometry or the output requested by an existing solver. Identify the entry point,
physical law, units, applicable input domain and polynomial degree before extending it.
Compare raw moments, field evaluations and physical coefficient loads separately.
Apply FP32/FP64 accuracy budgets against an independent reference for the
authored geometry. A triangulated square and its directed outline admit a direct
comparison at identical query and field inputs. For an inscribed polygon and a
disc, report mesh refinement separately from each evaluator's numerical error.
For evolving flows use penetration against each run's own wall, stability and
aggregate momentum, energy and density. Particle positions are diagnostics.
A higher raw degree on one geometry does not set the field or load target on another.
Defer polygon field derivatives on degree-four and higher polynomials until a
real simulation uses the cubic field.
The [primal matrix](../docs/fluxbridge-primal-matrix.md) defines units and laws, the
[analytic plan](plan-fluxbridge-analytic.md#order-and-phase-gates) defines the full
geometry milestones, and the [solver plan](plan-fluxbridge-acsph.md#implementation-packages)
owns ACSPH.

## Active closeout · 27 November 2026

### warpSPH cleanup and missing integration

Complete the following in order for the existing 2D Warp primal consumers.
ACSPH remains in its own development plan. Keep `cylinderWake`, `stokesArray`
and the other existing cases. Keep the wake's standard Dirichlet freestream
buffer. Preserve separate physical pressure and viscous loads.

1. **Use FluxBridge for straight-wall startup calibration.** Keep the
   discrete-to-continuous rest-row correction. The projected dam-break and
   periodic channel now use one initialization routine and the public
   `Geometry`, `DeviceSearch` and `Evaluator` occupancy request. Preserve the
   authored sampling geometry and record the effective analytic coordinates.
   The private half-plane call in warpSPH, manual `analyticWallOffset` knobs
   and channel's 32 zero-jitter pre-relaxation passes are removed. The
   public circular-exterior operation and its independent initialization
   results are covered in item 2.

   The channel startup gate is deferred while the common interface is migrated.
   At Nx16 and dt=0.0001, calibration brings
   the first channel row to rest density. The second row still has 0.487%
   compression. IISPH, DFSPH and DFSPH-Predictor reach 12.53–12.84 m/s transverse
   speed on the first step. DFSPH-Shift corrects positions and has negligible
   transverse speed. The matched CUDA FP32 dam-break reached one second in all
   four projections. Its effective-wall penetration was below 0.1 particle
   spacings in the two runs with crossings.
   [Calibration and startup checks](../docs/fluxbridge-incompressible.md#straight-wall-lattice-calibration)
   [Dam-break replay](../../warpSPHDevelopment/curvatureBoundaries/results/public-wall-dam-replay-20261127/README.md)
2. **Use shared FluxBridge actions for moving bodies and fixed reactions.**
   Moving walls use `Evaluator.prepare_framed_bodies_device` for authored
   triangle areas, directed polygon borders and discs. One Core grid and one
   reusable adjacency serve all body frames. Occupancy, gradient, covariance,
   and sector outputs combine in world coordinates. Contact supplies the owner
   and source image. The pressure rate, transpose and diagonal reuse sparse
   gradient and torque coefficients through each solve. Delta-SPH applies
   its own pressure and continuity equations to FluxBridge's source-resolved
   affine and constant terms. Moving Morris applies the nearest-owner law to
   aggregate occupancy and three selected profile terms. The support test
   uses signed contact distance, and the solver applies the reaction of the
   same fluid acceleration. The reusable window holds at most 4,096 rows with
   six scalars for delta-SPH or four for projection. Pressure equations,
   inverse mass and inertia, viscosity policy, integration and load application
   remain in warpSPH.

   The moving path no longer stitches triangle meshes in world space. The
   remaining fixed projected reaction work replaces the channel's load-only
   reconstruction with the contributions used by its pressure update.
   Standalone older tests and benchmarks still use `BoundaryActions`.
   [Framed batch contract](../docs/fluxbridge-frames.md#compact-framed-body-groups)
   [Mixed-body solver checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-mixed-moving-bodies-20261127/README.md)
   [Independent term accuracy](../../warpSPHDevelopment/curvatureBoundaries/results/framed-polygon-disc-terms-20261127/README.md)

   `Geometry.discs(..., solid='outside')` now supplies the exterior of one
   nonperiodic circular cavity through the same ordinary, profile, contact,
   field and material actions. The C2 group allows compact solids contained
   within that cavity and checks containment on pose updates. Fixed and
   contained-body delta-SPH and DFSPH-Shift pass the short general cavity
   startup. On the same sampled cavity, IISPH, DFSPH and DFSPH-Predictor
   exhibit a large startup pressure correction. The original Cartesian SDF
   clip is a diagnostic and does not qualify curved-wall startup. The fixed
   IISPH replay also raised the same alarm with the existing circular sampler,
   using either matched constant support or the sampler's native supports.
   The latter reaches the first pressure iteration cap. The input contract
   covers one nonperiodic enclosure.
   [Circular exterior checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-circular-exterior-20261128/README.md)
   [Startup and sampling checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-circular-startup-20261128/README.md)
3. **Consolidate the Morris calculation and account for the blend.** Replace
   the periodic `n_h=4` table and older C2 NumPy/CPU Torch path with a shared
   discrete lattice calculation in the selected kernel, spacing and precision.
   The fixed and moving no-slip paths both blend geometric and discrete moments
   using hard-coded coverage thresholds. Identify where that blend changes the
   force, state the validity rule, and check straight walls, corners and
   multiple contacts. The moving path currently credits the nearest body with
   the viscous reaction. Establish how the model attributes each contribution
   when several bodies are in support. Changes to the physical model require
   explicit agreement.

| Area | Present implementation | Missing implementation |
|---|---|---|
| Moving 2D bodies | Compact C2 triangle areas with authored exterior sides, directed polygons and discs with Morris no-slip. The checks cover mixed compact periodic bodies and nonperiodic bodies contained in a circular enclosure. | Rotating mirror walls, moving bodies spanning periodic cuts, noncircular exterior body groups, and moving-wall actions with C4, C6 and cubic spline. |
| Moving pressure and integration | Self pressure through eager IISPH and three DFSPH variants on those geometries, plus the explicit delta-SPH integration stages. | Moving contact-Shepard and band pressure, imposed projection body-force pressure continuation, and external shifting. The coupled RHS rejects integrators outside the explicit Runge–Kutta and supported Euler paths. Moving whole-step CUDA graph execution is disabled. |
| Fixed walls | Delta-SPH uses fixed disc obstacles, nonperiodic circular cavities and compact periodic obstacles. DFSPH-Shift has a short circular cavity check. Projected periodic support covers spanning plates under the documented closure and geometry limits. | Projected startup for a filled circular cavity outside the qualified DFSPH-Shift runs; projection for fixed solid disc obstacles and compact periodic obstacles; implicit shifting and viscous wall-pressure continuation. |

Close this work through existing warpSPH simulations. Change kernel, solver
or geometry in applicable cases through the same frontend and keep the physical
wall law and authored geometry. Check equal domains directly, such as a
triangulated square and its directed outline. Check discs against their own
geometry reference. Compare reported load components to the contributions
actually applied at each physical stage. Record each missing combination or
explicitly agreed deferral in the support inventory before calling the
closeout complete.

### Shared fixed-wall solver path

The shared wall evaluates the configured C2, C4, C6 or cubic spline kernel.
The short delta-SPH checks cover dam-break, disc impact, periodic plates and
resolved wakes. The historical matched nonperiodic dam-break startup covered
IISPH and all three DFSPH variants with contact Shepard pressure and geometric
viscosity. Projected startup still has an open gate with the public wall calibration.
With shifting disabled the wall leaves fifth-power gradients out of the
request. Higher-kernel disc shifting still requires radius at least the
support radius. Periodic Morris mirror viscosity uses the selected kernel's
`n_h=4` square-lattice factor. Automatic no-slip moment calibration and
moving-body pressure coupling retain their narrower C2 scope.
[Matched runs and verification](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-shared-solver-kernels-20261127/README.md)

Fixed-wall Michel shifting uses the shared support search for triangles,
directed polygons and discs. The registered channel, wake and tank use this
path directly. The fixed delta-SPH reactions use the applied wall accelerations,
including reused viscous rates when diffusion is frozen across stages.
[Michel and applied wall loads](../docs/fluxbridge-delta-simulation.md#fixed-periodic-obstacles)
[Regression and performance evidence](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-shared-walls-20261127/README.md)

| Stream | Closed in the published domain | Next check for the same operation |
|---|---|---|
| A1 triangles | Raw W⁵ through degree nine for all four kernels in both precisions. Bound fields and loads reach C2/cubic degree nine, C4 eight in FP32 and seven in FP64, and C6 six. Fixed C2 delta-SPH accepts a triangle mesh with labelled exterior sides for Laplacian and physical Morris mirror viscosity. Both encodings of the same square pass the solver checks. [Powered terms](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md) · [Solver scope](../docs/fluxbridge-delta-simulation.md#fixed-triangle-mesh-in-delta-sph) | Closed for the fixed mirror wall, including the 15-column Morris and shifting request in FP32/FP64 on CPU/CUDA. |
| A2 polygons | Fixed and periodic first-weight W⁵ jets and XY moments pass on all four kernels. Periodic constant and compact occupied affine fields cover all four, and C2 fields reach cubic degree. All four kernels return periodic constant point-material force, work, A/b and source-tile torque. C2 periodic viscosity and shifting bundles retain zero numeric edge storage. The C6 FP32 clipped-square viscosity repair passes both independent area checks. [Fields and materials](../docs/derivations/fluxbridge-polygon-domain.md) · [Viscosity rates](../docs/derivations/fluxbridge-polygon-domain.md#periodic-c2-viscosity) · [C6 endpoint repair](../docs/derivations/fluxbridge-alpha-viscosity.md) | [Periodic constant materials closed](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-c6-cubic-material-20261126/README.md). The six compact periodic P2/P3 derivative combinations on C4, C6 and cubic have no identified production warpSPH caller. Revisit them when a case requests spatially varying quadratic or cubic wall fields. |
| A3 discs | For all four kernels, resolved discs support ordinary fields through degree three with physical loads, compact periodic fields, and nonperiodic constant-resistance materials through cubic skeleton velocity. Morris and projected Cartesian moments cover 0.125 ≤ R/h ≤ 16. The 128-site C2 affine load passes its original FP32 check. Compact periodic constant point materials return force, power, A/b and source-tile torque on all four kernels. [Material accuracy and cost](../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-constant-material-parity-20261126/README.md) [Fields](../../warpSPHDevelopment/curvatureBoundaries/results/disc-compact-periodic-cubic-fields-20261125/README.md) · [Dense load](../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-small-affine-hessian-20261125/repaired/README.md) | The registered warpSPH impact case accepts a fixed disc and both free-slip viscosity options. [Case and runnable input](../../warpSPHDevelopment/curvatureBoundaries/results/disc-registered-impact-20261126/README.md) |

| Existing warpSPH case | Qualified use | Remaining physical question |
|---|---|---|
| `impact` | Fixed C2 delta-SPH disc with artificial or physical Morris mirror viscosity. | Moving-body coupling has a separate work/torque contract. |
| `cylinderWake` | Fixed disc and square with separate reactions and a standard streamwise Dirichlet buffer. At 5% blockage both CUDA FP32 wakes reached $tU/D=160$ with mean upstream speed near $0.999U$ and no crossings at the 100-step sampling interval. Accepted for current fixed-wake use. | The periodic return and the open-outlet literature use different flow conditions. Keep the measured drag difference visible as validation evidence without reopening the wake for this closeout. [Wake setup and evidence](../docs/fluxbridge-delta-simulation.md#fixed-periodic-obstacles) |
| `stokesArray` | The fixed mirror wall reports the separate applied pressure and viscous reactions. | The earlier steady K=26.970 run used the retired pressure-consistency option. [Archived comparison](../../warpSPHDevelopment/curvatureBoundaries/results/matched-stokes-disc-20261126/README.md) |
| `sloshingTank` | Fixed C2 delta-SPH, rolling directional gravity and Sensor 1 pressure in Pa. CUDA FP32 passed the first gravity reversal. | Agreement of experimental pressure peaks over a complete roll record remains a physical validation question. [Sloshing and sensor](../../warpSPHDevelopment/curvatureBoundaries/results/registered-sloshing-c2-rolling-20261126/RECEIPT.md) |
| `periodicChannel` | Default delta-SPH with physical plate loads and Michel shifting. | The published projected profiles used the former plate calibration. The shared FluxBridge correction returns the same rest-row distance and the startup gate remains open. [Delta channel](../docs/fluxbridge-delta-simulation.md#fixed-streamwise-periodic-channel) · [Pressure-solver startup and transient results](../docs/fluxbridge-incompressible.md#streamwise-periodic-channel) |

The wider 2D sweep also lists extensions to these domains. Periodic discs with a
varying skeleton velocity or an affine fluid reconstruction use additional material
moments. Small noncentric discs have operator-specific limits below R/h=1.
Spanning or exterior polygon polynomials require a continuation across the cut.
Spatially varying disc resistance and viscosity with a turning normal need an
authored material or wall law. Compact periodic triangle bodies are covered
by the moving Morris solver route below. A rotating mirror boundary and a
moving solid with authored spanning cuts have separate contracts.

Triangle material loads are closed for the planned contract. All 16 point-torque
cells, the supplied-affine basis decision and the corner-cost comparison are in
the [material contract and measurements](../docs/fluxbridge-direct-material.md).
Periodic contact geometry is closed for the compact and one-axis spanning cases.
General rigid-body coupling in warpSPH remains open. The current moving
triangle implementation and its limits are described below.
The 27 November current-source replay passes the selected public triangle,
polygon and disc operations on CPU and CUDA in FP32 and FP64. It includes
live input changes, physical loads and work, periodic contact, powered
shifting, viscosity and warmed execution. The same-square delta-SPH controls
also pass for both geometry encodings. The checked cells and source snapshot
are in the [operator replay](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-2d-closeout-replay-20261127/README.md).
The wider mathematical matrices retain their operation-specific domains.

## W. Triangle fifth-power moments

- **Power-1 — cubic linear weights.** Closed for raw, live field and physical coefficient-load calls on CPU and CUDA in both precisions. The split-knot implementation includes the outer mass in its inner trace and passes both windings, the exterior sliver and mixed bundles. The rotated C6 FP32 case at support 0.7 remains in regression. [Cubic first-moment evidence](../../warpSPHDevelopment/curvatureBoundaries/results/power5-cubic-first-moments-20261123/README.md)
- **Power-2 — weighted scalars, gradients and symmetric Hessians.** Raw derivatives through degree nine pass independent CPU and CUDA checks for all four kernels in both precisions. Both precisions admit all 1,320 raw requests. The count includes scalar, gradient and symmetric Hessian components. Bound actions require separate physical work and resource checks. [Powered derivations](../docs/derivations/fluxbridge-power5-terms.md#raw-linear-weighted-gradients) · [Complete degree-nine inventory](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-inventory-degree-nine-20261123/README.md)
- **Power-3 — public work and cost.** Bounded raw fifth-power reductions and constant-field/physical coefficient-load actions use no retained pair results or analytic workspace. Bound mixed bundles cover C2/cubic through degree nine, C4 through eight in FP32 and seven in FP64, and C6 through six. Ordinary jets can be included through cubic weights. Explicit collection has a separate storage contract. [Degree and storage inventory](../docs/fluxbridge-cost-stability.md#fifth-power-term-extension)
- **C6 FP64 constant and linear scalar resource gates.** With default CUDA PTX the pure constant scalar uses zero compiler-local bytes in prepared raw, collected, field and load actions. Prepared throughput reached 14.91 M/s on the standard mesh and 4.33 M/s on the exterior mesh. Both linear first moments also use zero compiler-local bytes for prepared raw, bound raw, caller-owned pair results, constant fields and physical loads. At 1,048,576 pairs, those five actions reach 16.58–16.71 M/s. This qualification applies to the measured pure bundles and compiler path. Explicit compiler selections and combined jet/linear bundles have their own resource measurements. [Constant weight](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p0-ptx-o2-20261124/README.md) · [Linear weights](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p1-ptx-o2-20261124/README.md)

## Moving-wall model in warpSPH

The compact moving C2 wall is shared by delta-SPH, IISPH, DFSPH,
DFSPH-Predictor and DFSPH-Shift. Supply stationary, prescribed or free
`schemeConfig.rigidBodies` with COM-centred meshes, directed polygon borders
or discs. Triangle meshes need authored exterior sides. Set
`schemeConfig.fluxbridgeDomain` to a member geometry. The bodies share one
Core grid. The existing Morris no-slip complement sends its local reaction
to the nearest wall's owner.

For each particle and body, the projection uses a planar gradient integral
and its moment about that body's centre of mass in the source image. Their
contraction with the body's velocity and spin subtracts the wall motion from
the density rate. The pressure transpose yields the force and torque.
Applying inverse mass and inertia and evaluating the same density-rate
operator includes the body's pressure response in each iteration and in the
Jacobi diagonal. Prescribed motion has zero inverse mass in the solve and
still receives a reported reaction.

IISPH applies the pressure and viscous loads through the standard integrator
update. The DFSPH compositions kick bodies alongside the fluid and use the
new body velocity in the next physical projection. They drift the same pose
used by the subsequent geometry evaluation. DFSPH-Shift uses the advanced
geometry for its auxiliary position correction, which supplies no physical
rigid impulse. The accepted step publishes separate pressure and viscous
loads. Stage evaluation leaves the previously accepted loads intact.

The verified moving projection uses self pressure, Morris complement
viscosity, and eager execution with external particle shifting disabled.
The checks use the standard relaxation factor override of 0.25. The mixed
polygon/disc fixture uses the standard projection density initialization.
IISPH uses semi-implicit Euler and the
DFSPH variants use their projected steps. Moving contact-Shepard and band
pressure, the imposed body-force pressure continuation into the solid,
other kernels, spanning bodies, noncircular exterior body groups and body
collisions are outside this contract. A circular enclosure has its own
startup results under item 2.
[Moving projection checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-moving-projections-20261127/README.md)
[Delta-SPH stage and load checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-rigid-lifecycle-20261127/README.md)

The earlier mirror-wall replay uses the velocity at the surface hit and the
particle lever for torque. At spin ω, hit p, particle q and reaction F the
work-rate difference is ω Σ (p−q)×F, measured as 0.00981945 on that square.
The mirror model still needs its own work and angular-momentum contract.
[Coupled mirror replay](../docs/fluxbridge-consumer-baseline.md#moving-periodic-hit-replay)

## P. Polygon fields, materials and wall profiles

Ordinary fixed-domain values, gradients and Hessians cover P0–P3 on all four kernels. Value coefficient loads cover P0–P3 and value products through degree nine have their own checks. Physical coefficient loads for gradients, Hessians and their bundles cover P0–P3 on all four kernels. The C6 FP32 low-degree fix uses the same conditioned boundary weights for the forward and transpose checks. The tuned quadratic CUDA kernels use zero local bytes. P4+ polygon derivatives are deferred until a simulation uses P3. [Low-degree field repair](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-c6-low-positive-trace-20261124/README.md) · [Quadratic loads](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-derivative-loads-p2-tuned-20261124/README.md)

All four kernels supply unweighted W⁵ values, gradients and symmetric Hessians on the checked fixed and periodic domains. Compact obstacles and single-axis spanning walls have separate cut, winding and work controls. Nonperiodic linear-weight W⁵ values are public. Fixed first-weight gradients and periodic first-weight scalars pass on all four kernels in both precisions. Fixed weighted Hessians pass alone and in the documented mixtures in both precisions. Periodic weighted derivatives and the documented mixtures are public for all four kernels in both precisions. [Polygon contracts](../docs/derivations/fluxbridge-polygon-domain.md) · [Periodic bundles](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-jet-20261124/README.md) · [Weighted gradients](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-gradient-c6-20261124/README.md)

Constant nonperiodic point material already returns force, power, compact resistance and distributed torque on resident and windowed queries. For varying or supplied-affine material, the caller must identify degrees of freedom that receive the reaction and reproduce position. A bare domain outline supplies no such basis. Compact occupied periodic fields use source-image coefficients. A varying polynomial on a spanning wall or in a periodic exterior still needs a continuation across the cut. Each decision can be deferred independently of fixed-wall replay.

## D. Disc scalar, geometry and consumers

- **Disc-1 — resolve the exterior C2 scalar overlap.** The private FP32 exact-pole continuation closes the original scaled and relative controls on CPU and CUDA. The 2,010 original exterior offsets, 18,045 denser offsets and 12,288 held-out FP32 cases have relative errors at most 8.964e−6 CPU and 9.075e−6 CUDA within the measured `0.125 ≤ R/h ≤ 16` range. CUDA uses no compiler-local bytes or physical precision conversions. Public C2 scalar integration is authorized now. [Disc scalar derivation and measurements](../docs/derivations/fluxbridge-disc-scalar.md#exterior-pole-continuation)
- **Disc-2 — public C2 occupancy.** `Geometry.discs(centers, radii)`, Core search and the canonical evaluator run the unframed, nonperiodic additive scalar on CPU and CUDA. The public checks include sparse discovery, enclosing discs, overlapping identities, exterior tangencies, changed radius/centre/query/support, resident and streamed replay, and warmed allocation audits. See [frontend contract](../docs/fluxbridge-frontend.md), [search receipts](../../warpSPHDevelopment/curvatureBoundaries/results/disc-core-search-20261124/README.md) and [complete-action measurements](../../warpSPHDevelopment/curvatureBoundaries/results/disc-frontend-20261124/README.md).
- **Disc-3 — consumer coverage.** On noncentric resolved discs (1 ≤ R/h ≤ 16), all four kernels support scalar and first-weight W⁵ values, gradients and Hessians, the XY W⁵ value, and ordinary P0–P3 fields with physical coefficient loads. A nonperiodic constant PSD resistance tensor can use a P0–P3 skeleton with point or supplied-affine fluid input. Compact periodic discs support contact in the particle’s original image, sector area, field loads and constant point material on all four kernels. The fixed C2 impact includes the physical Morris mirror force. Smaller-disc field and powered domains depend on the operation. [Powered terms](../../warpSPHDevelopment/curvatureBoundaries/results/disc-c6-fp32-powered-first-hessian-20261125/README.md) · [Materials](../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-skeleton-material-parity-20261125/README.md) · [Cartesian viscosity](../../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-viscosity-parity-20261125/README.md) · [Fixed-circle impact](../docs/fluxbridge-delta-simulation.md#fixed-circular-obstacle-with-a-free-surface)

## Integration and solver disposition

At **A1**, replay the public ordinary kernel, profile, field, point/affine material, physical transpose, sector, contact and body-load rows in the [A0 matrix](../docs/fluxbridge-primal-matrix.md#mathematical-requests). The C6/cubic raw Laplacian replay covers both diagonal Hessian components, the floor sign, clipping, exterior and practical thin triangles. The solver mirror-viscosity replay covers C2/C4/C6. Preserve these checks alongside changed geometry/fields and the remaining profile and material rows. [Laplacian implementation and costs](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md) At **A2**, repeat applicable rows on matched polygon domains, then on holes/complements and periodic walls. At **A3**, repeat them on implicit discs. Record each cell as qualified, failing with a reproducer, waiting on a named prerequisite, or outside a stated physical contract. Required failures keep the respective geometry milestone open. Boundary-independent solver problems keep a solver row open and do not invalidate a qualified integral.

In warpSPH, replay the previously supported fixed-wall delta+, Sun-2017, IISPH and three DFSPH variants on matched branches/initial states. Compare hydrostatic balance, density, energy, momentum, penetration depth/count, timestep/CFL and iteration caps as applicable. Start with a stationary straight wall and the connected square before the impact runs. Use aggregate dam-break/sloshing comparisons and retain particlewise divergence as diagnostic. Strict containment, periodic predictor/transport, moving no-slip assembly and whole-step execution each need their own result. A stable narrowing of the wall gap is an accepted visual observation. Preserve actual crossings and solver-specific stability limits in the report. [Fixed-wall comparisons](../docs/fluxbridge-incompressible.md) · [Delta+ and Sun](../docs/fluxbridge-delta-simulation.md)

ACSPH keeps its existing owner and order. Packages 1–2 are closed in their published domain. The higher-resolution package 3 contact case now clears the cap and advective CFL checks over the full one-second impact. Its local momentum defects and crossings, the saved conservative and wall-only pressure failures, and matched cost still govern package 3 qualification. Use a pressure component as a standalone solver only when its model defines one. Continue through AC-2, AC-4 and JST (4–6), surface/normal/volume choices and general kernels/tanks (7–8), periodic and moving walls (9–10), then equation variants and reusable graph execution (11–12). [Impact receipt](../../warpSPHDevelopment/curvatureBoundaries/results/ac-contact-timestep-20261127/README.md) · [ACSPH gates](plan-fluxbridge-acsph.md#implementation-packages)

## Execution, closure and restart

1. **Keep the next item executable.** The stream owner starts at its first open row, runs the smallest failing or missing physical case, then continues through the row and on to its successor. After a helper passes or a benchmark finishes, continue to the public action. Monitor compilation and resume from the active case across sessions. At interruption replace the current handoff pointer with the row ID, last verified public call/source, first remaining failing input or missing output, and the next test or driver invocation. Failed attempts and detailed history go in the external archive.
2. **Apply the common gates to every new public action.** Start with clipped FP32, then exterior, knots, containment and the relevant practical geometry on CPU and CUDA. Use independent refined oracles and the published scaled budgets (1e−5 FP32, 1e−10 FP64), plus the existing signal-relative and physical gates where applicable. Consolidate FP64 after resolving FP32 outliers. Check units, symmetries, work/signs, changed inputs, empty/poisoned results, invalidation and warmed reuse. Exercise the complete canonical call in the chosen precision with host numerical work, transfers, implicit synchronizations and warmed allocations blocked. Keep production profile preparation and integration analytic and in ordinary selected precision. Exclude paired arithmetic, NumPy/SciPy, host assembly, material readback and legacy dispatch throughout that path. Numerical reference integration stays outside runtime.
3. **Measure the working consumer.** Use a single early sanity check to catch pathological work, then time the stable action on matched live interactions. Separate preparation/hash/search, integration, translation/contraction and reduction, launch count, and complete time. Show CPU and CUDA FP32/FP64, batch scaling, actual query and live-pair counts, global storage and incremental output bytes, registers/local bytes and measured allocator peaks. Report unavailable hardware counters. Use interaction-local recomputation and existing bounded buffers. Extend these operations without new default per-pair scratch or precomputed coefficient packs. For search, reuse the Core hash and test both a few long elements against many particles and many short elements. Record cell visits, candidates, live interactions and the winding cost. On the 2,048² polygon square, the x derivative reached 146.3 M live edge pairs/s FP32 prepared and 9.73 M/s with search. This gives a matched control for any search change. Flag sub-million rates with the measured cause. Warp CPU multicore tuning waits for native. Keep the device's 1/64 scalar FP64 peak in compute-bound comparisons.
4. **Close the implementation and evidence together.** When a row passes, land its public guard/dispatch, focused regression, source-pinned receipt and updated operator-matrix entry together. Maintain a parameterized coverage check beside the existing public tests. Each qualified cell runs the public action and an independent assertion. Each intentional exclusion checks the documented rejection and reason. Required open cells stay visible in the matrix with their next case, including skipped combinations. Compare the test inventory with dispatch when expanding a guard. Replace superseded status in this queue and the handoff. Preserve verified subcells when a later cell fails. Reopen a qualified cell only with a reproducible regression in its declared domain or a change to the contract/source that invalidates its evidence. Keep changed physical requirements as new, explicitly scoped work. A dependency blocks only its consumers. Keep the other streams running. Escalate only a real change of physics/API ownership, an irrecoverable external dependency or conflicting acceptance requirements.
5. **Carry forward settled decisions.** F1–F6 stay closed in their published triangle domain. Apply their guards to extensions. Keep the connected square as the coupling gate and the 16,384 disconnected patches as a cancellation diagnostic. Keep actual measured limitations beside their rows. Native, AD, CPU multicore tuning, small-batch launch tuning and unavailable hardware counters have their existing dispositions. Neither an excluded model nor a diagnostic becomes accepted support or an unassigned recurring blocker.
