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
The [primal matrix](fluxbridge-primal-matrix.md) defines units and laws, the
[analytic plan](plan-fluxbridge-analytic.md#order-and-phase-gates) defines the full
geometry milestones, and the [solver plan](plan-fluxbridge-acsph.md#implementation-packages)
owns ACSPH.

## Active closeout · 27 November 2026

| Stream | Closed in the published domain | Next check for the same operation |
|---|---|---|
| A1 triangles | Raw W⁵ through degree nine for all four kernels in both precisions. Bound fields and loads reach C2/cubic degree nine, C4 eight in FP32 and seven in FP64, and C6 six. Fixed C2 delta-SPH accepts a triangle mesh with labelled exterior sides for Laplacian and physical Morris mirror viscosity. Both encodings of the same square pass the solver checks. [Powered terms](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md) · [Solver scope](fluxbridge-delta-simulation.md#fixed-triangle-mesh-in-delta-sph) | Closed for the fixed mirror wall, including the 15-column Morris and shifting request in FP32/FP64 on CPU/CUDA. |
| A2 polygons | Fixed and periodic first-weight W⁵ jets and XY moments pass on all four kernels. Periodic constant and compact occupied affine fields cover all four, and C2 fields reach cubic degree. All four kernels return periodic constant point-material force, work, A/b and source-tile torque. C2 periodic viscosity and shifting bundles retain zero numeric edge storage. The C6 FP32 clipped-square viscosity repair passes both independent area checks. [Fields and materials](derivations/fluxbridge-polygon-domain.md) · [Viscosity rates](derivations/fluxbridge-polygon-domain.md#periodic-c2-viscosity) · [C6 endpoint repair](derivations/fluxbridge-alpha-viscosity.md) | [Periodic constant materials closed](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-c6-cubic-material-20261126/README.md). The six compact periodic P2/P3 derivative combinations on C4, C6 and cubic have no identified production warpSPH caller. Revisit them when a case requests spatially varying quadratic or cubic wall fields. |
| A3 discs | For all four kernels, resolved discs support ordinary fields through degree three with physical loads, compact periodic fields, and nonperiodic constant-resistance materials through cubic skeleton velocity. Morris and projected Cartesian moments cover 0.125 ≤ R/h ≤ 16. The 128-site C2 affine load passes its original FP32 check. Compact periodic constant point materials return force, power, A/b and source-tile torque on all four kernels. [Material accuracy and cost](../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-constant-material-parity-20261126/README.md) [Fields](../../warpSPHDevelopment/curvatureBoundaries/results/disc-compact-periodic-cubic-fields-20261125/README.md) · [Dense load](../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-small-affine-hessian-20261125/repaired/README.md) | The registered warpSPH impact case accepts a fixed disc and both free-slip viscosity options. [Case and runnable input](../../warpSPHDevelopment/curvatureBoundaries/results/disc-registered-impact-20261126/README.md) |

| Existing warpSPH case | Qualified use | Remaining physical question |
|---|---|---|
| `impact` | Fixed C2 delta-SPH disc with artificial or physical Morris mirror viscosity. | Moving-body coupling has a separate work/torque contract. |
| `cylinderWake` | Fixed disc and square with separate reactions and a standard streamwise Dirichlet buffer. At 5% blockage both CUDA FP32 wakes reached $tU/D=160$ with mean upstream speed near $0.999U$ and no crossings at the 100-step sampling interval. Accepted for current fixed-wake use. | The periodic return and the open-outlet literature use different flow conditions. Keep the measured drag difference visible as validation evidence without reopening the wake for this closeout. [Wake setup and evidence](fluxbridge-delta-simulation.md#fixed-periodic-obstacles) |
| `stokesArray` | The registered pressure-consistent Morris disc ran to t=40 at n=48 with the explicit historical half-spacing cut. Mirror gives K=26.970 against 26.490 and a 0.198% momentum residual. | The fixed-frame complement comparison is archived as a separate warpSPH wall-model experiment. [Matched steady comparison](../../warpSPHDevelopment/curvatureBoundaries/results/matched-stokes-disc-20261126/README.md) |
| `sloshingTank` | Fixed C2 delta-SPH, rolling directional gravity and Sensor 1 pressure in Pa. CUDA FP32 passed the first gravity reversal. | Agreement of experimental pressure peaks over a complete roll record remains a physical validation question. [Sloshing and sensor](../../warpSPHDevelopment/curvatureBoundaries/results/registered-sloshing-c2-rolling-20261126/RECEIPT.md) |
| `periodicChannel` | Default delta-SPH with physical plate loads and Michel shifting. DFSPH, DFSPH-Predictor, DFSPH-Shift and IISPH run the calibrated C2 no-slip plates with the published transient profile checks. | All four projection schemes report separate pressure and viscous plate reactions. [Delta channel](fluxbridge-delta-simulation.md#fixed-streamwise-periodic-channel) · [Pressure-solver startup and transient results](fluxbridge-incompressible.md#streamwise-periodic-channel) |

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
the [material contract and measurements](fluxbridge-direct-material.md).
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
- **Power-2 — weighted scalars, gradients and symmetric Hessians.** Raw derivatives through degree nine pass independent CPU and CUDA checks for all four kernels in both precisions. Both precisions admit all 1,320 raw requests. The count includes scalar, gradient and symmetric Hessian components. Bound actions require separate physical work and resource checks. [Powered derivations](derivations/fluxbridge-power5-terms.md#raw-linear-weighted-gradients) · [Complete degree-nine inventory](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-inventory-degree-nine-20261123/README.md)
- **Power-3 — public work and cost.** Bounded raw fifth-power reductions and constant-field/physical coefficient-load actions use no retained pair results or analytic workspace. Bound mixed bundles cover C2/cubic through degree nine, C4 through eight in FP32 and seven in FP64, and C6 through six. Ordinary jets can be included through cubic weights. Explicit collection has a separate storage contract. [Degree and storage inventory](fluxbridge-cost-stability.md#fifth-power-term-extension)
- **C6 FP64 constant and linear scalar resource gates.** With default CUDA PTX the pure constant scalar uses zero compiler-local bytes in prepared raw, collected, field and load actions. Prepared throughput reached 14.91 M/s on the standard mesh and 4.33 M/s on the exterior mesh. Both linear first moments also use zero compiler-local bytes for prepared raw, bound raw, caller-owned pair results, constant fields and physical loads. At 1,048,576 pairs, those five actions reach 16.58–16.71 M/s. This qualification applies to the measured pure bundles and compiler path. Explicit compiler selections and combined jet/linear bundles have their own resource measurements. [Constant weight](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p0-ptx-o2-20261124/README.md) · [Linear weights](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p1-ptx-o2-20261124/README.md)

## Moving-wall model in warpSPH

**Shared solver coupling is open.** Delta-SPH generates rigid rates and
accumulates accepted loads in its weakly compressible stage code. DFSPH,
DFSPH-Predictor, DFSPH-Shift and IISPH have a separate fixed-plate load
diagnostic. Their projections lack moving-wall velocity and feedback to
rigid motion. The analytic force and torque operations are reusable.

The C2 delta-SPH RHS takes stationary, prescribed or freely moving
`schemeConfig.rigidBodies` with COM-centred triangle meshes and authored
exterior sides. Set `schemeConfig.fluxbridgeDomain` to a member's geometry
to enable the wall consumer. All body meshes enter one Core search. Each
explicit Runge–Kutta stage uses its own body poses and fluid state. Pressure
and moving continuity include each overlapping solid. The existing Morris
no-slip complement uses the nearest wall and fluid neighbor list, and its
reaction goes to that wall's owner. Each torque uses the same source-image
lever as its force, including when a compact body crosses a periodic seam.
The accepted step reports separate pressure and viscous wrenches with the
integrator's weights. The existing fluid no-penetration correction uses
velocity relative to the selected moving wall. It is a fluid stabilization
step and supplies no separate body contact impulse.

Forward Euler, midpoint RK2 and RK4 pass CPU and CUDA checks in FP32 and FP64, with
overlapping supports, distinct meshes and two independently moving bodies.
The CUDA midpoint trajectories cover 160 steps, including a seam crossing.
Execution is eager and shifting is disabled. The implementation explicitly
requires an explicit Runge–Kutta integrator, which excludes symplectic Euler.
Moving discs, directed polygons and triangle bodies with spanning periodic
cuts are outside this solver path. Body–body collisions are unimplemented.
[Stage, work and trajectory checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-rigid-body-set-20261127/README.md)

Shared coupling requires the same stage pose, per-body reaction accumulator
and accepted body update in delta-SPH, the DFSPH variants and IISPH. Check
explicit Runge–Kutta and symplectic Euler with independently moving bodies
and a periodic seam crossing. Check force, torque and work on both sides
of the coupling, including feedback to the body in the pressure projections.

The earlier mirror-wall replay uses the velocity at the surface hit and the
particle lever for torque. At spin ω, hit p, particle q and reaction F the
work-rate difference is ω Σ (p−q)×F, measured as 0.00981945 on that square.
The mirror model still needs its own work and angular-momentum contract.
[Coupled mirror replay](fluxbridge-consumer-baseline.md#moving-periodic-hit-replay)

## P. Polygon fields, materials and wall profiles

Ordinary fixed-domain values, gradients and Hessians cover P0–P3 on all four kernels. Value coefficient loads cover P0–P3 and value products through degree nine have their own checks. Physical coefficient loads for gradients, Hessians and their bundles cover P0–P3 on all four kernels. The C6 FP32 low-degree fix uses the same conditioned boundary weights for the forward and transpose checks. The tuned quadratic CUDA kernels use zero local bytes. P4+ polygon derivatives are deferred until a simulation uses P3. [Low-degree field repair](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-c6-low-positive-trace-20261124/README.md) · [Quadratic loads](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-derivative-loads-p2-tuned-20261124/README.md)

All four kernels supply unweighted W⁵ values, gradients and symmetric Hessians on the checked fixed and periodic domains. Compact obstacles and single-axis spanning walls have separate cut, winding and work controls. Nonperiodic linear-weight W⁵ values are public. Fixed first-weight gradients and periodic first-weight scalars pass on all four kernels in both precisions. Fixed weighted Hessians pass alone and in the documented mixtures in both precisions. Periodic weighted derivatives and the documented mixtures are public for all four kernels in both precisions. [Polygon contracts](derivations/fluxbridge-polygon-domain.md) · [Periodic bundles](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-jet-20261124/README.md) · [Weighted gradients](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-gradient-c6-20261124/README.md)

Constant nonperiodic point material already returns force, power, compact resistance and distributed torque on resident and windowed queries. For varying or supplied-affine material, the caller must identify degrees of freedom that receive the reaction and reproduce position. A bare domain outline supplies no such basis. Compact occupied periodic fields use source-image coefficients. A varying polynomial on a spanning wall or in a periodic exterior still needs a continuation across the cut. Each decision can be deferred independently of fixed-wall replay.

## D. Disc scalar, geometry and consumers

- **Disc-1 — resolve the exterior C2 scalar overlap.** The private FP32 exact-pole continuation closes the original scaled and relative controls on CPU and CUDA. The 2,010 original exterior offsets, 18,045 denser offsets and 12,288 held-out FP32 cases have relative errors at most 8.964e−6 CPU and 9.075e−6 CUDA within the measured `0.125 ≤ R/h ≤ 16` range. CUDA uses no compiler-local bytes or physical precision conversions. Public C2 scalar integration is authorized now. [Disc scalar derivation and measurements](derivations/fluxbridge-disc-scalar.md#exterior-pole-continuation)
- **Disc-2 — public C2 occupancy.** `Geometry.discs(centers, radii)`, Core search and the canonical evaluator run the unframed, nonperiodic additive scalar on CPU and CUDA. The public checks include sparse discovery, enclosing discs, overlapping identities, exterior tangencies, changed radius/centre/query/support, resident and streamed replay, and warmed allocation audits. See [frontend contract](fluxbridge-frontend.md), [search receipts](../../warpSPHDevelopment/curvatureBoundaries/results/disc-core-search-20261124/README.md) and [complete-action measurements](../../warpSPHDevelopment/curvatureBoundaries/results/disc-frontend-20261124/README.md).
- **Disc-3 — consumer coverage.** On noncentric resolved discs (1 ≤ R/h ≤ 16), all four kernels support scalar and first-weight W⁵ values, gradients and Hessians, the XY W⁵ value, and ordinary P0–P3 fields with physical coefficient loads. A nonperiodic constant PSD resistance tensor can use a P0–P3 skeleton with point or supplied-affine fluid input. Compact periodic discs support contact in the particle’s original image, sector area, field loads and constant point material on all four kernels. The fixed C2 impact includes the physical Morris mirror force. Smaller-disc field and powered domains depend on the operation. [Powered terms](../../warpSPHDevelopment/curvatureBoundaries/results/disc-c6-fp32-powered-first-hessian-20261125/README.md) · [Materials](../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-skeleton-material-parity-20261125/README.md) · [Cartesian viscosity](../../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-viscosity-parity-20261125/README.md) · [Fixed-circle impact](fluxbridge-delta-simulation.md#fixed-circular-obstacle-with-a-free-surface)

## Integration and solver disposition

At **A1**, replay the public ordinary kernel, profile, field, point/affine material, physical transpose, sector, contact and body-load rows in the [A0 matrix](fluxbridge-primal-matrix.md#mathematical-requests). The C6/cubic raw Laplacian replay covers both diagonal Hessian components, the floor sign, clipping, exterior and practical thin triangles. The solver mirror-viscosity replay covers C2/C4/C6. Preserve these checks alongside changed geometry/fields and the remaining profile and material rows. [Laplacian implementation and costs](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md) At **A2**, repeat applicable rows on matched polygon domains, then on holes/complements and periodic walls. At **A3**, repeat them on implicit discs. Record each cell as qualified, failing with a reproducer, waiting on a named prerequisite, or outside a stated physical contract. Required failures keep the respective geometry milestone open. Boundary-independent solver problems keep a solver row open and do not invalidate a qualified integral.

In warpSPH, replay the previously supported fixed-wall delta+, Sun-2017, IISPH and three DFSPH variants on matched branches/initial states. Compare hydrostatic balance, density, energy, momentum, penetration depth/count, timestep/CFL and iteration caps as applicable. Start with a stationary straight wall and the connected square before the impact runs. Use aggregate dam-break/sloshing comparisons and retain particlewise divergence as diagnostic. Strict containment, periodic predictor/transport, moving no-slip assembly and whole-step execution each need their own result. A stable narrowing of the wall gap is an accepted visual observation. Preserve actual crossings and solver-specific stability limits in the report. [Fixed-wall comparisons](fluxbridge-incompressible.md) · [Delta+ and Sun](fluxbridge-delta-simulation.md)

ACSPH keeps its existing owner and order. Packages 1–2 are closed in their published domain. The higher-resolution package 3 contact case now clears the cap and advective CFL checks over the full one-second impact. Its local momentum defects and crossings, the saved conservative and wall-only pressure failures, and matched cost still govern package 3 qualification. Use a pressure component as a standalone solver only when its model defines one. Continue through AC-2, AC-4 and JST (4–6), surface/normal/volume choices and general kernels/tanks (7–8), periodic and moving walls (9–10), then equation variants and reusable graph execution (11–12). [Impact receipt](../../warpSPHDevelopment/curvatureBoundaries/results/ac-contact-timestep-20261127/README.md) · [ACSPH gates](plan-fluxbridge-acsph.md#implementation-packages)

## Execution, closure and restart

1. **Keep the next item executable.** The stream owner starts at its first open row, runs the smallest failing or missing physical case, then continues through the row and on to its successor. After a helper passes or a benchmark finishes, continue to the public action. Monitor compilation and resume from the active case across sessions. At interruption replace the current handoff pointer with the row ID, last verified public call/source, first remaining failing input or missing output, and the next test or driver invocation. Failed attempts and detailed history go in the external archive.
2. **Apply the common gates to every new public action.** Start with clipped FP32, then exterior, knots, containment and the relevant practical geometry on CPU and CUDA. Use independent refined oracles and the published scaled budgets (1e−5 FP32, 1e−10 FP64), plus the existing signal-relative and physical gates where applicable. Consolidate FP64 after resolving FP32 outliers. Check units, symmetries, work/signs, changed inputs, empty/poisoned results, invalidation and warmed reuse. Exercise the complete canonical call in the chosen precision with host numerical work, transfers, implicit synchronizations and warmed allocations blocked. Keep production profile preparation and integration analytic and in ordinary selected precision. Exclude paired arithmetic, NumPy/SciPy, host assembly, material readback and legacy dispatch throughout that path. Numerical reference integration stays outside runtime.
3. **Measure the working consumer.** Use a single early sanity check to catch pathological work, then time the stable action on matched live interactions. Separate preparation/hash/search, integration, translation/contraction and reduction, launch count, and complete time. Show CPU and CUDA FP32/FP64, batch scaling, actual query and live-pair counts, global storage and incremental output bytes, registers/local bytes and measured allocator peaks. Report unavailable hardware counters. Use interaction-local recomputation and existing bounded buffers. Extend these operations without new default per-pair scratch or precomputed coefficient packs. For search, reuse the Core hash and test both a few long elements against many particles and many short elements. Record cell visits, candidates, live interactions and the winding cost. On the 2,048² polygon square, the x derivative reached 146.3 M live edge pairs/s FP32 prepared and 9.73 M/s with search. This gives a matched control for any search change. Flag sub-million rates with the measured cause. Warp CPU multicore tuning waits for native. Keep the device's 1/64 scalar FP64 peak in compute-bound comparisons.
4. **Close the implementation and evidence together.** When a row passes, land its public guard/dispatch, focused regression, source-pinned receipt and updated operator-matrix entry together. Maintain a parameterized coverage check beside the existing public tests. Each qualified cell runs the public action and an independent assertion. Each intentional exclusion checks the documented rejection and reason. Required open cells stay visible in the matrix with their next case, including skipped combinations. Compare the test inventory with dispatch when expanding a guard. Replace superseded status in this queue and the handoff. Preserve verified subcells when a later cell fails. Reopen a qualified cell only with a reproducible regression in its declared domain or a change to the contract/source that invalidates its evidence. Keep changed physical requirements as new, explicitly scoped work. A dependency blocks only its consumers. Keep the other streams running. Escalate only a real change of physics/API ownership, an irrecoverable external dependency or conflicting acceptance requirements.
5. **Carry forward settled decisions.** F1–F6 stay closed in their published triangle domain. Apply their guards to extensions. Keep the connected square as the coupling gate and the 16,384 disconnected patches as a cancellation diagnostic. Keep actual measured limitations beside their rows. Native, AD, CPU multicore tuning, small-batch launch tuning and unavailable hardware counters have their existing dispositions. Neither an excluded model nor a diagnostic becomes accepted support or an unassigned recurring blocker.
