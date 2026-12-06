# Plan — boundary interactions from transforms, adjacency and the pipeline

This is the only active plan. Everything under [parked/](parked/) is
historical, including the previous plan
([PLAN-2026-11-29.md](parked/PLAN-2026-11-29.md)) and all parked code: read it
for derivations and reference, never as instructions. Survey evidence lives
in the external archive
[repo-survey-20261128](../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
and the [parallel-logic survey](../warpSPHDevelopment/curvatureBoundaries/results/parallel-logic-survey-20261129/README.md).
The parallel numerical work on the integral terms keeps its own log in
[docs/integral-work-plan.md](docs/integral-work-plan.md).

## Goal

Qualify Warp primal boundary terms through one pipeline. warpSPH supplies
the body poses, `fluxbridge` places the elements and evaluates analytic terms
over the element adjacency, and warpSPH assembles the physical outputs.
Keep element results read-only until every wall dependency of a solver
step is qualified for the element body.

## Where we are (6 Dec 2026)

- Step 15 element walls fail the freestream cylinder wake with the
  fallback off. The exterior flow reaches spurious speeds, and element
  pressure dominates the positive kinetic work. The element cylinder and
  compact obstacle pair also fail containment. The sampled cylinder stays
  contained through `t=2`.
  [Freestream speed and energy audit](docs/validation.md#exterior-acceleration-and-energy-audit)
  [Compact-case continuity budget](docs/validation.md#continuity-budget-and-failure-videos)
- The hydrostatic tank's analytic wall fails the discrete pressure balance.
  The fluid pressure force agrees with the sampled control. At uniform
  pressure the nearest-row residual is −8.70 m/s² for the analytic wall
  and −0.095 m/s² for the sampled wall. The checked affine term does not
  restore balance. Defer this defect to Step 15 and continue term coverage.
  [Matched wall forces](results/step15-periodic-hydrostatic-tank/wall-force-comparison/README.md)
- Steps 1–12 are done; the user accepted 6, 7, 9 and 10 on 2 December 2026
  and 11 and 12 on 3 December 2026.
- Step 13's read-only pressure and reaction have registered-case Maple
  and CUDA replay checks for the chosen per-body Taylor closure. Frozen
  checks also cover pressure reconstruction and shift projection with
  fluid-only stencils. Element-only wake evolution belongs to Step 15.
  Renormalized acceleration is opt-in, requires the sampled surface
  matrices, and leaves the pressure reaction unmeasured.
  [Pressure contract](docs/discretization-interface.md#δ-pressure-force-plan-step-13)
- First target: the fixed obstacles of `obstaclePair`. The user's decisions
  of 2 December 2026 are recorded in the
  [δ⁺ wall dependencies](docs/discretization-interface.md#δ-wall-dependencies):
  - a per-body extrapolated contact pressure;
  - atomic element loads;
  - staged shifting;
  - the parked mirror viscosity, without regularization or calibration;
  - the parked contact-normal no-penetration impulse;
  - element obstacles chosen at case level.
- Step 13's first-target callers return read-only pressure, mirror
  viscosity, exterior projected shift and local signed contact impulse.
  Review the callers together with the analytic evaluators.
  [Signed contact and replay checks](docs/validation.md#local-signed-contact-and-impulse)
  [Wall dependencies](docs/discretization-interface.md#δ-wall-dependencies)
- Step 14 exposes the first kernel and Laplacian moments for all three 2D
  representations and C2 occupancy for triangles and discs. The first
  target uses continuity density. Remaining requested terms and the 3D
  pass are open.
  [Planar validation](docs/validation.md#planar-first-moments-and-c2-occupancy)
- The sampled cylinder wake has two `t=2` references with the impulse off.
  The generic δ-SPH solver now uses physical no-slip wall velocity in
  continuity and reproduces the brief one-particle entry accepted for
  this wake. Sun 2017 stays contained with both frozen-dissipation RK4 and
  unfrozen symplectic Euler.
  [δ-SPH equation survey](docs/step13-delta-sph-survey.md)
- Boundary work in warpSPH continues on `codex/analytic-boundary-ad`.
  The standalone device-time port is on warpSPH `main`. Steps 11 and 12
  left warpSPHCore and warpSPHIntegrators unchanged.
- On warpSPH `main`, sampled bodies use RHS-only graph replay with eager
  finalization (user-approved 2 December 2026: stock `main` made no
  successful whole-step replay of `drivenSquare`). The boundary branch's
  integrated body state captures them in the whole-step graph.

## Decisions

- All three 2D discretizations use the same placement, search, adjacency and
  operation interface. Keep each disc term in one function in `discs/` behind
  the shared entry point. The live disc gradient retains its approved model
  and radius range. Use typed directed edges for polygons and defer polygon
  field derivatives at P4 and higher until a simulation uses P3. Report
  unsupported requests at setup.
- Use the ambient dimension from Core's domain in the shared operation
  contract. Keep element search, analytic evaluation and geometry-specific
  capability checks with the discretization. Keep the established order for
  adding 3D geometries.
- A body is one physical object with one discretization and a rigid pose.
  Bodies belong to the integrated particle state: the roster, `(B, 3)` poses,
  velocities and stage accelerations. Interactions see only world space, in
  the element's chart from Core's minimum-image displacement; the lever to
  the centre and the rigid wall velocity v + ω × (x − c) use the same chart.
- Sampled walls and fluid stay in the existing particle operation. Each
  non-particle discretization has a particle-to-element CSR with Core's
  sizing and lifetime conventions, searched independently of the particle
  search, in a typed `boundaryAdjacency` beside Core's adjacency.
- Boundary terms belong to the operation module that owns the physical
  output, and results are step returns. Until a body's full solver step is
  covered, element results stay read-only beside the sampled output. Tests
  observe the real step's calls and returns; they do not patch the scheme's
  search or operations or move bodies outside the roster.
- Loads measure; they never move a body. Each evaluation stores the load on
  each body (force with $d$ components and torque about the centre, scalar in
  2D and three components in 3D, per channel; the current `(B, C, 3)` array is
  the planar packing) and on each primitive for the channels that produce it:
  a force per sampled wall row; a force and a torque about the body centre
  per element. Row ownership is fixed with the roster, not rebuilt per
  stage. warpSPH reduces them by body deterministically. An operation that
  cannot evaluate its reaction leaves the channel unmeasured; it does not
  reject the fluid solve. A reaction
  derives from the same interaction the fluid uses. Dynamic bodies move
  under their weight alone; two-way coupling and body–body interactions are
  out of scope.
- A prescribed body may carry an analytic acceleration of time, evaluated at
  every stage and integrated like any other rate; no per-step resets.
- Particle code gets no Maple reimplementation. Maple references are for the
  analytic boundary integrals. Check particle-side changes on their changed
  input or on a physical identity with the existing operators.
- Limit each element's extent to half the period along each periodic axis.
  Periodic channel elements close through the period. Qualify periodic
  searches on seam crossings in registered cases at their configured
  resolutions.
- One precision: everything compiles at Core's `scalar_t`, with no precision
  factories, precision-keyed compilation or per-object precision arguments.
- Check warpSPHCore, warpSPH and warpSPHPlotting for reuse before implementation.
  Keep Core unchanged and limit warpSPH changes to consuming walls. Report
  missing capabilities.
- No host NumPy/Torch implementations, no compliance harness, no per-case,
  per-solver or per-fixture guard or code path.
- Work stays on `codex/fluxbridge-frontend`; warpSPH is edited directly on
  `codex/analytic-boundary-ad`.

## Order of work

Each step ends with its acceptance met, tests green and a review stop.
Tests run on CPU and CUDA in FP32 and FP64 unless a step says otherwise.

| Step | Scope | Status |
| --- | --- | --- |
| 1 | Park the library and the warpSPH consumer | Done |
| 2 | World-space element state | Done |
| 3 | Independent particle–element adjacency per discretization | Done |
| 4 | Interaction pipeline: read-only continuity rate in the δ⁺ step | Done |
| 5 | Consistency across 2D geometries and registered cases | Done |
| 6 | Bodies in the state, stage loads, per-primitive loads, wall acceleration | Done |
| 7 | Finalization against the accepted pose | Done |
| 8 | Sampled-body setup built once | Done |
| 9 | Simulation time as a device tensor | Done |
| 10 | Whole-step CUDA graph replay with bodies | Done |
| 11 | Term interface from the derivations | Done |
| 12 | Capability contract and setup rejection | Done |
| 13 | Read-only term callers in the warpSPH operations | In progress |
| 14 | Geometry evaluators behind the callers | Open (numerics in parallel) |
| 15 | Activation in a solver | Open |

### 6–10. Done

These steps are accepted. The [interaction contract](docs/discretization-interface.md)
holds the resulting interfaces, and the linked reviews hold the evidence.

- **6. Bodies, loads and wall acceleration** (warpSPH `c65f16c2`…`6edc20ee`).
  The integrated state carries the roster, poses, velocities and stage
  accelerations. δ⁺-SPH returns `StageLoads` with the pressure load per
  sampled wall row and per body, and per-channel coverage in `measured`.
  Row ownership (`SampledWallRows`) is built once with `withRoster`.
  `setBodyAccelerations` gives wall rows a + α J r − ω² r, and
  `drivenSquare` prescribes its swing.
  Checks: exact constant-acceleration trajectories, Newton's third law per
  body, and closed-form rigid wall-row kinematics.
  [Contract](docs/discretization-interface.md#body-loads)
- **7. Finalization against the accepted pose** (warpSPH `fe80f021`,
  `6edc20ee`). Shifting and no-penetration see body wall and ghost rows at
  the accepted pose. Prescribed Dirichlet velocities are restored on the
  placed rows only. `ldc`'s fluid results change because shifting no longer
  sees the lid displaced by dt v / 2. ACSPH's finalize has the same order and
  is out of scope.
  [Evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/finalize.log) ·
  [follow-up](results/steps6-10-followup/review.md)
- **8. Sampled-body setup built once** (warpSPH `f7168260`). There is one
  construction per attached roster and no NumPy read of body IDs.
- **9. Simulation time as a device tensor.** `t` and `dt` are
  device tensors at `scalar_t` in eager and graph execution, read only in the
  runner's existing per-step read. `tLimit` is rounded to the run's
  precision. `hostTime` and
  `deferHostTime` are removed, and no float64 is introduced.
  [Merge preparation](results/time-port-merge-prep/README.md)
- **10. Whole-step CUDA graph replay with bodies** (boundary branch). The
  boundary key joins the step's graph key. The sampled `drivenSquare` replay
  matches eager stage updates, `StageLoads`, accepted times and final fields
  bitwise. A separate runner probe adds a polygon to the roster and checks
  element-only rebuild, recapture and parity of accepted fields and element
  rows. Invalid input preserves the preceding accepted state.
  [Evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/graph.log) ·
  [follow-up](results/steps6-10-followup/review.md)

### 11. Term interface from the derivations

Start from the live region 13 continuity call, the region 14 pressure-force
call, and the shared `BoundaryAdjacency.evaluate` and `kernel_gradient`
interfaces. Keep the request and ownership traces in the contract for review.

Specify the quantities shared by WCSPH, projection, body loads, linear fields
and permeable boundaries from the
[coupling inventory](docs/derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals):
the bulk families $I_\alpha[W]$, $I_\alpha[K_1]$, $I_\alpha[W_{rr}]$ with
$K_1=-W_r/r$; $G_j=I_{e_j}[K_1]$ for continuity and constant-contact
pressure, $C_{ja}=I_{e_j+e_a}[K_1]$ for affine pressure and the direct
Laplacian $L_\alpha=I_\alpha[W_{rr}]-(d-1)I_\alpha[K_1]$ for initial
viscosity. For each give equation, sign, units, kernel and support, measure,
frame and index, in terms of ambient dimension $d$ and
[unit support](docs/derivations/boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support),
and whether a consumer needs it per interaction, per particle, or with
element or body ownership kept until a force or torque is applied. Record it
in the [interaction contract](docs/discretization-interface.md) as a typed
request beside the existing continuity term, consistent with the
[integral work log](docs/integral-work-plan.md).
**Acceptance:** the user reviews the contract; G from a triangle and a
directed polygon traces through the continuity and pressure call sites with
the fluid sum and the reaction's ownership identified; the same request
traces through a tetrahedral volume mesh and an oriented triangle boundary
mesh with dimension-appropriate force and torque (three-component torque in
3D) at the same solver call site. This review needs no 3D evaluator.

### 12. Capability contract and setup rejection

Each discretization declares which requested terms, dimensions, kernels
and applicable geometry/support domains it supports. The runner rejects
unsupported requests before the first step. Bodies are rigid, disc radii
are fixed and δ⁺-SPH keeps supports constant, so every current domain is
decided at setup, on the state that takes the first step (after any
checkpoint restore). No run-time check inspects a term's output: the
runner's per-step read covers the maximum speed and the boundary-search
status.
Extend the existing setup chain from the runner through
`requireContinuityWall` to `fluxbridge.require_terms`, rejecting other
schemes before their setup uses the bodies and checking the roster again
after checkpoint restore. The placed element groups,
reused by the first boundary search, supply `fluxbridge.require_term_domains`
before any search work.
**Acceptance:** the `openFlow` disc outside the live model's radius range
fails at setup. Before this check, the recorded probe accepted one step
despite a NaN read-only rate on 156 fluid rows.
[Disc evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/disc.log)

### 13–14. Read-only boundary evaluation

The caller and evaluator phases form one step. Review the analytic terms
and their assembled physical outputs together on registered cases before
proceeding to solver activation.

#### 13. Read-only term callers in the warpSPH operations

Each operation that will consume a boundary term gets its caller now, in its
own module, working through the rows of the
[δ⁺ wall dependencies](docs/discretization-interface.md#δ-wall-dependencies), declaring the terms it needs and assembling them read-only beside
the sampled output; requests a geometry cannot serve are rejected at setup
(step 12). Start with constant-contact pressure in the δ⁺ pressure-force
module and its element reaction, which uses the existing G; add the element
load section (force and torque per element) with it. The first target is
fixed obstacles in `obstaclePair` (both variants), with the rows and the
shifting sequence recorded in the inventory. Qualify the zero-shift policy
first, then replace it with the qualified normal projection. Use the contact
pressure and atomic load accumulation recorded in the
[term requests](docs/discretization-interface.md#term-requests-plan-step-11).
The contact pressure needs each body's closest point to the query, a
geometric contact quantity of this library: add its evaluator for triangles,
directed polygon edges and discs with the caller.
Bring the measured disc `L_0` into the shared term entry point here for the
artificial mirror-viscosity caller on both `obstaclePair` variants, as
approved on 4 December 2026. The remaining term coverage follows step 14.
**Caller checks:** on registered cases, the closest point matches its exact
closed form for every geometry. Each element's `G` matches Maple on the
same representable inputs, and the step's contribution equals that `G`
contracted with the step's own pair pressure. Per body, the reaction force
and torque about the body centre equal the opposite fluid force and torque
about that centre. For balanced results, check the individual contributions
and the absolute residual against the physical load scale. Sampled-body
results are bitwise unchanged. Element and body loads agree between replay
and eager runs within their summation-order tolerance. Unsupported requests
fail at setup.

#### 14. Geometry evaluators behind the callers

Implement each requested Warp term in geometry order (table below), behind
the shared entry point. Numerical preparation for triangles and directed
polygons proceeds in parallel on the existing geometry and Maple inputs; see
the [integral work log](docs/integral-work-plan.md) and the
[parked moment inventory](docs/derivations/parked-moment-portability.md).
Track implementation coverage separately from qualification. Keep missing
and rejected terms visible in the baseline and continue the coverage pass
where qualification fails.

At each geometry milestone, report complete operation throughput for each
implemented operator in million query–element interactions per second,
following the device and precision requirements in [AGENTS.md](AGENTS.md).
Sweep large CUDA batches for throughput, use small batches for latency, and
explain rates below one million/s. Compare retained intermediates with
interaction-local evaluation and bounded recomputation on matched-accuracy
workloads before adoption. Report storage per interaction and applicable
register use, occupancy, spills, local-memory traffic and launch costs.
[Validation and benchmark drivers](docs/validation.md) ·
[Live continuity throughput baseline](../warpSPHDevelopment/curvatureBoundaries/results/continuity-wall/README.md)

**Qualification per term and geometry:** the analytic term matches independent
Maple references on the same representable inputs, and the caller's
physical output passes its caller check above. Run the straight-sided
qualification checks before the exact disc evaluator.

**Joint review:** present the implemented and qualified requests with their
assembled read-only outputs, replay comparisons and operation costs. Keep
missing and failed requests visible. Stop for review here before Step 15.

### 15. Activation in a solver

After the required analytic primal coverage pass, compare the required
schemes on matched workloads before targeting individual accuracy or
performance gaps. Include δ⁺ comparisons for polygon domains alongside
the unfinished triangle terms and preserve the geometry order.

Use `obstaclePair` and its matched sampled baseline to exercise element
assembly and containment in a compact, mean-driven periodic box. Compare
the `cylinderWake` element disc and sampled wall for wake qualification in
the low-blockage box with the same freestream seam prescription.
[Scope of the compact comparison](docs/validation.md#obstacle-pair-setup-and-scope)
· [Freestream cylinder comparison](docs/validation.md#freestream-cylinder-wake)
**Acceptance:** make a non-particle body authoritative once every row of
the [δ⁺ wall dependencies](docs/discretization-interface.md#δ-wall-dependencies)
used by the selected solver configuration is covered and qualified, and the
open model choices on those rows are decided by the user, including
the call sites used by alternate stages and finalization. Review the
registered case's physical outputs against the sampled baseline on
matched inputs. Check containment with the no-penetration fallback
disabled, and report the frequency and magnitude of actual corrections
with it enabled. Investigate reproducible crossings as wall-solver
failures before relying on the fallback in a comparison.

#### Deferred hydrostatic follow-up

1. Check the position of the analytic floor. Keep the sampled wall and
   fluid particles, their masses and densities, and the kernel radius
   fixed. At the first fluid row, find the floor position where the
   integral of the kernel over the solid equals the sum of the kernel
   values at the wall particle sites, weighted by their lattice cell
   areas. Use Core to evaluate the kernel at the sites and Maple to
   independently evaluate the integral. The earlier calibration with
   Wendland C2 and $h=4\,\Delta x$ gave a first-row clearance of
   $0.51984\,\Delta x$. The current tank starts at $0.5\,\Delta x$.
   Report the measured offset and both clearances. For each floor
   position, measure the wall contribution to the density sum and the
   net force from constant pressure on each row within $h$ of the floor.
   [Projection wall placement evidence](parked/docs/fluxbridge-incompressible.md#straight-wall-lattice-calibration)
2. Establish constant-pressure balance on the assembled fluid–wall
   stencil. Use the frozen tank to measure the sum of the discrete
   fluid gradients and the analytic wall gradient over the whole
   wall-adjacent band, including the periodic seam. Evaluate existing
   Core and warpSPH correction mechanisms against that residual before
   proposing a change. The pressure force and its body reaction must
   use the same corrected interactions. Check momentum and the
   pressure–continuity work balance before selecting an assembly.
   Use the prescribed pressure condition at the actual free surface.
3. Once the constant-field check passes, qualify the linear pressure
   contribution. Anchor pressure at the reconstructed contact and
   integrate the variation across the solid support using the shared
   affine gradient moments. The flat-floor reference supplies the
   exact added normal force. Compare the complete force with gravity
   across the floor band and verify the corresponding body reaction.
   Keep the geometry qualification order and track the missing
   polygon occupancy term for the full affine gradient.
4. Complete the detector inputs where support intersects a solid.
   Give warpSPH's surface detector the analytic solid coverage used
   by its cone, count and covariance criteria. Check the wetted floor
   and open surface in the same tank. Match the detector's wall and
   surface classifications on the existing sampled control and check
   the true interface independently.

Keep each proposed change to wall placement or operators as a read-only
comparison for review first. Qualify the coupled run against the initial
force balance, pressure profile, speed, surface motion and floor clearance
with the impulse off. Then return to the existing cylinder comparison and
its pressure-work audit.
[First force balance](docs/validation.md#free-surface-render-and-first-force-balance)

## Ownership

| Owner | Responsibility |
| --- | --- |
| warpSPHCore | Particle search, adjacency and its sizing conventions, pair operators, kernel definitions and point evaluation, lattice factors, linear algebra, precision, periodic arithmetic and device status conventions. Fluid and sampled-wall neighbours share the existing particle operation. |
| `warpSPHBoundaries.fluxbridge` | Place world elements from the consumer's poses, search particles against elements, evaluate requested analytic terms and geometric contact quantities, and perform shared polynomial and material contractions. Keep formulas in their geometry subfolders and geometry dispatch behind the shared entry point. |
| Existing warpSPH operation modules | Choose analytic terms, supply live fields and body-dependent coefficients, and assemble particle and element results into the operation's physical output. Keep the density, pressure, dissipation, and other numerical policies in their existing owners. |
| warpSPH runner and rigid-body code | Own stage lifetime, acceptance, load reductions by body, integrator weighting, and body motion. |

For each operation the contract records its call site, evaluation frequency
and dependencies; inputs and outputs with units; representation ownership,
counting each body's contribution once; assembly order, summing raw terms
before a normalization that depends on the total and applying body-dependent
coefficients while the body is known; for pressure projection, combining
terms at each operator application and deriving the source, diagonal and
accepted acceleration from the same composed operator; and lifetime, reusing adjacencies and
terms only while their declared inputs are valid and keeping the existing
host-read and CUDA graph rules.

## Geometry milestones for the Warp primal sweep

| Order | Survey result and work at that milestone |
| --- | --- |
| 1. 2D triangles | All specified integrals for the surveyed polynomial kernels and fields have elementary edge primitives. Start with the live continuity gradient for contact pressure and its reaction. Use the term inventory to distinguish parked formulas from operators already exercised through the frontend. [Straight-sided inventory](docs/derivations/triangle-polygon-moments.md#straight-sided-moment-inventory) |
| 2. Directed 2D polygons | Reuse the oriented edge primitives with the polygon’s solid-side convention, including inner loops. Check the same physical outputs and units through the shared assembly. [2D Maple reference](docs/validation.md#maple-reference-for-2d-wall-integrals) |
| 3. 2D discs | Include public analytic Wendland C2 occupancy through the shared frontend. The exact reduction needs at most two incomplete elliptic values, $F,E$, from Carlson $R_F,R_D$, shared across requested moments at each arc endpoint. Start with $G$ on registered geometries including `openFlow`. Check endpoint values and the final arc sum against Maple on the same representable inputs. Measure FP32/FP64 accuracy and cost before proposing a change to the live gradient or its radius range. [Exact disc reduction](docs/derivations/disc-moments.md) |
| 4. 3D tetrahedra | Reduce the volume to oriented planar faces, then faces to edges. Ordinary bulk moments, direct viscosity and the assembled Hessian are elementary. A separately requested projected tensor can require a dilogarithm. The same derivation covers planar-faced hexahedra and other closed polyhedra. [Polyhedral derivation](docs/derivations/polyhedral-moments.md) |
| 5. Oriented triangle meshes | Reuse the tetrahedral face evaluator. Closed, outward-oriented shells define a solid by winding. Local surface laws use the candidate face’s orientation and physical area for sidedness, traction and membrane flux. [Mesh orientation and local sidedness](docs/derivations/polyhedral-moments.md#local-sidedness-and-solid-winding) |
| 6. Infinite cylinders | For an ungated off-axis interaction, complete elliptic values $K,E,\Pi$ as needed and one real Appell $F_3$ value per kernel knot suffice for ordinary moments. Separate angular tensors can require two further $F_3$ values in this reduction. Stable bounded-cost evaluation at Core precision remains open. Fixed caps and oblique cuts change the endpoints and have their own derivation. [Infinite-cylinder endpoints](docs/derivations/infinite-cylinder-endpoints.md) · [Caps and one-sided cuts](docs/derivations/capped-cylinder-and-one-sided-moments.md) |
