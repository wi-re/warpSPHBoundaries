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

Boundary interactions that work the same way for every geometry, body and
case before any physics is added. Rigid-body poses place every body's
boundary elements in one world-space state, adjacency connects particles to
those elements, and one pipeline evaluates interactions over that adjacency.
Only when this works consistently across geometries and cases do integrals,
forces, fields, materials, wall laws and closures return from `parked/`.

## Where we are (2 Dec 2026)

- Steps 1–5 and 8 are done. Bodies live in the integrated state, element
  bodies have their own search and a read-only continuity rate, and the
  roster is built once.
- Steps 6 and 7 passed the focused body and finalization sweep, including
  sampled-body checkpoint continuation. Step 9 remains at the review gate.
- Sampled-body whole-step replay preserves its stage loads. Step 10 still
  needs the registered element-only rebuild and rejected-step checks.
- Use warpSPHCore `main`. The tensor-tolerance experiment was reverted.

## Decisions

- All three 2D discretizations use the same placement, search, adjacency and
  operation interface. Keep each disc term in one function in `discs/` behind
  the shared entry point. The live disc gradient retains its approved model
  and radius range. Report unsupported requests at setup.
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
- warpSPHCore is used as it is and is not changed. warpSPH changes only as
  the consumer. If an existing implementation lacks a capability, report it.
- No host NumPy/Torch implementations, no compliance harness, no per-case,
  per-solver or per-fixture guard or code path.
- Work stays on `codex/fluxbridge-frontend`; warpSPH is edited directly on
  its working branch.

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
| 6 | Bodies in the state, stage loads, per-primitive loads, wall acceleration | Awaiting review |
| 7 | Finalization against the accepted pose | Awaiting review |
| 8 | Sampled-body setup built once | Done |
| 9 | Simulation time as a device tensor | Awaiting review |
| 10 | Whole-step CUDA graph replay with bodies | Open |
| 11 | Term interface from the derivations | Open |
| 12 | Capability contract and setup rejection | Open |
| 13 | Read-only term callers in the warpSPH operations | Open |
| 14 | Geometry evaluators behind the callers | Open (numerics in parallel) |
| 15 | Activation in a solver | Open |

### 6. Bodies, loads and wall acceleration

Built in warpSPH `c65f16c2`…`ce2f4d0a`. The state carries the roster and the
body kinematics; δ⁺-SPH returns `StageLoads` with the measured pressure load
per sampled wall row and per body; `setBodyAccelerations` sets each stage's
body acceleration (weight, or a prescribed `a(t)`), placement gives wall rows
a + α J r − ω² r, and `drivenSquare` prescribes its swing.
**Acceptance:** dynamic trajectories match the exact constant-acceleration
solution; the measured pressure load equals minus the force the fluid
receives from each body (Newton's third law); wall rows carry the closed-form
rigid acceleration for a falling body with and without spin and for
`drivenSquare`, whose motion follows A cos(ω t) within the truncation bound.
[Interaction contract](docs/discretization-interface.md)

Review findings of 1 December 2026, addressed (warpSPH `fe80f021`,
`6edc20ee`): the accepted state carries the body acceleration at the accepted
time; the pressure operation owns its reaction and leaves unsupported forms
unmeasured instead of rejecting the fluid solve; `StageLoads.measured` gives
coverage per body and channel; row ownership (`SampledWallRows`) is built once
with the roster (`withRoster`); the body reduction uses `segment_sum` over the
prepared row counts.

### 7. Finalization against the accepted pose

δ⁺-SPH's `finalize` computes shifting and the no-penetration correction
against wall rows still at the previous pose and places them afterwards.
Place body wall and ghost rows at the accepted pose before both.
[Evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/finalize.log)
**Acceptance:** in a registered moving-body case, the wall rows' positions,
normals and velocities seen by shifting and no-penetration equal the rigid
placement at the accepted pose in closed form; the correction computed with
finalize's reused adjacency equals the same operator with an adjacency built
at those positions; static boundary rows are at their start positions (in
`ldc` the Dirichlet lid rows drift by dt v / 2 inside the step); a Dirichlet
velocity prescribed on body rows survives placement; cases whose walls are at
rest are bitwise unchanged. ACSPH's finalize has the same order and stays out
of scope.

Review finding of 1 December 2026, addressed (warpSPH `6edc20ee`): restoring
prescribed wall velocities uses `enforceDirichlet(..., fields=('velocities',),
rows=...)` on the placed body rows only, written without boolean indexing, and
only when a condition prescribes velocities.

### 8. Sampled-body setup built once

Build the sampled descriptions and row mapping once with the existing
frontend identity and layout conventions; remove the NumPy read of body IDs
and the second construction when a case attaches the roster.
**Acceptance:** no NumPy and one construction per attached roster; the only
device reads at setup size each body's wall rows and check the wall–ghost
pairing; the layout tests hold; registered body cases are bitwise unchanged.
Met in warpSPH `f7168260`.

### 9. Simulation time as a device tensor

Decided by the user on 1 December 2026. While a simulation runs, its time `t`
is a device tensor at Core's `scalar_t`, like `dt`, in eager and graph
execution alike. In warpSPHIntegrators, advance `t` with tensor arithmetic
and remove `hostTime`/`deferHostTime`. In warpSPH, the
runner initializes and restores `t` as a tensor and reads it inside its
existing once-per-step read, and every consumer of `t` (boundary-condition,
forcing and case functions, checkpoints, continuation, distributed runs)
uses tensor operations. No float64 is introduced: FP32 runs accumulate time
in FP32, as graph runs already do today.
**Acceptance:** in eager and graph execution `t` and every stage time are
device tensors at `scalar_t`; no consumer converts `t` to a Python number
inside a step; eager and graph runs of the same case give identical time
sequences; time-dependent registered cases (`drivenSquare`, ldc, the
compressible cases with analytic boundaries) run and agree with their
previous results within the time rounding of their precision; the runner's
per-step host reads are unchanged.
warpSPHIntegrators `13f8017` and warpSPH `3bba7342` are the repaired
branch heads for this review. DFSPH uses the existing Core scalar-tolerance
API. The standalone candidate for warpSPH `main` is `2fd60251`.
It must land with the Integrators API change. Host coefficient construction
and the retained-derivative stamp still read time.
[Focused sweep](results/plan-679-review/sweep.md)

### 10. Whole-step CUDA graph replay with bodies

Include the live boundary adjacency in the step's graph key using the
existing boundary key. Wall rows are integer scatter rows, so the boolean
scatter that blocked capture is gone; confirm it.
[Evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/graph.log)
The sampled `drivenSquare` path captures and replays with identical accepted
times, poses and every stage load in FP32 and FP64. The production weakly
compressible system still needs the boundary graph key for element-only
rebuilds. The existing element replay test supplies it on a test system.
**Acceptance:** through the real runner, with prescribed sampled motion
(`drivenSquare`) and an element-only rebuild: actual CUDA captures and
replays; every stage's returned loads, the update, the accepted state and the
boundary adjacency bitwise equal to eager execution through reuse; an
element-only rebuild recaptures; invalid input leaves the previously accepted
pose intact.

### 11. Term interface from the derivations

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

Each discretization declares which terms, kernels and radius ranges it
supports; the runner rejects unsupported requests before the first step, and
a live violation goes through the existing device status and step decision.
**Acceptance:** the `openFlow` disc outside the live model's radius range is
rejected at setup (today its read-only rate is NaN on 156 fluid rows and the
step is accepted). [Disc evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/disc.log)

### 13. Read-only term callers in the warpSPH operations

Each operation that will consume a boundary term gets its caller now, in its
own module, declaring the terms it needs and assembling them read-only beside
the sampled output; requests a geometry cannot serve are rejected at setup
(step 12). Start with constant-contact pressure in the δ⁺ pressure-force
module and its element reaction, which uses the existing G; add the element
load section (force and torque per element) with it.
**Acceptance:** element pressure reactions satisfy Newton's third law against
the fluid-side element term per body (force and torque); sampled-body results
are bitwise unchanged; unsupported geometry/term pairs fail at setup.

### 14. Geometry evaluators behind the callers

Implement each requested Warp term in geometry order (table below), behind
the shared entry point. Numerical preparation for triangles and directed
polygons proceeds in parallel on the existing geometry and Maple inputs; see
the [integral work log](docs/integral-work-plan.md) and the
[parked moment inventory](docs/derivations/parked-moment-portability.md).
Standalone special-function development also proceeds in parallel, in the
order below.
Track coverage separately from qualification and measure complete operation
throughput on CUDA in FP32 and FP64.
**Acceptance per term and geometry:** the analytic term matches independent
Maple references on the same representable inputs, and the caller's
physical output passes its step 13 check. Review the straight-sided path
before the exact disc evaluator.

#### Standalone special functions

Develop the numerical functions in Warp independently of the geometry
dispatch. The user authorized precision-specific algorithms and iteration
budgets for these special functions on 2 December 2026. Select them at
compile time from Core's existing $\mathtt{scalar\_t}$. Use bounded work,
share endpoint values within each interaction, and keep the existing
geometry qualification order.

| Order | Work and review gate |
| --- | --- |
| 1. First and second elliptic kinds | Implement the normalized real Carlson $R_F,R_D$ pair for disc $F,E$ and complete $K,E$. Share the duplication steps. Check equal arguments, near-zero complementary arguments, complete limits and the distinction between a divergent seed and finite $E$. Compare to Maple on the representable arguments. |
| 2. Dilogarithm | Implement the principal-branch values used by the planar tensor, cylinder tangency and cap logarithms. Cover the closed complex unit disk with argument transformations and bounded local approximations. Check conjugate endpoints, the unit circle and approach to $1$ against Maple. Retain the components the endpoint formulas use. |
| 3. Third elliptic kind | Implement the real normalized $R_J$ domain for cylinder and cap $\Pi$, using $R_C$ where duplication needs it. Check the $p=z$ limit against the independently derived second-kind values, and check large negative cylinder characteristics and near-unit positive cap characteristics against Maple. |
| 4. Cylinder Appell weights | Evaluate the three real cylinder weights using fixed polynomial approximations of the smooth factors and finite conic and elliptic contractions. Share expensive values across the three weights. Check both sides of far tangency, the axis and on-side limits, and comparisons on matched representable geometry against the independent Maple Appell reference. The on-side hypergeometric forms remain reference identities. |

Review each row before starting the next. Compare returned values against
independent Maple references and report CPU/CUDA accuracy and throughput
separately for FP32 and FP64. Use a large-batch CUDA sweep and report
temporary storage and launch resources. Standalone results qualify the
numerical function at its declared arguments. Solver qualification remains
at the geometry milestone and checks the assembled physical output with the
same kernel and inputs.
[Argument domains](docs/derivations/boundary-coupling-integrals.md#special-function-domains-in-unit-support) · [Cylinder approximation](docs/derivations/infinite-cylinder-endpoints.md#5-a-bounded-real-approximation-of-the-three-cylinder-weights)

### 15. Activation in a solver

**Acceptance:** for a body made authoritative in its non-particle
representation, every wall dependency the solver step uses is covered, and
the case's physical outputs are reviewed against the sampled baseline.

## Ownership

| Owner | Responsibility |
| --- | --- |
| warpSPHCore | Particle search and pair operators, kernel definitions and point evaluation, precision, and periodic arithmetic. Fluid and sampled-wall neighbours share the existing particle operation. |
| `warpSPHBoundaries.fluxbridge` | Place world elements, prepare a list per discretization, evaluate the requested analytic terms, and perform shared mathematical contractions and reductions. Keep formulas in their geometry subfolders and geometry dispatch behind the shared entry point. |
| Existing warpSPH operation modules | Choose analytic terms, supply live fields and body-dependent coefficients, and assemble particle and element results into the operation's physical output. Keep the density, pressure, dissipation, and other numerical policies in their existing owners. |
| warpSPH runner and rigid-body code | Own stage lifetime, acceptance, load reduction, integrator weighting, and body motion. |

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
| 3. 2D discs | The exact reduction needs at most two incomplete elliptic values, $F,E$, from Carlson $R_F,R_D$, shared across requested moments at each arc endpoint. Start with $G$ on registered geometries including `openFlow`. Check endpoint values and the final arc sum against Maple on the same representable inputs. Measure FP32/FP64 accuracy and cost before proposing a change to the live gradient or its radius range. [Exact disc reduction](docs/derivations/disc-moments.md) |
| 4. 3D tetrahedra | Reduce the volume to oriented planar faces, then faces to edges. Ordinary bulk moments, direct viscosity and the assembled Hessian are elementary. A separately requested projected tensor can require a dilogarithm. The same derivation covers planar-faced hexahedra and other closed polyhedra. [Polyhedral derivation](docs/derivations/polyhedral-moments.md) |
| 5. Oriented triangle meshes | Reuse the tetrahedral face evaluator. Closed, outward-oriented shells define a solid by winding. Local surface laws use the candidate face’s orientation and physical area for sidedness, traction and membrane flux. [Mesh orientation and local sidedness](docs/derivations/polyhedral-moments.md#local-sidedness-and-solid-winding) |
| 6. Infinite cylinders | For an ungated off-axis interaction, complete elliptic values $K,E,\Pi$ as needed and one real Appell $F_3$ value per kernel knot suffice for ordinary moments. Separate angular tensors can require two further $F_3$ values in this reduction. Stable bounded-cost evaluation at Core precision remains open. Fixed caps and oblique cuts change the endpoints and have their own derivation. [Infinite-cylinder endpoints](docs/derivations/infinite-cylinder-endpoints.md) · [Caps and one-sided cuts](docs/derivations/capped-cylinder-and-one-sided-moments.md) |
