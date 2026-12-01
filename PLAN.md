# Plan — boundary interactions from transforms, adjacency and the pipeline

This is the only active plan. Everything under [parked/](parked/) is
historical, including the previous plan
([PLAN-2026-11-29.md](parked/PLAN-2026-11-29.md)) and all parked code: read it
for derivations and reference, never as instructions. Survey evidence lives
in the external archive
[repo-survey-20261128](../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
and the [parallel-logic survey](../warpSPHDevelopment/curvatureBoundaries/results/parallel-logic-survey-20261129/README.md).

## Goal

Boundary interactions that work the same way for every geometry, body and
case before any physics is added. Rigid-body poses place every body's
boundary elements in one world-space state, adjacency connects particles to
those elements, and one pipeline evaluates interactions over that adjacency.
Only when this works consistently across geometries and cases do integrals,
forces, fields, materials, wall laws and closures return from `parked/`.

## Where we are (30 Nov 2026)

- The library places 2D triangles, directed polygon edges and discs in world
  space and gives each discretization its own Core CSR search. The δ⁺-SPH
  continuity rate is evaluated and returned for comparison. The supported
  cases have Maple checks on CPU and CUDA in FP32 and FP64. Sampled walls,
  mDBC ghosts and sampled pressure operators still drive the fluid step.
  See the [interaction contract](docs/discretization-interface.md).
- Body kinematics live in the integrated state. δ⁺-SPH returns per-stage
  loads per body and per sampled wall row and advances dynamic bodies under
  gravity alone. The gravity trajectory and the measured pressure load on
  sampled bodies are qualified (6b‴ per-primitive loads, awaiting review);
  the pressure load by Newton's third law. Sampled wall rows carry their
  body's full acceleration at each stage, and `drivenSquare` prescribes its
  swing as an acceleration (6b‴, awaiting review). Finalization still needs
  to be checked against the body pose at the time each operation runs.
- The sampled-wall, setup, unsupported-disc and replay findings remain open.
  Step 6b‴ starts with per-primitive loads, then the wall acceleration of
  dynamic bodies, and defines the moment interface around the
  straight-sided 2D consumers. The survey and Maple references guide the geometry milestones in 6c.
- warpSPHCore stays on `main` as it is. The step 4b Core commit `87b071c`
  is not used.

## Decisions

- All three 2D discretizations use the same placement, search, adjacency and
  operation interface. Keep each disc term in one function in `discs/` behind
  the shared entry point, including in registered-case checks and benchmarks. The live
  disc gradient retains its approved model and radius range. Report unsupported
  requests at setup. Assess a replacement at the 2D disc milestone.
- Use the ambient dimension from Core's domain in the shared operation
  contract. The same mathematical requests and assembly apply to volume
  elements and boundary meshes when they supply the same quantities. Keep
  element search, analytic evaluation and geometry-specific capability
  checks with the discretization. Ground the contract in the current planar
  implementation and retain the established order for adding 3D geometries.
- A body is one physical object with one discretization and a rigid pose.
  Its pose places its elements in one global world-space state, as every
  body's boundary particles exist together in the domain. Interactions see
  only world space. Use Core's minimum-image displacement to express the
  query in the element's chart. Use that same chart for geometry, the
  lever to the centre of mass and the rigid wall velocity
  v + ω × (x − c).
- Use warpSPH's existing `RigidBody` pose and transform for the element
  builder. warpSPH owns pose integration and load accumulation. Solvers
  supply signed reaction forces, torque about each body's centre of mass
  and the step weighting.
- Keep sampled walls and fluid particles in the existing particle operation.
  For each non-particle discretization, group all its world-space elements
  and use a particle-to-element CSR with Core's sizing and lifetime
  conventions. Keep the candidate search and analytic evaluator in that
  discretization's subfolder in this library.
- Limit each element's extent to half the period along each periodic axis.
  Periodic channel elements close through the period. Qualify periodic
  searches on seam crossings in registered cases at their configured resolutions.
- One precision: everything compiles at Core's `scalar_t`, with no precision
  factories, precision-keyed compilation or per-object precision arguments.
- warpSPHCore is used as it is and is not changed. warpSPH changes only as
  the consumer. If an existing implementation lacks a capability, report it.
- No host NumPy/Torch implementations, no compliance harness, no per-case,
  per-solver or per-fixture guard or code path.
- Work stays on `codex/fluxbridge-frontend`; warpSPH is edited directly on
  its working branch.

## Order of work

Each step ends with tests green and a review stop.

1. **Park.** Library code, tests, notebooks and docs moved to `parked/`.
   The [warpSPH consumer](parked/warpSPH-consumer/README.md) is parked.
   Analytic-wall requests fail at setup. Review the removal before step 2.
2. **World-space element state.** Bodies with one geometry each (directed
   edges, triangle area meshes, discs), poses read from warpSPH's live
   `RigidBody` objects, one world-space element group per discretization.
   Every element maps to its owning body row.
3. **Adjacency.** One particle–element adjacency per non-particle
   discretization. All lists share the same layout, sizing policy and update
   lifecycle. Geometry searches may use different candidate algorithms.
4. **Interaction pipeline.** How a consumer evaluates world-space
   interactions over that adjacency and returns per-particle and per-body
   results to warpSPH, including the per-body loads its rigid-body
   integration consumes.
5. **Consistency across geometries and cases.** Fixed, moving, multiple and
   periodic bodies of every 2D geometry, in registered warpSPH cases,
   checked against independent references (e.g. exact brute-force
   element–support tests in world space).
6. **Stage the return of boundary physics.** Agree on the operation contract
   and the first consumer before implementing a physical term. Use the review
   gates below.

## Step 6 staging plan

### 6a. Agree on the operation contract

Review this design first. Record the approved contracts in
[`docs/discretization-interface.md`](docs/discretization-interface.md) before
choosing the first operation to implement.

| Owner | Responsibility |
| --- | --- |
| warpSPHCore | Particle search and pair operators, kernel definitions and point evaluation, precision, and periodic arithmetic. Fluid and sampled-wall neighbours share the existing particle operation. |
| `warpSPHBoundaries.fluxbridge` | Place world elements, prepare a list per discretization, evaluate the requested analytic terms, and perform shared mathematical contractions and reductions. Keep formulas in their geometry subfolders and geometry dispatch behind the shared entry point. |
| Existing warpSPH operation modules | Choose analytic terms, supply live fields and body-dependent coefficients, and assemble particle and element results into the operation's physical output. Keep the density, pressure, dissipation, and other numerical policies in their existing owners. |
| warpSPH runner and rigid-body code | Own stage lifetime, acceptance, reaction-load accumulation, integrator weighting, and body motion. |

For each operation, record the actual call site, its evaluation frequency and
dependencies, and the following parts of the contract.

- **Inputs and outputs.** Declare the required analytic terms, kernel and
  support convention, particle fields and query rows, any body fields or
  materials, and the units and reduction for each output. Resolve supported
  geometry and kernel combinations at setup. Use the existing `BoundaryAdjacency`
  for prepared interactions. Each operation initializes its device outputs
  once and all contributing geometry groups reduce into them.
- **Representation ownership.** Each body has one authoritative discretization.
  Trace which sampled-wall neighbours and ghost roles each consumer uses,
  including setup, RHS stages, pressure iteration, and finalize. Count each
  body's physical contribution once per operation. Approval for a partial
  operator comparison is separate from qualifying a non-particle body for a
  full solver step, which requires all wall dependencies used by that step.
- **Assembly order.** Identify which terms add directly, which preserve
  body ownership until a contraction, and which are inputs to a nonlinear
  operation or a composition. Density and renormalization sum the required
  raw terms before applying a correction or normalization that depends on
  the total. Apply body-dependent coefficients while the contributing body
  is known. For pressure projection, combine terms at each operator
  application. If the solver uses divergence of pressure acceleration,
  apply the complete divergence to the complete acceleration. Derive
  the source, diagonal and accepted acceleration from that same operator.
  For viscosity and other wall-velocity terms, evaluate each contribution
  with the kinematics of the body that supplies it.
- **Lifetime and acceptance.** Reuse the existing particle and element
  adjacencies while their coverage is valid. Reuse a computed term only
  while all declared inputs it depends on are valid. Pressure and velocity
  may change within an iteration while geometry stays fixed. Revalidate
  coverage if the operation's live positions or supports change. Keep
  interaction-local values local and retain only requested reductions
  with a live consumer. A rejected stage discards its contributions and
  reaction loads through the existing step decision path. Preserve the
  existing host-read and CUDA graph rules.
- **Reactions.** Wall reaction terms measure the loads on bodies; two-way
  coupling is out of scope. The per-stage load interface they feed is built
  first (step 6b″), so they can be designed against it. Contracts keep them possible:
  a reaction derives from the same interaction used on the fluid, with
  torque about the body centre (exactly (x_i − c) × F for central pair
  forces, an analytic traction moment for non-central terms). Each
  interaction adds its reaction to the boundary primitive that receives it,
  from the interaction's existing adjacency, and warpSPH reduces the
  primitive loads by body into the stage load (see the per-primitive loads
  in 6b‴). Keep the load reduction in warpSPH and share the mathematical
  contraction in fluxbridge. Use one retained adjacency for the interaction
  relation.

Use the existing implementations to check where the contract fits.
[`computeDensities`](../warpSPH/src/warpSPH/modules/density/density.py) accepts a
wall contribution in density units before the final density correction.
The current [delta-SPH RHS](../warpSPH/src/warpSPH/schemes/weaklyCompressible/deltaSPH.py)
only calls it when densities are absent. The
[DFSPH projection](../warpSPH/src/warpSPH/modules/dfsph/pressureBoundaries.py)
is a concrete example of composing rate and acceleration inside a solve.
The existing [body-load and pose code](../warpSPH/src/warpSPH/rigidBody/)
is where reactions would go once coupling is in scope.

**Review gate.** Agree on the contracts, select the first operation and its
real consumer, and name the physical output and independent reference that
will qualify it.

### 6b. Qualify one operation end to end

Trace the selected operation through the consumer's existing entry point.
For its first geometry, implement only the terms required by the approved
contract. Use the established geometry order beginning with 2D triangles.
Check the analytic term and the assembled physical output against independent
Maple references on the same representable inputs on CPU and CUDA in FP32
and FP64. Use registered cases at their configured resolutions. While element
coverage for the rest of the solver step is incomplete, the element body is
an additional body in the case's own roster: the runner and scheme build,
place, search and evaluate it in the real step, and the result is kept
read-only beside the sampled output. Tests observe those calls; they do not
patch the scheme's search or operations, or move bodies outside the roster.
Particle and analytic bodies coexist, so it also exercises mixed
integration. Verify the authoritative-
representation rule before making the element result active in a solver.

**Review gate.** Confirm the term, units, support, assembly order, and actual
consumer behavior. Check sampled wall and ghost regressions before expanding
the supported configurations.

### 6b′. Bodies in the state, elements in the adjacency

Decided by the user on 30 November 2026.

1. **Bodies belong to the integrated state.** Every particle state that
   carries rigid bodies (weakly compressible, incompressible and DFSPH,
   artificial compressible) holds the roster's static descriptions
   (geometry or discretization, sampled particle and ghost rows, BC kind,
   mass, inertia, dynamic flag) and the body kinematics. The planar
   implementation uses a `(B, 3)` pose `(x, y, θ)` and a `(B, 3)`
   velocity `(v_x, v_y, ω)`. The integrator advances these fields each
   Runge–Kutta stage through its position and velocity updates.
   `schemeConfig.rigidBodies` and the pose fields on `RigidBody` are
   removed, so the state is the only place a body is tracked. Sampled wall
   and ghost rows follow the stage pose. Prescribed motion writes the
   state's body velocity. This changes moving sampled-body results, which
   are compared against the previous once-per-step update and reported.
2. **Element lists live in the adjacency.** The scheme's adjacency value
   holds Core's particle list and one particle–element list per
   discretization, built and validated together in region 01. The world
   elements are placed from the stage's body pose in the state. No wrapper
   keeps its own roster, transforms or velocities.
3. **Operation results are step returns.** The element continuity rate is
   returned by the step function beside its update, adjacency and state, and
   is read from there. Nothing is stored on the system for it.

**Review gate.** No body or element state outside the state and the
adjacency, per-stage body motion on every scheme that has bodies, and the
6b Maple checks passing through the returned rate.

**Not the target design (user, 30 November 2026).** The 6b′ wiring is a
test of the integration, not the pattern for further work:

- The original `prepareBoundaryAdjacency` took the scheme's Core search
  and folded its validity read into it. Step 6b″ implements the
  independent search beside the unchanged particle search. An eager validity
  check decides which lists need rebuilding. For each list it builds, the
  search reads the actual edge count through Core's `buildCSROffsets` so
  the host can size the CSR and grow its storage when capacity is exceeded.
  Graph replay uses the existing buffers. If the runner's end-of-step check
  reports a stale list, retry eagerly and size it during that rebuild.
- Boundary terms belong to the operation module that owns the physical
  output (for continuity, `computeMomentum` given the boundary adjacency),
  not a separate call in the scheme's RHS.

Agree on both before adding further operations in 6c.

### 6b″. Independent boundary search and per-stage body loads

Decided by the user on 30 November 2026. Steps 6b and 6b′ are accepted
apart from the points above. `computeMomentum` has the optional assembly
entry point and the RHS still returns the read-only diagnostic. The tests
of gravity loads establish rigid-body motion. Step 6b‴ addresses the open
findings in the [independent review](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/).

1. **Independent boundary search.** Region 01 calls Core's
   `buildVerletList` exactly as before. A separate boundary search, beside
   it, builds or reuses `boundaryAdjacency` from the state's body poses and
   roster. Eagerly it reads its own validity flag and rebuilds when stale,
   as Core's Verlet list does. Under graph capture it submits its flags to
   the runner's step decision. It no longer takes the particle search or
   joins Core's deferred Verlet checks. Tests observe the search itself.
2. **Per-stage body loads.** Build the load interface before any reaction
   term, so terms are designed against it. Each RHS evaluation owns a
   per-stage `(B, C, 3)` load (force x, y and torque about the body
   centre, per channel such as pressure and viscous), zeroed per stage.
   Operation modules receive it next to the boundary adjacency and add
   into it with `accumulateBodyLoads` or device atomics; their reaction
   contributions stay off until the terms exist. `bodyRates` turns the
   stage load into `dBodyVelocities` for dynamic bodies using mass and
   inertia; prescribed bodies keep zero acceleration. The stage load is a
   step return. A rejected stage discards it with the update. Schemes that
   supply loads admit dynamic bodies; the others keep rejecting them.
   Qualify with a real physical load and an independent reference: a
   dynamic body's weight under gravity against the analytic constant-
   acceleration trajectory, on CPU and CUDA in FP32 and FP64.
   Decided by the user on 30 November 2026: only the δ⁺-SPH step supplies
   loads for now. ACSPH, IISPH and DFSPH supply none and keep rejecting
   dynamic bodies until their time maps and walls support them. Gravity is
   the only contribution; pressure and viscous operations take the load
   together with their first wall term.

**Review gate.** Verify the unchanged particle search in region 01, the
boundary search's own lifecycle and permitted eager reads, and the common
stage-load interface supplied by δ⁺-SPH. Close the sampled-wall, capability
and replay findings in 6b‴ before enabling additional wall operations.

### 6b‴. Interface cleanup for wall acceleration and boundary moments

#### Per-primitive loads

Decided by the user on 1 December 2026. Body acceleration comes from stored
forces and torques that the integrator turns into the body update, and each
boundary primitive stores the load applied to it directly.

1. **Bodies.** Each body keeps its stage load for the integrator: the
   existing `(B, C, 3)` force and torque about the body centre per channel
   `C` (`BodyLoadChannel`). `bodyRates` sums the channels.
2. **Primitives.** Every boundary primitive has a stage load per channel.
   A sampled wall row stores a force, `(P, C, d)`. A particle has no torque
   independent of its force; the reduction forms (x_i − c) × f_i in the
   body's chart. An element (triangle, edge, disc) stores a force
   `(E, C, d)` and a torque about its body's centre, `(E, C)` in 2D and three
   components in 3D, because the moment of a distributed traction is not
   lever × resultant.
3. **Not through `dvdt`.** Primitive loads are separate from the particle
   update. `maskFluidUpdate` keeps zeroing the wall rows of `dvdt`.
4. **Ownership and lifetime.** warpSPH owns the storage. It is zeroed for
   each right-hand-side evaluation, returned with the step and discarded
   with a rejected stage, like the body load. Operation modules add to the
   primitives they act on. fluxbridge evaluators receive their group's part
   as an output and keep no load state. Sampled wall rows map to body rows
   through a fixed integer mapping built once at setup from the state's
   body IDs.
5. **Reduction.** At the end of the evaluation, before `bodyRates`, warpSPH
   sums each primitive section by body row into the body load. The weight
   of a dynamic body stays a body-level entry in the gravity channel.
6. **Cost.** Loads are stored per primitive and channel, never per
   interaction. The body reduction is their consumer and one evaluation is
   their lifetime. Report the bytes per primitive on the registered cases.
7. **Measurement, not coupling.** Decided by the user on 1 December 2026.
   The pressure and viscous channels measure the force and torque the fluid
   exerts on each body. They never move a body: `bodyRates` uses only the
   applied weight in the gravity channel. Two-way coupling, reaction-
   dependent acceleration and body–body interactions are out of scope.

This step builds the storage, the row mapping and the reduction. Qualify it
with the reaction to the pressure force that sampled wall rows exert on the
fluid in the existing operation. Evaluate each pair with the fluid
particle's own pressure form: under the default `Antuono` switch the wall
row's own evaluation is not that reaction. Store it in the pressure channel
and check Newton's third law for each body's force and torque about its
centre in `movingObstacle` and `obstaclePair` on CPU and CUDA in FP32 and
FP64: they equal minus the force the fluid receives from that body's wall
rows, evaluated with the existing operator at the fluid particles. Particle
code gets no Maple reimplementation (user, 1 December 2026).

#### Sampled-wall acceleration of dynamic bodies

**Measured gap.** The default `english2025` mDBC closure extends pressure by
`P_b − P_g = ρ0 (g − a_wall)·r_bg`, with `r_bg` pointing from the ghost to
the wall sample. `placeRows` currently supplies only centripetal
acceleration. In the `movingObstacle` gravity probe at its configured
resolution, the omitted translation changes this extension in both RK
stages by an amount equivalent to up to 0.694% of reference density.
The gravity trajectory can still pass. [mDBC evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/mdbc.log)

1. **Provide the acceleration at the stage that consumes it.** The proposed
   gravity-only path reuses warpSPH's `directionalAcceleration` before
   region 03 and uses the same acceleration for the body rate. Count the
   weight once. Evaluate
   $a_{\mathrm{wall}}=a_{\mathrm{COM}}+\alpha Jr-\omega^2r$,
   where $r$ is the wall sample relative to the centre of mass and $J$
   rotates counterclockwise by 90°. Free fall cancels the translational
   gravity term. Rotation still contributes.
2. **Prescribed motion at stage time.** Decided by the user on 1 December
   2026. A prescribed body may carry its analytic acceleration as a function
   of time. `bodyRates` returns it at the stage time, so the integrator
   advances the body's velocity and pose as for a dynamic body, and wall
   placement uses the same value. A prescribed body without one keeps zero
   acceleration. `drivenSquare` supplies $-A\omega^2\cos(\omega t)$ along x
   and drops its once-per-step velocity reset.
3. **Check the changed input, not the closure.** The mDBC density is a
   particle effect with no Maple reimplementation (user, 1 December 2026).
   In the returned stage state, every sampled body's wall rows must carry
   $a_{\mathrm{COM}}+\alpha Jr-\omega^2r$ from the body's pose, velocity
   and acceleration, evaluated in closed form. Cover a falling body without
   spin (translation cancels in the extension), a falling spinning body and
   `drivenSquare`, whose trajectory must also follow $A\cos(\omega t)$
   within the integrator's truncation error.
4. **No reaction-dependent acceleration.** Measured reactions never move a
   body (per-primitive loads, item 7), so a dynamic body's acceleration is
   its weight alone and the wall acceleration needs nothing else.

**Acceleration review.** Approved by the user on 1 December 2026 with the
changes above.

#### Close the sampled-wall and execution findings

- **Finalization.** Trace shifting and no-penetration through the body
  pose, sampled wall and ghost placement, and adjacency each operation
  consumes. At the configured `movingObstacle` resolution, no-penetration
  saw the initial wall rows after the body had rotated. Verify the physical
  correction on a moving wall and the coverage of the list at the pose used
  for that calculation. An accepted wall centroid only checks placement
  after the correction. [Finalization evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/finalize.log)
- **Sampled-body setup.** Build the sampled descriptions and row mapping once
  with the existing frontend identity and layout conventions. Remove the
  NumPy read of body IDs and the second construction when a case attaches
  the roster. Keep the wall–ghost pairing intact.
- **Whole-step replay.** Include the live boundary adjacency in the
  production step key using the existing boundary key. Verify that an
  element-only rebuild recaptures when it replaces a captured buffer.
  Address the sampled-wall Boolean scatter that prevents capture using
  the existing fixed row mapping. The scatter failure also occurs on
  the pre-step-6 baseline. Require actual CUDA replays on the registered
  path and compare their outputs with eager execution through reuse,
  rebuild and invalid-input rejection. [Replay evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/graph.log)
- **Unsupported requests.** Include the live disc model's radius-to-support
  limit in the capability contract. Reject unsupported configurations at
  setup using the supported range of query radii. Report a live violation
  through the existing device status and step decision when supports can
  change. Verify rejection on the `openFlow` disc. The current read-only
  path returns NaNs on 156 fluid rows in each stage and accepts the step.
  Update the interface document to distinguish current behavior from this
  requirement. [Disc evidence](../warpSPHDevelopment/curvatureBoundaries/results/step6-review-20261130/disc.log)

#### Define the moment interface before expanding the backends

Numerical preparation for triangles and directed polygons can proceed on
the existing geometry and Maple inputs during interface cleanup. The
[parked moment inventory](docs/derivations/parked-moment-portability.md)
identifies the direct primitives, their measured accuracy and port requirements.
The first new numerical comparison is the unweighted scalar Laplacian from
the live edge recurrence. Consumer integration follows the 6c review order.

Use the [coupling inventory](docs/derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)
to specify the quantities shared by WCSPH, projection, body loads, linear
fields and permeable boundaries. Record the proposal in the existing
[interaction contract](docs/discretization-interface.md). For each quantity,
give its equation, sign, units, kernel and support, area or surface measure,
coordinate frame and spatial index. Identify which values a consumer needs
per interaction, which can be summed per particle, and which must retain
element or body ownership until the field, force or torque is applied.

Define shapes and units in terms of ambient dimension $d$ and the integration
measure. Scalars such as normalized kernel occupancy keep the same meaning.
The gradient $G$ has $d$ components and its first moment $C$ has shape
$d \times d$. Use the kernel normalization and derivative identities for
that dimension. Declare whether a quantity integrates over a $d$-dimensional
volume or a $(d-1)$-dimensional boundary, including the orientation required
of a closed surface that represents a solid.

The load contract is a world-space force and a torque about the body centre
in the same periodic image. Force and lever have $d$ components. Torque is
scalar in 2D and a three-component vector in 3D. Document the planar units
and per-unit-depth convention where applicable. The current packed load and
pose arrays are planar layouts. When 3D is in scope, extend the frontend
kinematics and inertia handling while keeping the same ownership, stage
lifetime, periodic chart convention and load reduction contract.

Use the three ordinary bulk moment families $I_\alpha[W]$, $I_\alpha[K_1]$
and $I_\alpha[W_{rr}]$, where $K_1=-W_r/r$. Constant and affine fields
select indices of these same families. A geometry can evaluate at unit support
and restore physical units using the moment degree, radial profile and measure.
[Unit-support convention](docs/derivations/boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support)

Start with the existing δ⁺ continuity operation and constant-contact pressure.
Both use $G_j=I_{e_j}[K_1]$. Affine pressure adds $C_{ja}=I_{e_j+e_a}[K_1]$.
For initial viscosity use the direct Laplacian
$L_\alpha=I_\alpha[W_{rr}]-(d-1)I_\alpha[K_1]$. A geometry may supply the
assembled Laplacian. For polynomial bulk drag, the product of material,
velocity and test fields selects the required moments of $W$. A prescribed membrane flux uses
an oriented surface and its own flux law. Request separate angular viscosity
moments or a clipped domain only when the chosen operator needs them. The
initial no-shift δ⁺ case adds no shifting integral. A later geometric
projection can be assessed before deriving any powered-kernel wall term.

**Interface review.** Trace $G$ from a triangle and a directed polygon
through the actual continuity and pressure call sites. Identify where the
fluid sum can be taken and where body ownership must survive for the reaction
and torque. Keep shared polynomial and material contractions in fluxbridge.
The warpSPH operation owns the wall law, coefficients, physical assembly and
load reductions. Reconcile the contract with the one-adjacency rule and
setup rejection, then review the requests needed for the first 6c consumer.

### 6c. Assemble the consumers, then qualify the geometry evaluators

1. **Build and check the warpSPH assembly first.** The proposed first load is
   constant-contact pressure in the δ⁺ pressure-force operation and its
   matching body reaction, following the acceleration and interface reviews.
   Use prescribed body motion to qualify the reaction output independently of
   reaction-dependent acceleration. In validation, supply exact moments
   for a registered geometry to the consumer's assembly and compare its
   fluid acceleration, signed body force and torque about the body centre
   with an independently assembled Maple physical result. Use
   `obstaclePair` to check both body loads and their combined effect on a
   shared particle row. Subsequent consumers establish their own required
   indices and reductions. For projection, verify the source, diagonal and
   accepted acceleration from the same composed operator. Maple supplies
   validation inputs and expectations only.
2. **Implement the requested Warp terms in geometry order.** Start with the
   triangle evaluator, then run the same consumer with directed polygons.
   Check each through placement and adjacency to fluid acceleration, body
   reaction and torque on registered inputs against independent Maple results.
   Review that working straight-sided path before starting the exact disc
   evaluator. The geometry milestones below give the reductions to use.
3. **Track coverage separately from qualification.** For each operation,
   consumer and geometry, record which required terms exist, which physical
   comparisons pass, and what remains unsupported. Measure complete operation
   throughput on CPU and CUDA in FP32 and FP64. Complete the analytic primal
   term sweep before comparing schemes on matched workloads.

**Review gate.** Review each addition before expanding coverage or enabling
it in a solver. Check the authoritative representation and the full wall
dependencies of the solver step before activation.

#### Geometry milestones for the Warp primal sweep

| Order | Survey result and work at that milestone |
| --- | --- |
| 1. 2D triangles | All specified integrals for the surveyed polynomial kernels and fields have elementary edge primitives. Start with the live continuity gradient for contact pressure and its reaction. Use the term inventory to distinguish parked formulas from operators already exercised through the frontend. [Straight-sided inventory](docs/derivations/triangle-polygon-moments.md#straight-sided-moment-inventory) |
| 2. Directed 2D polygons | Reuse the oriented edge primitives with the polygon’s solid-side convention, including inner loops. Check the same physical outputs and units through the shared assembly. [2D Maple reference](docs/validation.md#maple-reference-for-2d-wall-integrals) |
| 3. 2D discs | The exact reduction needs at most two incomplete elliptic values, $F,E$, from Carlson $R_F,R_D$, shared across requested moments at each arc endpoint. Start with $G$ on registered geometries including `openFlow`. Check endpoint values and the final arc sum against Maple on the same representable inputs. Measure FP32/FP64 accuracy and cost before proposing a change to the live gradient or its radius range. [Exact disc reduction](docs/derivations/disc-moments.md) |
| 4. 3D tetrahedra | Reduce the volume to oriented planar faces, then faces to edges. Ordinary bulk moments, direct viscosity and the assembled Hessian are elementary. A separately requested projected tensor can require a dilogarithm. The same derivation covers planar-faced hexahedra and other closed polyhedra. [Polyhedral derivation](docs/derivations/polyhedral-moments.md) |
| 5. Oriented triangle meshes | Reuse the tetrahedral face evaluator. Closed, outward-oriented shells define a solid by winding. Local surface laws use the candidate face’s orientation and physical area for sidedness, traction and membrane flux. [Mesh orientation and local sidedness](docs/derivations/polyhedral-moments.md#local-sidedness-and-solid-winding) |
| 6. Infinite cylinders | For an ungated off-axis interaction, complete elliptic values $K,E,\Pi$ as needed and one real Appell $F_3$ value per kernel knot suffice for ordinary moments. Separate angular tensors can require two further $F_3$ values in this reduction. Stable bounded-cost evaluation at Core precision remains open. Fixed caps and oblique cuts change the endpoints and have their own derivation. [Infinite-cylinder endpoints](docs/derivations/infinite-cylinder-endpoints.md) · [Caps and one-sided cuts](docs/derivations/capped-cylinder-and-one-sided-moments.md) |
