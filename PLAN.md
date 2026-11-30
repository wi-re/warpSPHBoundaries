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

- The boundary library places grouped world-space elements and builds Core
  CSR adjacency for 2D triangles, directed polygon edges and discs.
  See the [interaction contract](docs/discretization-interface.md).
  The continuity gradient is live. The wider analytic term and field evaluators remain parked.
- Steps 6b and 6b′ are accepted apart from the points recorded in 6b′.
  The independent boundary search and the per-stage body loads of 6b″ are
  implemented and await review. The current 6b‴ cleanup covers sampled-wall
  acceleration and the shared moment interface. Each scheme that carries rigid
  bodies advances their integrated state per Runge–Kutta stage.
  Element lists are a typed `BoundaryAdjacency` carried beside the particle
  adjacency, with their own search. The δ⁺-SPH step returns the continuity
  rate and the stage body load after its update, adjacency and state.
  Sampled particle walls, mDBC ghosts, prescribed rigid-body motion and
  sampled pressure operators stay active.
- warpSPHCore stays on `main` as it is. The step 4b Core commit `87b071c`
  is not used.
- The frontend carries the discretization on `RigidBody`. The δ⁺-SPH step
  advances dynamic bodies under their weight; no fluid reaction acts on them
  yet. The other solver paths advance prescribed bodies and reject dynamic
  ones.
- The shared runner checks boundary adjacency status in eager and replayed
  steps before accepting results.
- Registered channel, spinning-obstacle and driven-body probes compare
  triangles, directed edges and discs against Maple at the cases' configured
  resolutions. The registered obstacle pair also checks two discs and
  mixed discretizations contributing to the same fluid rows in the gap.
  Step 6b: the δ⁺-SPH continuity wall term (rigid wall velocity, all
  simulation kernels) is evaluated in situ in region 13 for triangles,
  directed edges and discs. It is read-only: a step return, not added to
  `drhodt`. It matches Maple on the registered cases in FP32/FP64
  on CPU/CUDA. Discs use the user-approved order-5 tube-map model for radii
  of at least two supports. Step 6b‴ uses the [exact disc reference](docs/derivations/disc-moments.md)
  to assess the gradient, including on the smaller `openFlow` disc outside the live domain.

## Decisions

- All three 2D discretizations use the same placement, search, adjacency and
  operation interface. Keep each disc term in one function in `discs/` behind
  the shared entry point, including in registered-case checks and benchmarks. The live
  disc gradient retains its approved model and radius range. Compare an exact
  candidate against the independent Maple reference before proposing a
  replacement. Report unsupported requests at setup.
- A body is one physical object with one discretization and a rigid pose.
  Its pose places its elements in one global world-space state, as every
  body's boundary particles exist together in the domain. Interactions see
  only world space. The single periodic operation is Core's minimum-image
  displacement from particle to element. The element's chart is its body's
  own transform, so geometry, the lever to the centre of mass and the rigid
  wall velocity v + ω × (x − c) need no image selection.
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
- **Reactions.** Wall reaction terms and two-way coupling are not
  implemented yet. The per-stage load interface they feed is built first
  (step 6b″), so they can be designed against it. Contracts keep them possible:
  a reaction derives from the same interaction used on the fluid, with
  torque about the body centre (exactly (x_i − c) × F for central pair
  forces, an analytic traction moment for non-central terms). It is
  accumulated per body with device atomics in the operation kernel, or
  through an element-to-particle CSR whose per-element loads are reduced
  over the body.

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
   mass, inertia, dynamic flag) and the body kinematics: a `(B, 3)` pose
   `(x, y, θ)` and a `(B, 3)` velocity `(v_x, v_y, ω)`. The kinematics
   are integrated fields, advanced per Runge–Kutta stage by the
   integrator's own position and velocity updates, as particles are.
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

- The boundary search must not wrap the particle search.
  `prepareBoundaryAdjacency` currently takes the scheme's Core search and
  folds its validity read into it. The target is an independent boundary
  search beside the unchanged particle search, with its own lifecycle. Like
  Core's eager Verlet rebuild, its eager rebuild may read its own validity
  flag; under graph capture the decision stays deferred to the step check.
  Both modes carry unavoidable tradeoffs (user, 30 November 2026).
- Boundary terms belong to the operation module that owns the physical
  output (for continuity, `computeMomentum` given the boundary adjacency),
  not a separate call in the scheme's RHS.

Agree on both before adding further operations in 6c.

### 6b″. Independent boundary search and per-stage body loads

Decided by the user on 30 November 2026. Steps 6b and 6b′ are accepted
apart from the two points above; the module point is done (`computeMomentum`
carries the switched-off term). Two qualification gaps were recorded at 6b″.
Below two supports the disc gradient can return NaN unnoticed in the
read-only rate, and the graph-captured
δ⁺ step with element bodies was not exercised. The 6b‴ capability contract
must account for setup rejection of unsupported requests. The graph coverage
gap remains open under the existing graph-eligibility rule.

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

**Review gate.** Region 01's particle search is unchanged; the boundary
search owns its lifecycle and reads only its own flag. One load interface
that every scheme with bodies uses, with no reaction terms switched on
(for now supplied by δ⁺-SPH only, per the decision above).

### 6b‴. Interface cleanup for wall acceleration and boundary moments

#### Sampled-wall acceleration of dynamic bodies

Decided by the user on 30 November 2026: handle this now, and check it on the
sampled particle–particle wall interface before building anything on the
decision. Nothing is chosen or implemented yet.

**Gap.** The default `english2025` mDBC wall density extends the fluid value
to a wall row as `P_b = P_g + ρ0 (g − a_b)·r`, with `a_b` from
`boundaryAccelerations` (warpSPH `modules/mdbc/english2025.py`).
`placeRows` (`rigidBody/update.py`) writes only the centripetal
`−ω² (x − c)`; the body's linear and angular acceleration are missing. A
freely falling body should have `a_b = g` and no hydrostatic correction.
Before warpSPH `c65f16c2`, `rigidBody/stages.py` passed a dynamic body's
acceleration from the accepted step's loads to its wall rows. Prescribed
bodies that change velocity (`drivenSquare`) also lack the linear part.
The size of the effect has not been measured.

**Order of evaluation.** Wall density is region 03 of the δ⁺ RHS; the stage
load is filled later (gravity in region 18), and a pressure reaction will
depend on that wall density.

**Candidates.**
- Evaluate the weight before region 03: exact only while gravity is the sole
  load.
- Use the previous stage's or step's acceleration: works with any load, lags,
  and needs a value carried in the state.
- Reject dynamic sampled bodies until reactions are designed.

**First step.** Measure the gap on sampled walls in a registered case at its
configured resolution against an independent reference, and report before
choosing. A candidate reference to agree with the user: fluid and a dynamic
body released together under uniform gravity translate uniformly, so wall
rows must keep the fluid's density; the case's forcing and initial motion
must permit that.

**Acceleration review.** The user approves the approach from the measured effect
before it is implemented, and before reaction terms are built on it.

#### Define the moment interface before expanding the backends

Use the [coupling inventory](docs/derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)
to specify the quantities shared by WCSPH, projection, body loads, linear
fields and permeable boundaries. Record the proposal in the existing
[interaction contract](docs/discretization-interface.md). For each quantity,
give its equation, sign, units, kernel and support, area or surface measure,
coordinate frame and spatial index. Identify which values a consumer needs
per interaction, which can be summed per particle, and which must retain
element or body ownership until the field, force or torque is applied.

Start with the existing δ⁺ continuity operation and trace constant-contact
pressure alongside it. Both require the integrated query gradient $G$. An
affine pressure also needs the first gradient moment $C$. Document the
2D direct viscosity request by its identity
$L_\alpha=I_\alpha[W_{rr}]-I_\alpha[K_1]$, with $K_1=-W_r/r$. A geometry may
return the assembled Laplacian directly. Keep
shared polynomial and material contractions in fluxbridge. The warpSPH
operation owns the wall law, coefficients, physical assembly and load
reductions. Map the other inventory entries to their consumers and identify
deferred laws or missing references explicitly.

**Early numerical check.** Use the already requested disc $G$ to test whether
the exact elliptic expression can be evaluated at Core precision on registered
disc geometries, including the smaller `openFlow` disc. Compare the assembled
vector with exact Maple values on the same representable inputs. Check the
shared endpoint evaluation and the cancellation in the final arc sum. Record
FP32 and FP64 accuracy and measured cost. This is a feasibility result for
the later disc backend. A failed result stays visible while consumer design
and triangle work proceed. [Exact disc reduction](docs/derivations/disc-moments.md) ·
[Maple reference](docs/validation.md#maple-reference-for-2d-wall-integrals)

**Interface review.** Review the proposed quantities, their owners and
reduction points against the actual call sites. Identify the smallest set
needed to exercise a complete consumer in 6c. Review the disc feasibility
result separately from approval of any change to the live model.

### 6c. Assemble the consumers, then qualify the geometry evaluators

1. **Build and check the warpSPH assembly first.** The proposed first load is constant-contact pressure
   in the δ⁺ momentum operation and its matching body reaction, following the
   acceleration review. In validation, supply exact moments for a registered
   geometry to the consumer's assembly and compare its fluid acceleration,
   signed body force and torque about the body centre with an independently
   assembled Maple physical result. Use `obstaclePair` to check both body loads
   and their combined effect on a shared particle row. Subsequent consumers
   establish their own required indices and reductions. For projection, verify
   the source, diagonal and accepted acceleration from the same composed
   operator. Maple supplies validation inputs and expectations only.
2. **Implement the requested Warp terms through the shared interface.** Follow
   the established primal order, starting with 2D triangles, directed polygons
   and discs. Straight-edge traces and disc elliptic endpoints stay inside their
   geometry evaluators. Share required values within each interaction and
   contract locally where possible. Qualify through the real operation, from
   geometry and adjacency to the particle output and body load, using the same
   cases and independent references. [Straight-sided inventory](docs/derivations/triangle-polygon-moments.md) ·
   [Disc inventory](docs/derivations/disc-moments.md)
3. **Track coverage separately from qualification.** For each operation,
   consumer and geometry, record which required terms exist, which physical
   comparisons pass, and what remains unsupported. Measure complete operation
   throughput on CPU and CUDA in FP32 and FP64. Complete the analytic primal
   term sweep before comparing schemes on matched workloads.

**Review gate.** Review each addition before expanding coverage or enabling
it in a solver. Check the authoritative representation and the full wall
dependencies of the solver step before activation.
